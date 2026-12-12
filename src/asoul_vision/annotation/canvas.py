"""Full-resolution annotation coordinates with bounded display previews."""

from __future__ import annotations

import math

from PIL import Image, ImageDraw
from PySide6.QtCore import QPointF, QRectF, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QFont, QImage, QPainter, QPen, QPixmap, QTransform, qRgba
from PySide6.QtWidgets import QGraphicsScene, QGraphicsView

from .dataset import View


def preview_size(size, maximum):
    scale = min(1.0, maximum / max(size))
    return max(1, round(size[0] * scale)), max(1, round(size[1] * scale))


def fit_box(box):
    x0, y0, x1, y1 = box
    return QRectF(x0, y0, x1 - x0, y1 - y0)


def outline(color, width=1.5, dashed=False):
    pen = QPen(QColor(color))
    pen.setWidthF(width)
    pen.setCosmetic(True)
    if dashed:
        pen.setStyle(Qt.PenStyle.DashLine)
    return pen


class SheetCanvas(QGraphicsView):
    viewPicked = Signal(int)
    boxDrawn = Signal(str, object)
    strokeStarted = Signal()
    strokeFinished = Signal()
    hint = Signal(str)
    selectRequested = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setScene(QGraphicsScene(self))
        self.setBackgroundBrush(QColor("#293437"))
        self.setRenderHints(QPainter.RenderHint.Antialiasing | QPainter.RenderHint.SmoothPixmapTransform)
        self.setTransformationAnchor(QGraphicsView.ViewportAnchor.NoAnchor)
        self.setResizeAnchor(QGraphicsView.ViewportAnchor.AnchorViewCenter)
        self.setFrameShape(QGraphicsView.Shape.NoFrame)
        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.size_px = (0, 0)
        self.views: list[View] = []
        self.active = -1
        self.tool = "select"
        self.layer = "person"
        self.show_mask = True
        self.show_roi = True
        self.hide_solid_mask = False
        self.brush_size = 22
        self._drag = None
        self._drag_end = None
        self._last_pixel = None
        self._pan = None
        self._auto_fit = True
        self.outfit_names = ()
        self._overlay = None
        self._inactive_overlay = None
        self._preview_mask = None
        self._preview_timer = QTimer(self)
        self._preview_timer.setSingleShot(True)
        self._preview_timer.setInterval(28)
        self._preview_timer.timeout.connect(self._display_overlay)

    def load(self, image: Image.Image | None, views: list[View]):
        self.finish_gesture()
        self._preview_timer.stop()
        self._overlay = None
        self._inactive_overlay = None
        self._preview_mask = None
        self.scene().clear()
        self.views = views
        self.outfit_names = ()
        self.active = -1
        self.size_px = (0, 0)
        self.resetTransform()
        if image is None:
            self.setSceneRect(QRectF(0, 0, 1, 1))
            self.viewport().update()
            return

        self.size_px = image.size
        w, h = image.size
        size = preview_size(image.size, 2800)
        small = image if size == image.size else image.resize(size, Image.Resampling.BILINEAR)
        small = small.convert("RGBA") if small.mode != "RGBA" else small
        raster = QImage(small.tobytes(), *size, size[0] * 4, QImage.Format.Format_RGBA8888).copy()
        sheet_rect = QRectF(0, 0, w, h)
        self.scene().addRect(sheet_rect, QPen(Qt.PenStyle.NoPen), QColor("#dee3e3"))
        picture = self.scene().addPixmap(QPixmap.fromImage(raster))
        picture.setTransform(QTransform.fromScale(w / size[0], h / size[1]))
        picture.setTransformationMode(Qt.TransformationMode.SmoothTransformation)
        self._inactive_overlay = self.scene().addPixmap(QPixmap())
        self._inactive_overlay.setTransformationMode(Qt.TransformationMode.SmoothTransformation)
        self._overlay = self.scene().addPixmap(QPixmap())
        self._overlay.setTransformationMode(Qt.TransformationMode.SmoothTransformation)
        self.setSceneRect(sheet_rect)
        self.fit_whole()

    def set_views(self, views, active, *, outfit_names=()):
        self.finish_gesture()
        self.views = views
        self.outfit_names = outfit_names
        self.active = active
        self.refresh_overlay()

    def set_tool(self, tool):
        self.finish_gesture()
        self.tool = tool
        cursor = Qt.CursorShape.ArrowCursor if tool == "select" else Qt.CursorShape.CrossCursor
        self.viewport().setCursor(cursor)

    def finish_gesture(self):
        if self._last_pixel is not None:
            self._last_pixel = None
            self.strokeFinished.emit()
        self._drag = None
        self._drag_end = None
        self.viewport().update()

    def fit_whole(self):
        if self.size_px[0]:
            self.fitInView(QRectF(0, 0, *self.size_px), Qt.AspectRatioMode.KeepAspectRatio)
            self._auto_fit = True

    def fit_active(self):
        if 0 <= self.active < len(self.views):
            rect = fit_box(self.views[self.active].box)
            pad = max(rect.width(), rect.height()) * 0.035
            self.fitInView(rect.adjusted(-pad, -pad, pad, pad), Qt.AspectRatioMode.KeepAspectRatio)
            self._auto_fit = False

    def resizeEvent(self, event):
        super().resizeEvent(event)
        if getattr(self, "_auto_fit", False):
            self.fit_whole()

    def wheelEvent(self, event):
        if not self.size_px[0] or not event.angleDelta().y():
            return super().wheelEvent(event)
        pos = event.position().toPoint()
        anchor = self.mapToScene(pos)
        scale = self.transform().m11()
        minimum = min(self.viewport().width() / self.size_px[0], self.viewport().height() / self.size_px[1]) * 0.4
        factor = 1.2 ** (event.angleDelta().y() / 120)
        factor = max(minimum, min(16, scale * factor)) / scale
        self.scale(factor, factor)
        delta = self.mapToScene(pos) - anchor
        self.translate(delta.x(), delta.y())
        self._auto_fit = False
        event.accept()

    def refresh_overlay(self):
        self._preview_timer.stop()
        self._preview_mask = None
        if self._overlay is None:
            return
        if self.show_mask and 0 <= self.active < len(self.views):
            view = self.views[self.active]
            mask = view.mask if self.layer == "person" else view.cloth_mask
            if mask is not None and not (self.hide_solid_mask and mask.getextrema() == (255, 255)):
                size = preview_size(mask.size, 1600)
                # Editing the preview must never modify the source mask.
                self._preview_mask = mask.copy() if size == mask.size else mask.resize(size, Image.Resampling.BILINEAR)
        self._build_inactive_overlay()
        self._display_overlay()

    def _build_inactive_overlay(self):
        if self._inactive_overlay is None:
            return
        if not self.show_mask or len(self.views) < 2 or not self.size_px[0]:
            self._inactive_overlay.hide()
            return
        size = preview_size(self.size_px, 1600)
        scale_x = size[0] / self.size_px[0]
        scale_y = size[1] / self.size_px[1]
        canvas = Image.new("RGBA", size, (0, 0, 0, 0))
        painted = False
        for index, view in enumerate(self.views):
            if index == self.active:
                continue
            mask = view.mask if self.layer == "person" else view.cloth_mask
            if mask is None or (self.hide_solid_mask and mask.getextrema() == (255, 255)):
                continue
            x0, y0, x1, y1 = view.box
            left, top = round(x0 * scale_x), round(y0 * scale_y)
            right = max(left + 1, round(x1 * scale_x))
            bottom = max(top + 1, round(y1 * scale_y))
            fitted = mask.resize((right - left, bottom - top), Image.Resampling.BILINEAR)
            alpha = fitted.point(lambda value: 105 if value >= 24 else 0)
            color = (0, 165, 147) if self.layer == "person" else (239, 139, 30)
            layer = Image.new("RGBA", fitted.size, (*color, 0))
            layer.putalpha(alpha)
            canvas.alpha_composite(layer, (left, top))
            painted = True
        if not painted:
            self._inactive_overlay.hide()
            return
        w, h = canvas.size
        image = QImage(canvas.tobytes(), w, h, w * 4, QImage.Format.Format_RGBA8888).copy()
        self._inactive_overlay.setPixmap(QPixmap.fromImage(image))
        self._inactive_overlay.setPos(0, 0)
        self._inactive_overlay.setTransform(
            QTransform.fromScale(self.size_px[0] / w, self.size_px[1] / h))
        self._inactive_overlay.show()

    def _display_overlay(self):
        if self._overlay is None:
            return
        mask = self._preview_mask
        if mask is None or not self.show_mask or not 0 <= self.active < len(self.views):
            self._overlay.hide()
        else:
            x0, y0, x1, y1 = self.views[self.active].box
            w, h = mask.size
            image = QImage(mask.tobytes(), w, h, w, QImage.Format.Format_Indexed8).copy()
            color = (0, 165, 147) if self.layer == "person" else (239, 139, 30)
            image.setColorTable([qRgba(*color, round(a * 0.44)) for a in range(256)])
            self._overlay.setPixmap(QPixmap.fromImage(image))
            self._overlay.setPos(x0, y0)
            self._overlay.setTransform(QTransform.fromScale((x1 - x0) / w, (y1 - y0) / h))
            self._overlay.show()
        self.viewport().update()

    def drawForeground(self, painter, rect):
        if not self.size_px[0]:
            painter.save()
            painter.resetTransform()
            painter.setPen(QColor("#e3eeeb"))
            painter.drawText(self.viewport().rect(), Qt.AlignmentFlag.AlignCenter, "选择一张参考图")
            painter.restore()
            return
        scale = max(0.001, self.transform().m11())
        for index, view in enumerate(self.views):
            bounds = fit_box(view.box)
            if not bounds.intersects(rect):
                continue
            selected = index == self.active
            color = "#087e76" if selected else "#2c8c84"
            painter.setBrush(Qt.BrushStyle.NoBrush)
            # A light outer stroke also leaves a visible outline on dark artwork.
            painter.setPen(outline("#edf6f3", 4 if selected else 2.8))
            painter.drawRect(bounds)
            painter.setPen(outline(color, 2.3 if selected else 1.8))
            painter.drawRect(bounds)
            if selected and self.show_roi:
                painter.setPen(outline("#eaa144", 2, True))
                painter.drawRect(fit_box(view.roi))
            painter.save()
            painter.translate(bounds.topLeft())
            painter.scale(1 / scale, 1 / scale)
            outfit = self.outfit_names[index] if index < len(self.outfit_names) else ""
            text = f"{index + 1}  {outfit}" if outfit else str(index + 1)
            font = QFont(self.font())
            font.setPixelSize(12)
            font.setBold(True)
            painter.setFont(font)
            width = max(24, painter.fontMetrics().horizontalAdvance(text) + 12)
            x = self.mapFromScene(bounds.topLeft()).x()
            offset = min(0, max(0, self.viewport().width() - width) - x)
            tag = QRectF(offset, 0, width, 20)
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(QColor(color))
            painter.drawRoundedRect(tag, 2, 2)
            painter.setPen(Qt.GlobalColor.white)
            painter.drawText(tag, Qt.AlignmentFlag.AlignCenter, text)
            painter.restore()
        if self._drag is not None and self._drag_end is not None:
            painter.setPen(outline("#f7aa48", 2, True))
            painter.setBrush(QColor(255, 182, 62, 25))
            painter.drawRect(QRectF(self._drag, self._drag_end).normalized())

    def _pick(self, point):
        hits = [i for i, view in enumerate(self.views) if fit_box(view.box).contains(point)]
        if not hits:
            return -1
        if self.active in hits:
            return self.active
        return min(hits, key=lambda i: fit_box(self.views[i].box).width() * fit_box(self.views[i].box).height())

    def _limit(self, point):
        bounds = (0, 0, *self.size_px)
        if self.tool == "roi" and 0 <= self.active < len(self.views):
            bounds = self.views[self.active].box
        x0, y0, x1, y1 = bounds
        return QPointF(max(x0, min(x1, point.x())), max(y0, min(y1, point.y())))

    def mousePressEvent(self, event):
        pos = event.position().toPoint()
        if event.button() == Qt.MouseButton.MiddleButton:
            self._pan = pos
            self.viewport().setCursor(Qt.CursorShape.ClosedHandCursor)
            event.accept()
            return
        if event.button() != Qt.MouseButton.LeftButton or not self.size_px[0]:
            return super().mousePressEvent(event)
        self.setFocus()
        point = self.mapToScene(pos)
        if self.tool == "select":
            index = self._pick(point)
            if index >= 0:
                self.viewPicked.emit(index)
        elif self.tool in ("brush", "erase"):
            if self.active >= 0 and fit_box(self.views[self.active].box).contains(point):
                self._begin_stroke(point)
        elif self.tool == "add" or self.active >= 0:
            self._drag = self._limit(point)
            self._drag_end = self._drag
        else:
            self.hint.emit("先选中一个视图。")
        event.accept()

    def mouseMoveEvent(self, event):
        pos = event.position().toPoint()
        if self._pan is not None:
            delta = pos - self._pan
            self._pan = pos
            self.horizontalScrollBar().setValue(self.horizontalScrollBar().value() - delta.x())
            self.verticalScrollBar().setValue(self.verticalScrollBar().value() - delta.y())
            self._auto_fit = False
        elif self._last_pixel is not None:
            self._paint_to(self.mapToScene(pos))
        elif self._drag is not None:
            self._drag_end = self._limit(self.mapToScene(pos))
            self.viewport().update()
        else:
            return super().mouseMoveEvent(event)
        event.accept()

    def mouseReleaseEvent(self, event):
        if event.button() == Qt.MouseButton.MiddleButton:
            self._pan = None
            cursor = Qt.CursorShape.ArrowCursor if self.tool == "select" else Qt.CursorShape.CrossCursor
            self.viewport().setCursor(cursor)
            event.accept()
            return
        if event.button() != Qt.MouseButton.LeftButton:
            return super().mouseReleaseEvent(event)
        point = self.mapToScene(event.position().toPoint())
        if self._last_pixel is not None:
            self._paint_to(point)
            self.finish_gesture()
        elif self._drag is not None:
            rect = QRectF(self._drag, self._limit(point)).normalized()
            self._drag = self._drag_end = None
            if rect.width() >= 4 and rect.height() >= 4:
                box = (math.floor(rect.left()), math.floor(rect.top()), math.ceil(rect.right()), math.ceil(rect.bottom()))
                self.boxDrawn.emit(self.tool, box)
            else:
                self.hint.emit("从一角按住左键，拖到矩形的对角。")
            self.viewport().update()
        event.accept()

    def mouseDoubleClickEvent(self, event):
        if self.tool == "select" and event.button() == Qt.MouseButton.LeftButton:
            index = self._pick(self.mapToScene(event.position().toPoint()))
            if index >= 0:
                self.viewPicked.emit(index)
                self.fit_active()
                event.accept()
                return
        super().mouseDoubleClickEvent(event)

    def keyPressEvent(self, event):
        if event.key() == Qt.Key.Key_Escape:
            self.finish_gesture()
            self.selectRequested.emit()
            event.accept()
        else:
            super().keyPressEvent(event)

    def _begin_stroke(self, point):
        view = self.views[self.active]
        target = view.mask if self.layer == "person" else view.cloth_mask
        if target is None and self.tool == "erase":
            return
        self.strokeStarted.emit()
        x0, y0, x1, y1 = view.box
        target = target.copy() if target is not None else Image.new("L", (x1 - x0, y1 - y0))
        if self.layer == "person":
            view.mask = target
        else:
            view.cloth_mask = target
        if self._preview_mask is None and self.show_mask:
            self.refresh_overlay()
        self._last_pixel = (point.x() - x0, point.y() - y0)
        self._paint_to(point)

    def _paint_to(self, point):
        view = self.views[self.active]
        mask = view.mask if self.layer == "person" else view.cloth_mask
        end = (point.x() - view.box[0], point.y() - view.box[1])
        fill = 255 if self.tool == "brush" else 0
        self._line(mask, self._last_pixel, end, self.brush_size, fill)
        if self._preview_mask is None and self.show_mask and not fill:
            # A solid rectangle has no overlay until its first pixel is erased.
            self.refresh_overlay()
        elif self._preview_mask is not None:
            sx = self._preview_mask.width / mask.width
            sy = self._preview_mask.height / mask.height
            start_scaled = (self._last_pixel[0] * sx, self._last_pixel[1] * sy)
            end_scaled = (end[0] * sx, end[1] * sy)
            self._line(self._preview_mask, start_scaled, end_scaled, max(1, round(self.brush_size * sx)), fill)
            if not self._preview_timer.isActive():
                self._preview_timer.start()
        self._last_pixel = end

    @staticmethod
    def _line(mask, start, end, width, fill):
        draw = ImageDraw.Draw(mask)
        draw.line([start, end], fill=fill, width=width)
        radius = (width - 1) / 2
        x, y = end
        draw.ellipse((x - radius, y - radius, x + radius, y + radius), fill=fill)
