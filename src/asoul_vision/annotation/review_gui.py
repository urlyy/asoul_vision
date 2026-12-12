"""Image-level review with one set of labels per person."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from dataclasses import replace
from functools import lru_cache
import json
from queue import SimpleQueue
import re
from sqlite3 import Error as DatabaseError
from threading import Event

from PySide6.QtCore import Qt, QSignalBlocker, QSize, QTimer
from PySide6.QtGui import QBrush, QColor, QIcon
from PySide6.QtWidgets import (
    QAbstractItemView, QApplication, QComboBox, QFileDialog, QFormLayout, QHBoxLayout, QLabel,
    QListWidget, QListWidgetItem, QMainWindow, QMessageBox, QProgressDialog, QPushButton,
    QSizePolicy, QSpinBox, QSplitter, QVBoxLayout, QWidget,
)

from ..assets import write_json
from ..catalog import MEMBERS
from .approved_gui import ApprovedOutfitsDialog
from .canvas import SheetCanvas
from .catalog_gui import CatalogDialog, clothing_icon
from .dataset import Store, View, default_roi, rebox, source_key
from .imports import image_paths, import_image
from .prelabel import suggest_frame

_ORIGINAL_TITLE = Qt.ItemDataRole.UserRole + 1
_REVIEW_NOTE = re.compile(r"预标复查 \[(漏检|误检|错认|未识别)\](?:\s+.*)?")


def _mark_for_review(item, rows):
    notes = {}
    for row in rows:
        if row["status"] != "pending" or "预标复查" not in row["notes"]:
            continue
        for line in row["notes"].splitlines():
            if match := _REVIEW_NOTE.fullmatch(line.strip()):
                notes[line.strip()] = match[1]
    if notes:
        title = item.text()
        tags = "/".join(dict.fromkeys(notes.values()))
        item.setData(_ORIGINAL_TITLE, title)
        item.setText(f"[{tags}] {title}")
        item.setToolTip("\n".join((title, *notes)))


def make_view(image, box):
    return View(box, image.crop(box).getchannel("A"), default_roi(box), method="人物框")


def _run_ai(db_path, catalog_path, groups, progress, cancelled):
    processed = updated = failed = 0
    errors = []
    with closing(Store(db_path, catalog_path=catalog_path)) as store:
        for ids in groups:
            if cancelled.is_set():
                break
            try:
                if suggest_frame(store, [store.load(i) for i in ids]):
                    updated += 1
            except FileNotFoundError as error:
                if error.filename is None:
                    raise
                failed += 1
                errors.append(str(error))
            except (ValueError, KeyError, OSError, DatabaseError) as error:
                failed += 1
                errors.append(str(error))
            processed += 1
            progress.put(processed)
    return processed, updated, failed, errors[:3]


def _sync(dataset, catalog_path):
    from ..dataset.sync import sync_dataset

    return sync_dataset(dataset, catalog_path=catalog_path)


class ReviewWindow(QMainWindow):
    def __init__(self, store):
        super().__init__()
        self.store = store
        self.key = None
        self.image = None
        self.sheets = []
        self.regions = []
        self.active = -1
        self.future = None
        self.syncing = False
        self.icons = {}
        self.worker = ThreadPoolExecutor(max_workers=1)
        self.timer = QTimer(self)
        self.timer.timeout.connect(self.finish_job)
        self.setWindowTitle("枝江视觉 · 图片标注")
        self.resize(1200, 760)

        split = QSplitter()
        self.setCentralWidget(split)
        left = QWidget()
        sidebar = QVBoxLayout(left)
        sidebar.addWidget(self.button("导入图片…", self.import_images))
        sidebar.addWidget(self.button("导入目录…", self.import_directory))
        self.filter = QComboBox()
        self.filter.addItems(["待确认", "已通过"])
        sidebar.addWidget(self.filter)
        self.images = QListWidget()
        sidebar.addWidget(self.images, 1)
        self.remove_image = self.button("删除图片…", self.delete_image)
        sidebar.addWidget(self.remove_image)
        self.sync_button = self.button("同步训练数据", self.start_sync)
        self.sync_button.setToolTip("同步审核结果至训练数据集，不启动训练。")
        sidebar.addWidget(self.sync_button)
        self.bulk_button = self.button("批量 AI 补标", self.start_bulk_ai)
        self.bulk_button.setToolTip("补全待确认图片中的空标签和矩形蒙版，保留人工编辑。")
        sidebar.addWidget(self.bulk_button)
        self.approved_button = self.button("已通过画廊…", self.show_approved_outfits)
        sidebar.addWidget(self.approved_button)
        self.pin_button = self.button("置顶", self.toggle_pin)
        sidebar.addWidget(self.pin_button)
        self.checkpoint_button = self.button("设为节点", self.set_checkpoint)
        sidebar.addWidget(self.checkpoint_button)
        self.jump_button = self.button("跳到节点", self.jump_checkpoint)
        sidebar.addWidget(self.jump_button)
        self.hide_below = self.button("隐藏节点以下", self.toggle_hide_below)
        self.hide_below.setCheckable(True)
        sidebar.addWidget(self.hide_below)
        split.addWidget(left)

        middle = QWidget()
        center = QVBoxLayout(middle)
        self.title = QLabel()
        center.addWidget(self.title)
        self.canvas = SheetCanvas()
        self.canvas.show_roi = False
        self.canvas.hide_solid_mask = True
        self.canvas.brush_size = 30
        self.canvas.hint.connect(lambda text: self.statusBar().showMessage(text, 6000))
        self.canvas.strokeFinished.connect(self.save_mask_edit)
        center.addWidget(self.canvas, 1)
        actions = QHBoxLayout()
        actions.setSpacing(6)
        self.ai = self.button("AI 预标", self.start_ai)
        self.draw = self.button("手动框区域", self.toggle_draw)
        self.draw.setCheckable(True)
        self.delete = self.button("删除区域", self.delete_region)
        self.brush = self.button("画笔", lambda: self.toggle_paint("brush"))
        self.brush.setCheckable(True)
        self.erase = self.button("擦除", lambda: self.toggle_paint("erase"))
        self.erase.setCheckable(True)
        self.brush_size = QSpinBox()
        self.brush_size.setRange(2, 200)
        self.brush_size.setValue(30)
        self.brush_size.setPrefix("笔刷 ")
        self.brush_size.valueChanged.connect(lambda value: setattr(self.canvas, "brush_size", value))
        self.mask = self.button("隐藏蒙版", self.toggle_mask)
        self.mask.setCheckable(True)
        self.mask.setChecked(True)
        for widget in (self.ai, self.draw, self.delete):
            widget.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
            actions.addWidget(widget)
        actions.addSpacing(14)
        for widget in (self.brush, self.erase, self.brush_size):
            widget.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
            actions.addWidget(widget)
        actions.addSpacing(14)
        self.mask.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
        actions.addWidget(self.mask)
        actions.addStretch(1)
        center.addLayout(actions)
        split.addWidget(middle)

        right = QWidget()
        inspector = QVBoxLayout(right)
        self.person = QComboBox()
        self.member = QComboBox()
        self.member.addItem("请选择成员", "")
        for key, name in MEMBERS.items():
            self.member.addItem(name, key)
        self.outfit = QComboBox()
        self.outfit.setIconSize(QSize(56, 72))
        self.thumbnail = lru_cache(maxsize=128)(self.load_thumbnail)
        form = QFormLayout()
        form.addRow("人物区域", self.person)
        form.addRow("成员", self.member)
        form.addRow("服装", self.outfit)
        inspector.addLayout(form)
        inspector.addWidget(self.button("服装目录…", self.catalog))
        self.rebox_button = self.button("重画当前人框", lambda: self.edit_box("rebox"))
        self.roi_button = self.button("调整服装参考框", lambda: self.edit_box("roi"))
        inspector.addWidget(self.rebox_button)
        inspector.addWidget(self.roi_button)
        inspector.addStretch()
        self.approve = self.button("通过并下一张", self.accept_image)
        self.approve.setObjectName("primary")
        inspector.addWidget(self.approve)
        self.reopen_review = self.button("退回待确认", self.return_to_pending)
        inspector.addWidget(self.reopen_review)
        split.addWidget(right)
        split.setSizes([220, 720, 245])
        split.setStretchFactor(1, 1)

        self.images.currentItemChanged.connect(self.open_item)
        self.filter.currentIndexChanged.connect(self.filter_changed)
        self.person.currentIndexChanged.connect(self.select_person)
        self.member.currentIndexChanged.connect(lambda: self.save_label(True))
        self.outfit.currentIndexChanged.connect(lambda: self.save_label(False))
        self.canvas.viewPicked.connect(self.select_region)
        self.canvas.boxDrawn.connect(self.draw_region)
        self.canvas.selectRequested.connect(self.end_drawing)
        self._outfit_icon_timer = QTimer(self)
        self._outfit_icon_timer.setInterval(20)
        self._outfit_icon_timer.timeout.connect(self.load_outfit_icons)
        self._outfit_icon_pending = []
        self.checkpoint = self.load_checkpoint()
        self.pinned = self.load_pinned()
        self.refresh()

    def button(self, title, action):
        button = QPushButton(title)
        button.clicked.connect(lambda: action())
        return button

    def report(self, error):
        QMessageBox.warning(self, "图片标注", str(error))

    def filter_changed(self):
        """Keep the open image when switching filters instead of jumping to the first one."""
        self.refresh(self.key, fallback=self.images.currentRow())

    def refresh(self, prefer=None, fallback=0, *, reveal=False):
        self.groups = {}
        for row in self.store.list_sheets():
            self.groups.setdefault(source_key(row["path"]), []).append(row)
        with QSignalBlocker(self.images), QSignalBlocker(self.filter):
            if reveal and prefer in self.groups:
                approved = self.group_approved(self.groups[prefer])
                self.filter.setCurrentIndex(int(bool(approved)))
            self.images.clear()
            selected = None
            def order(item):
                key, rows = item
                if key in self.pinned:
                    return 0, -max(row["id"] for row in rows), key
                if key.startswith("@frames/"):
                    return 1, -max(row["id"] for row in rows), key
                return 2, 0, key
            base = sorted(self.groups.items(), key=order)
            pinned_items = [item for item in base if item[0] in self.pinned]
            rest = [item for item in base if item[0] not in self.pinned]
            returned = [item for item in rest
                        if any(row.get("returned_at") for row in item[1])]
            normal = [item for item in rest
                      if not any(row.get("returned_at") for row in item[1])]
            returned.sort(key=lambda item: max(row.get("returned_at") or "" for row in item[1]),
                          reverse=True)
            ordered = pinned_items + returned + normal
            node_key = self.checkpoint.get("key") if self.checkpoint else None
            node_index = next((index for index, (key, _) in enumerate(ordered)
                               if key == node_key), None)
            for position, (key, rows) in enumerate(ordered):
                if (self.hide_below.isChecked() and node_index is not None
                        and position > node_index):
                    continue
                approved = self.group_approved(rows)
                if approved != bool(self.filter.currentIndex()):
                    continue
                title = rows[0]["notes"].split("\n", 1)[0] if key.startswith("@frames/") else key
                title = title.removeprefix("录播原图 ").replace("\\", "/").rsplit("/", 1)[-1] if key.startswith("@frames/") else title
                item = QListWidgetItem(title)
                if not approved:
                    _mark_for_review(item, rows)
                item.setData(Qt.ItemDataRole.UserRole, key)
                if self.checkpoint and key == self.checkpoint.get("key"):
                    item.setBackground(QBrush(QColor("#fff1b8")))
                self.images.addItem(item)
                if key == prefer:
                    selected = item
            if selected is None and self.images.count():
                selected = self.images.item(max(0, min(fallback, self.images.count() - 1)))
            self.images.setCurrentItem(selected)
        self.open_item(selected)

    @staticmethod
    def group_approved(rows):
        return all(row["status"] == "known" for row in rows)

    def open_item(self, item):
        self.end_drawing()
        self.key = item.data(Qt.ItemDataRole.UserRole) if item else None
        self.title.setText((item.data(_ORIGINAL_TITLE) or item.text()) if item else "当前列表为空")
        self.image = None
        self.sheets = []
        if item:
            try:
                self.sheets = [self.store.load(row["id"]) for row in sorted(self.groups[self.key], key=lambda row: row["id"])]
                self.image = self.store.image(self.sheets[0])
            except (OSError, ValueError, KeyError, DatabaseError) as error:
                self.report(error)
        self.canvas.load(self.image, [])
        self.rebuild()

    def load_outfit_icons(self):
        if not self._outfit_icon_pending:
            self._outfit_icon_timer.stop()
            return
        for _ in range(2):
            if not self._outfit_icon_pending:
                break
            position, ident = self._outfit_icon_pending.pop(0)
            if not 0 <= position < self.outfit.count():
                continue
            sample = self.store.catalog.preview_sample(ident)
            icon = self.thumbnail(sample[0], sample[1], sample[5]) if sample else QIcon()
            self.icons[ident] = icon
            self.outfit.setItemIcon(position, icon)
        if not self._outfit_icon_pending:
            self._outfit_icon_timer.stop()

    def rebuild(self, index=0):
        # Single-image prelabelling can split one placeholder into several people.
        # Keep the navigation cache in sync without retaining decoded masks.
        if self.key and self.sheets:
            columns = ("id", "path", "member", "outfit_id", "status", "notes", "returned_at")
            self.groups[self.key] = [{k: getattr(sheet, k) for k in columns} for sheet in self.sheets]
        self.regions = [(sheet, view) for sheet in self.sheets for view in sheet.views]
        with QSignalBlocker(self.person):
            self.person.clear()
            for i, (sheet, _) in enumerate(self.regions, 1):
                member = MEMBERS.get(sheet.member, "待确认")
                outfit = self.store.catalog.name(sheet.outfit_id) or "未选服装"
                self.person.addItem(f"区域 {i} · {member} · {outfit}")
        self.select_region(min(index, len(self.regions) - 1))

    def select_region(self, index):
        self.active = index if 0 <= index < len(self.regions) else -1
        sheet = self.current_sheet()
        with QSignalBlocker(self.person), QSignalBlocker(self.member), QSignalBlocker(self.outfit):
            self.person.setCurrentIndex(self.active)
            self.member.setCurrentIndex(max(0, self.member.findData(sheet.member if sheet else "")))
            self.outfit.clear()
            self.outfit.addItem("请选择服装", "")
            if sheet:
                self._outfit_icon_timer.stop()
                self._outfit_icon_pending = []
                for position, (ident, name) in enumerate(self.store.catalog.for_member(sheet.member), 1):
                    selected = ident == sheet.outfit_id
                    self.outfit.addItem(f"✓ {name}" if selected else name, ident)
                    if selected:
                        self.outfit.setItemData(
                            self.outfit.count() - 1, QBrush(QColor("#ffebbd")),
                            Qt.ItemDataRole.BackgroundRole)
                    icon = self.icons.get(ident)
                    if icon is not None:
                        self.outfit.setItemIcon(position, icon)
                    else:
                        self._outfit_icon_pending.append((position, ident))
                self.outfit.setCurrentIndex(max(0, self.outfit.findData(sheet.outfit_id)))
                if self._outfit_icon_pending:
                    self._outfit_icon_timer.start()
        self.canvas.set_views([view for _, view in self.regions], self.active,
                              outfit_names=[self.store.catalog.name(sheet.outfit_id) for sheet, _ in self.regions])
        editable = self.image is not None and self.filter.currentIndex() == 0 and self.future is None
        self.ai.setEnabled(editable)
        self.draw.setEnabled(editable)
        self.brush.setEnabled(editable)
        self.erase.setEnabled(editable)
        self.brush_size.setEnabled(editable)
        if not editable:
            self.brush.setChecked(False)
            self.erase.setChecked(False)
            if self.canvas.tool in ("brush", "erase"):
                self.canvas.set_tool("select")
        self.delete.setEnabled(editable and sheet is not None)
        self.rebox_button.setEnabled(editable and sheet is not None)
        self.roi_button.setEnabled(editable and sheet is not None)
        self.member.setEnabled(editable and sheet is not None)
        self.outfit.setEnabled(editable and self.outfit.count() > 1)
        self.approve.setEnabled(editable and bool(self.regions))
        approved_list = self.filter.currentIndex() == 1
        self.approve.setVisible(not approved_list)
        self.reopen_review.setVisible(approved_list)
        self.reopen_review.setEnabled(bool(self.regions) and self.future is None)
        self.pin_button.setEnabled(bool(self.key))
        self.pin_button.setText("取消置顶" if self.key in self.pinned else "置顶")
        self.remove_image.setEnabled(bool(self.sheets) and self.future is None)

    def load_thumbnail(self, sheet_id, revision, region):
        return clothing_icon(self.store, sheet_id, revision, (56, 72), region)

    def select_person(self, index):
        self.select_region(index)

    def current_sheet(self):
        return self.regions[self.active][0] if self.active >= 0 else None

    def save_label(self, changed_member):
        sheet = self.current_sheet()
        if sheet is None:
            return
        member = self.member.currentData() or ""
        ident = "" if changed_member else self.outfit.currentData() or ""
        try:
            index = self.sheets.index(sheet)
            active_view = self.regions[self.active][1]
            drafts = []
            for view in sheet.views:
                draft = replace(sheet, views=[view])
                if view is active_view:
                    draft = replace(draft, member=member, outfit_id=ident, status="pending", manual_label=True)
                drafts.append(draft)
            if len(drafts) == 1:
                self.store.save(drafts[0])
                self.sheets[index] = drafts[0]
            else:
                self.sheets[index:index + 1] = self.store.split_people(sheet, drafts)
        except (ValueError, OSError, DatabaseError) as error:
            self.report(error)
        self.rebuild(self.active)

    def catalog(self):
        sheet = self.current_sheet()
        dialog = CatalogDialog(self.store.catalog, self, sheet.member if sheet else "", store=self.store)
        dialog.exec()
        dialog.deleteLater()
        self.icons.clear()
        self.thumbnail.cache_clear()
        if dialog.sample_region is not None:
            self.open_sample(*dialog.sample_region)
        else:
            self.rebuild(self.active)

    def open_sample(self, sample_id, region):
        sheet = self.store.load(sample_id)
        self.hide_below.setChecked(False)
        self.refresh(source_key(sheet.path), reveal=True)
        for index, (region_sheet, view) in enumerate(self.regions):
            if region_sheet.id == sample_id and view.seq == region:
                self.select_region(index)
                self.canvas.fit_active()
                break

    def toggle_mask(self):
        self.canvas.show_mask = self.mask.isChecked()
        self.mask.setText("隐藏蒙版" if self.canvas.show_mask else "显示蒙版")
        self.canvas.refresh_overlay()

    def toggle_paint(self, tool):
        checked = self.brush.isChecked() if tool == "brush" else self.erase.isChecked()
        other = self.erase if tool == "brush" else self.brush
        other.setChecked(False)
        self.draw.setChecked(False)
        if not checked:
            self.canvas.set_tool("select")
            return
        self.canvas.brush_size = self.brush_size.value()
        self.canvas.set_tool(tool)

    def save_mask_edit(self):
        sheet = self.current_sheet()
        if sheet is None:
            return
        # A manually filled solid mask looks just like an unsegmented rectangle.
        if self.canvas.layer == "person":
            self.regions[self.active][1].method = "人工修正"
        try:
            self.store.save(sheet)
            self.canvas.refresh_overlay()
            self.icons.pop(sheet.outfit_id, None)
        except (OSError, ValueError, DatabaseError) as error:
            self.report(error)
            return

    def toggle_draw(self):
        checked = self.draw.isChecked()
        self.canvas.show_roi = False
        if checked:
            self.brush.setChecked(False)
            self.erase.setChecked(False)
        self.canvas.set_tool("add" if checked else "select")

    def end_drawing(self):
        self.draw.setChecked(False)
        self.brush.setChecked(False)
        self.erase.setChecked(False)
        self.canvas.show_roi = False
        self.canvas.set_tool("select")

    def edit_box(self, tool):
        self.end_drawing()
        self.canvas.show_roi = tool == "roi"
        self.canvas.set_tool(tool)
        label = "服装参考框" if self.canvas.show_roi else "人物框"
        self.statusBar().showMessage(f"拖动鼠标重画{label}，按 Esc 取消。", 8000)

    def add_region(self, view):
        reusable = next((item for item in self.sheets if not item.views), None)
        if reusable:
            draft = replace(reusable, status="pending", views=[view])
            self.store.save(draft)
            self.sheets[self.sheets.index(reusable)] = draft
        else:
            self.sheets.append(self.store.add_person(self.sheets[0], view))

    def draw_region(self, tool, box):
        try:
            if tool == "add":
                self.add_region(make_view(self.image, box))
                self.rebuild(len(self.regions))
            elif tool in ("roi", "rebox") and self.active >= 0:
                sheet, view = self.regions[self.active]
                current = replace(view)
                if tool == "roi":
                    current.roi = box
                else:
                    rebox(current, box)
                    if view.method == "人物框" and view.mask.getextrema() == (255, 255):
                        current.mask = self.image.crop(box).getchannel("A")
                    else:
                        current.method = "人工修正"
                draft = replace(sheet, views=[current if v is view else v for v in sheet.views])
                self.store.save(draft)
                self.sheets[self.sheets.index(sheet)] = draft
                self.rebuild(self.active)
        except (OSError, ValueError, DatabaseError) as error:
            self.report(error)
        self.end_drawing()

    def delete_region(self):
        if self.active < 0:
            return
        sheet, view = self.regions[self.active]
        try:
            self.store.delete_region(self.sheets, sheet, view)
            self.icons.clear()
            index = self.active
            self.refresh(self.key, reveal=True)
            self.select_region(min(index, len(self.regions) - 1))
        except (OSError, ValueError, DatabaseError) as error:
            self.report(error)

    def accept_image(self):
        records = [sheet for sheet in self.sheets if sheet.views]
        for index, (sheet, _) in enumerate(self.regions):
            if not self.store.catalog.contains(sheet.member, sheet.outfit_id):
                self.select_region(index)
                self.report("请为这个区域选好成员和服装。")
                return
        if records:
            row = self.images.currentRow()
            next_item = None
            if 0 <= row:
                if row + 1 < self.images.count():
                    next_item = self.images.item(row + 1)
                elif row > 0:
                    next_item = self.images.item(row - 1)
            try:
                self.store.approve(self.sheets)
                self.icons.clear()
            except (OSError, ValueError, DatabaseError) as error:
                self.report(error)
                return
            self.groups.pop(self.key, None)
            with QSignalBlocker(self.images):
                self.images.takeItem(row)
                if next_item is not None and self.images.count():
                    self.images.setCurrentItem(next_item)
            self.open_item(next_item if self.images.count() else None)

    def return_to_pending(self):
        if not self.sheets:
            return
        try:
            self.store.return_to_pending(self.sheets)
        except (OSError, ValueError, DatabaseError) as error:
            self.report(error)
            return
        self.refresh(self.key, reveal=True)

    def delete_image(self):
        if not self.sheets:
            return
        answer = QMessageBox.question(
            self, "删除整张图片", "删除这张图的所有标注和标注库内的图片副本？外部原图会保留。此操作无法撤销。",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.Cancel,
            QMessageBox.StandardButton.Cancel)
        if answer != QMessageBox.StandardButton.Yes:
            return
        try:
            self.store.delete_image(self.sheets)
        except (OSError, ValueError, DatabaseError) as error:
            self.report(error)
            return
        self.pinned.discard(self.key)
        self.save_pinned()
        self.icons.clear()
        self.refresh(fallback=self.images.currentRow())

    def import_images(self):
        files, _ = QFileDialog.getOpenFileNames(self, "导入图片", "", "图片 (*.png *.jpg *.jpeg *.webp *.bmp *.tif *.tiff)")
        if files:
            self.import_paths(files)

    def import_directory(self):
        directory = QFileDialog.getExistingDirectory(self, "导入目录及子目录中的图片")
        if directory:
            self.import_paths([directory])

    def import_paths(self, paths):
        files = list(image_paths(paths))
        pending = {}
        errors = []
        dialog = QProgressDialog("正在导入图片…", "取消", 0, len(files), self)
        dialog.setWindowModality(Qt.WindowModality.ApplicationModal)
        try:
            for index, path in enumerate(files):
                dialog.setValue(index)
                QApplication.processEvents()
                if dialog.wasCanceled():
                    break
                try:
                    sheet = self.store.load(import_image(self.store, path)[0])
                    pending[source_key(sheet.path)] = sheet.status
                except (OSError, ValueError, DatabaseError) as error:
                    errors.append(f"{path.name} · {error}")
        finally:
            dialog.close()
            dialog.deleteLater()
        if pending:
            keys = [key for key, status in pending.items() if status == "pending"]
            self.pinned.update(keys)
            self.save_pinned()
            self.hide_below.setChecked(False)
            self.refresh(keys[0] if keys else next(iter(pending)), reveal=True)
        if errors:
            self.report(f"{len(errors)} 张图片未导入。\n" + "\n".join(errors[:3]))
        self.statusBar().showMessage(f"共 {len(pending)} 张不同图片，重复导入的图片已保留原标注。", 8000)

    def start_ai(self):
        if self.sheets:
            self._start_ai([[s.id for s in self.sheets]])

    def start_bulk_ai(self):
        groups = [[r["id"] for r in rows] for rows in self.groups.values() if not self.group_approved(rows)]
        if not groups:
            self.statusBar().showMessage("当前没有待确认图片。", 6000)
            return
        self._start_ai(groups)

    def _start_ai(self, groups):
        self.end_drawing()
        self.cancelled = Event()
        self.progress = SimpleQueue()
        self.dialog = QProgressDialog("正在检测、分割与识别…", "取消", 0, len(groups), self)
        self.dialog.setWindowModality(Qt.WindowModality.ApplicationModal)
        self.dialog.setMinimumDuration(0)
        self.dialog.canceled.connect(self.cancelled.set)
        self.dialog.setValue(0)
        self.centralWidget().setEnabled(False)
        self.future = self.worker.submit(_run_ai, self.store.path, self.store.catalog.path, groups,
                                         self.progress, self.cancelled)
        self.timer.start(100)

    def checkpoint_file(self):
        return self.store.path.parent / "review_checkpoint.json"

    def pinned_file(self):
        return self.store.path.parent / "pinned_imports.json"

    def load_pinned(self):
        path = self.pinned_file()
        if not path.is_file():
            return set()
        try:
            keys = json.loads(path.read_text(encoding="utf-8"))
            return {k for k in keys if isinstance(k, str)} if isinstance(keys, list) else set()
        except (OSError, ValueError):
            return set()

    def save_pinned(self):
        try:
            write_json(self.pinned_file(), sorted(self.pinned))
        except OSError as error:
            self.report(error)

    def load_checkpoint(self):
        path = self.checkpoint_file()
        if not path.is_file():
            return None
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            return data if isinstance(data, dict) and isinstance(data.get("key"), str) else None
        except (OSError, ValueError):
            return None

    def toggle_pin(self):
        if self.key:
            self.pinned.symmetric_difference_update({self.key})
            self.save_pinned()
            self.refresh(self.key, reveal=True)

    def set_checkpoint(self):
        if not self.key:
            return
        self.checkpoint = {"key": self.key, "title": self.title.text()}
        try:
            write_json(self.checkpoint_file(), self.checkpoint)
        except OSError as error:
            self.report(error)
            return
        self.refresh(self.key, reveal=True)
        self.statusBar().showMessage(f"节点已设置：{self.title.text()}", 6000)

    def jump_checkpoint(self):
        if not self.checkpoint:
            return
        key = self.checkpoint.get("key")
        if not key:
            return
        self.refresh(key, reveal=True)
        for row in range(self.images.count()):
            item = self.images.item(row)
            if item.data(Qt.ItemDataRole.UserRole) == key:
                self.images.setCurrentItem(item)
                self.images.scrollToItem(
                    item, QAbstractItemView.ScrollHint.PositionAtCenter)
                return

    def toggle_hide_below(self):
        self.refresh(self.key if not self.hide_below.isChecked() else None,
                     fallback=self.images.currentRow())

    def show_approved_outfits(self):
        dialog = ApprovedOutfitsDialog(self.store, self)
        dialog.exec()
        dialog.deleteLater()
        if dialog.sample_region is not None:
            self.open_sample(*dialog.sample_region)
        else:
            self.refresh(self.key, fallback=self.images.currentRow())

    def start_sync(self):
        self.end_drawing()
        self.syncing = True
        self.future = self.worker.submit(_sync, self.store.dataset, self.store.catalog.path)
        self.centralWidget().setEnabled(False)
        self.statusBar().showMessage("正在同步已通过的标注…")
        self.timer.start(100)

    def finish_job(self):
        if self.future is None:
            return
        if not self.syncing and not self.cancelled.is_set():
            while not self.progress.empty():
                self.dialog.setValue(self.progress.get())
        if not self.future.done():
            return
        self.timer.stop()
        future, self.future = self.future, None
        self.centralWidget().setEnabled(True)
        syncing, self.syncing = self.syncing, False
        if not syncing:
            self.dialog.close()
            self.dialog.deleteLater()
            self.refresh(self.key, reveal=True)
        try:
            result = future.result()
            if syncing:
                message = ("同步完成 · {images} 张图片 · {people} 个人物 · 新增 {added} · "
                           "更新 {updated} · 删除 {removed} · 不变 {unchanged}").format(**result)
            else:
                processed, updated, failed, errors = result
                message = f"已处理 {processed} 张，更新 {updated} 张，失败 {failed} 张。"
                if errors:
                    self.report(message + "\n" + "\n".join(errors))
                if not updated and not failed:
                    message += " 当前无需补标或未检测到人物，可手动框选。"
            self.statusBar().showMessage(message, 16000)
        except Exception as error:
            self.statusBar().clearMessage()
            self.report(error)

    def closeEvent(self, event):
        if self.future is not None:
            self.statusBar().showMessage("请等当前任务完成。")
            event.ignore()
            return
        self.worker.shutdown(wait=False)
        event.accept()
