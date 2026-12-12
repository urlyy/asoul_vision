import sqlite3
from contextlib import closing
from threading import Event

from PIL.ImageQt import ImageQt
from PySide6.QtCore import QObject, QRunnable, QSignalBlocker, QSize, Qt, QThreadPool, Signal
from PySide6.QtGui import QIcon, QImage, QPixmap
from PySide6.QtWidgets import (
    QAbstractItemView, QComboBox, QDialog, QDialogButtonBox, QFormLayout,
    QHeaderView, QHBoxLayout, QLabel, QLineEdit, QListWidget, QListWidgetItem, QMessageBox, QPushButton,
    QTableWidget, QTableWidgetItem, QVBoxLayout,
)

from ..catalog import MEMBERS
from .directory import Outfit, OutfitCatalog
from .dataset import Store, source_key


def clothing_thumbnail(store, sheet_id, revision, size, region):
    try:
        sheet = store.load(sheet_id)
        view = next((v for v in sheet.views if v.seq == region), None)
        if sheet.rev != revision or view is None:
            return QImage()
        preview = store.image(sheet).crop(view.box)
        preview.putalpha(view.mask)
        preview.thumbnail(size)
        return ImageQt(preview).copy()
    except (OSError, ValueError, KeyError, sqlite3.Error):
        return QImage()


def clothing_icon(store, sheet_id, revision, size, region=0):
    return thumbnail_icon(clothing_thumbnail(store, sheet_id, revision, size, region))


def thumbnail_icon(image):
    return QIcon(QPixmap.fromImage(image)) if not image.isNull() else QIcon()


class ThumbnailLoader(QObject):
    ready = Signal(object, int, QImage)

    def __init__(self, dialog):
        super().__init__(dialog)
        self.cancelled = Event()
        dialog.finished.connect(self.cancel)

    def cancel(self, *_):
        self.cancelled.set()

    def start(self, source, jobs, size):
        self.cancel()
        self.cancelled = Event()
        if not jobs:
            return
        cancelled = self.cancelled

        def load():
            try:
                with closing(Store(source.path, readonly=True, catalog_path=source.catalog.path)) as store:
                    for row, (sheet_id, revision, region) in jobs:
                        if cancelled.is_set():
                            break
                        image = clothing_thumbnail(store, sheet_id, revision, size, region)
                        if not cancelled.is_set():
                            self.ready.emit(cancelled, row, image)
            except (OSError, ValueError, sqlite3.Error):
                return
            except RuntimeError:
                if not cancelled.is_set():
                    raise

        QThreadPool.globalInstance().start(QRunnable.create(load))


class SamplesDialog(QDialog):
    def __init__(self, store, entry, parent):
        super().__init__(parent)
        self.store = store
        self.entry = entry
        self.sample_region = None
        self.setWindowTitle(f"{MEMBERS[entry.member]} × {entry.name} · 样本")
        self.resize(680, 470)
        layout = QVBoxLayout(self)
        self.images = QListWidget()
        self.images.setIconSize(QSize(96, 120))
        self.images.setWordWrap(True)
        self.thumbnails = ThumbnailLoader(self)
        self.thumbnails.ready.connect(self._thumbnail_ready)
        layout.addWidget(self.images)
        self.summary = QLabel()
        layout.addWidget(self.summary)
        buttons = QDialogButtonBox()
        self.jump = buttons.addButton("跳转到图片", QDialogButtonBox.ButtonRole.ActionRole)
        self.jump.clicked.connect(self._jump)
        self.images.itemDoubleClicked.connect(self._jump)
        self.choose = buttons.addButton("设为下拉预览", QDialogButtonBox.ButtonRole.ActionRole)
        buttons.addButton("完成", QDialogButtonBox.ButtonRole.AcceptRole)
        self.choose.clicked.connect(self._choose)
        buttons.accepted.connect(self.accept)
        layout.addWidget(buttons)
        self.images.currentItemChanged.connect(self._update_button)
        self._populate()

    def _populate(self):
        rows = self.store.catalog.samples(self.entry.id)
        preview = self.store.catalog.preview_sample(self.entry.id)
        self.images.clear()
        self.summary.setText(f"{len(rows)} 个人物区域" if rows else "这个组合还没有人物区域。")
        jobs = []
        for row, (ident, rev, path, notes, status, region, _) in enumerate(rows):
            source = notes.split("\n", 1)[0].removeprefix("录播原图 ") if path.startswith("@frames/") else source_key(path)
            source = source.replace("\\", "/").rsplit("/", 1)[-1]
            detail = "已通过" if status == "known" else "待确认"
            selected = preview is not None and (ident, region) == (preview[0], preview[5])
            if selected:
                detail += " · 当前预览"
            jobs.append((row, (ident, rev, region)))
            item = QListWidgetItem(f"{source}\n区域 {region + 1} · {detail}")
            item.setData(Qt.ItemDataRole.UserRole, (ident, region))
            item.setSizeHint(QSize(0, 124))
            self.images.addItem(item)
            if selected:
                self.images.setCurrentItem(item)
        self.thumbnails.start(self.store, jobs, (96, 120))
        self._update_button()

    def _thumbnail_ready(self, cancelled, row, image):
        if not cancelled.is_set():
            self.images.item(row).setIcon(thumbnail_icon(image))
            self._update_button()

    def _update_button(self, *_):
        item = self.images.currentItem()
        self.jump.setEnabled(item is not None)
        self.choose.setEnabled(item is not None and not item.icon().isNull())

    def _jump(self, *_):
        item = self.images.currentItem()
        if item is not None:
            self.sample_region = item.data(Qt.ItemDataRole.UserRole)
            self.accept()

    def _choose(self):
        item = self.images.currentItem()
        if item is None:
            return
        try:
            self.store.catalog.set_preview(self.entry, *item.data(Qt.ItemDataRole.UserRole))
            self._populate()
        except (OSError, ValueError, sqlite3.Error) as error:
            QMessageBox.warning(self, "无法选择预览", str(error))


class OutfitForm(QDialog):
    def __init__(self, catalog, parent, entry=None, member=""):
        super().__init__(parent)
        self.catalog = catalog
        self.entry = entry
        self.outfit_id = None
        self.drafts = {}
        self.setWindowTitle("编辑服装" if entry else "登记服装")
        self.setMinimumWidth(320)
        layout = QVBoxLayout(self)
        fields = QFormLayout()
        self.member = QComboBox(self)
        self.member.addItem("选择成员", "")
        for key, text in MEMBERS.items():
            self.member.addItem(text, key)
        self.last_member = entry.member if entry else member
        self.member.setCurrentIndex(max(0, self.member.findData(self.last_member)))
        if self.last_member in MEMBERS:
            self.member.hide()
        else:
            fields.addRow("成员", self.member)
        self.name = QLineEdit(entry.name if entry else self.drafts.get(self.last_member, ""))
        self.name.setPlaceholderText("输入这位成员的服装名")
        fields.addRow("服装名", self.name)
        layout.addLayout(fields)
        buttons = QDialogButtonBox()
        self.submit = buttons.addButton("保存修改" if entry else "登记", QDialogButtonBox.ButtonRole.AcceptRole)
        self.submit.setObjectName("primary")
        buttons.addButton("取消", QDialogButtonBox.ButtonRole.RejectRole)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)
        self.name.textChanged.connect(self._validate)
        self.member.currentIndexChanged.connect(self._switch_member)
        self._validate()
        self.name.selectAll()
        if self.last_member in MEMBERS:
            self.name.setFocus()

    def _switch_member(self):
        if self.entry is not None:
            return
        if self.last_member in MEMBERS:
            self.drafts[self.last_member] = self.name.text()
        self.last_member = self.member.currentData()
        self.name.setText(self.drafts.get(self.last_member, ""))
        self._validate()

    def _validate(self):
        has_member = self.member.currentData() in MEMBERS
        self.name.setEnabled(has_member)
        self.submit.setEnabled(has_member and bool(self.name.text().strip()))

    def accept(self):
        if not self.submit.isEnabled():
            return
        try:
            if self.entry is None:
                self.outfit_id = self.catalog.register(self.member.currentData(), self.name.text().strip())
            else:
                self.catalog.edit(self.entry, self.name.text().strip())
                self.outfit_id = self.entry.id
        except (OSError, ValueError, sqlite3.Error) as exc:
            QMessageBox.warning(self, "无法保存目录项", str(exc))
            return
        super().accept()


class CatalogDialog(QDialog):

    def __init__(self, catalog: OutfitCatalog, parent=None, member="", *, store=None):
        super().__init__(parent)
        self.catalog = catalog
        self.store = store
        self.source_member = member if member in MEMBERS else ""
        self.entries: list[Outfit] = []
        self.setWindowTitle("服装目录")
        self.resize(720, 455)
        layout = QVBoxLayout(self)
        actions = QHBoxLayout()
        actions.addWidget(QLabel("成员"))
        self.member_filter = QComboBox()
        self.member_filter.addItem("全部成员", "")
        for key, text in MEMBERS.items():
            self.member_filter.addItem(text, key)
        self.member_filter.setCurrentIndex(max(0, self.member_filter.findData(self.source_member)))
        actions.addWidget(self.member_filter)
        new = QPushButton("登记服装…")
        new.setObjectName("primary")
        new.clicked.connect(self._add)
        self.edit = QPushButton("编辑…")
        self.edit.clicked.connect(self._edit)
        self.sample_region = None
        self.samples = QPushButton("查看样本…")
        self.samples.clicked.connect(self._samples)
        self.samples.setVisible(store is not None)
        for button in (new, self.samples, self.edit):
            actions.addWidget(button)
        actions.addStretch()
        layout.addLayout(actions)
        self.table = QTableWidget(0, 4)
        self.table.setHorizontalHeaderLabels(["成员", "服装名", "已选用", "预览"])
        self.table.horizontalHeaderItem(2).setToolTip("已选用该成员这套服装的标注或草稿数")
        self.table.horizontalHeader().setMinimumSectionSize(52)
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        self.table.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeMode.Stretch)
        self.table.setColumnHidden(3, store is None)
        self.table.setIconSize(QSize(56, 72))
        self.table.horizontalHeader().setSectionResizeMode(3, QHeaderView.ResizeMode.Fixed)
        self.table.setColumnWidth(3, 72)
        self.thumbnails = ThumbnailLoader(self)
        self.thumbnails.ready.connect(self._thumbnail_ready)
        if store is not None:
            self.table.verticalHeader().setDefaultSectionSize(76)
        self.table.verticalHeader().hide()
        self.table.setAlternatingRowColors(True)
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.table.itemSelectionChanged.connect(self._enable)
        self.table.itemDoubleClicked.connect(self._edit)
        layout.addWidget(self.table)
        self.info = QLabel()
        layout.addWidget(self.info)
        buttons = QDialogButtonBox()
        buttons.addButton("完成", QDialogButtonBox.ButtonRole.AcceptRole)
        buttons.accepted.connect(self.accept)
        layout.addWidget(buttons)
        self.member_filter.currentIndexChanged.connect(lambda _: self._refresh())
        self._refresh()

    def _refresh(self, selected=None):
        member = self.member_filter.currentData()
        self.entries = self.catalog.list(member or None)
        jobs = []
        with QSignalBlocker(self.table):
            self.table.setRowCount(0)
            self.table.setRowCount(len(self.entries))
            for row, entry in enumerate(self.entries):
                self.table.setItem(row, 0, QTableWidgetItem(MEMBERS[entry.member]))
                item = QTableWidgetItem(entry.name)
                item.setToolTip(entry.id)
                self.table.setItem(row, 1, item)
                uses = QTableWidgetItem(str(entry.uses))
                uses.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
                self.table.setItem(row, 2, uses)
                if self.store is not None:
                    sample = self.catalog.preview_sample(entry.id)
                    if sample:
                        jobs.append((row, (sample[0], sample[1], sample[5])))
                    preview = QTableWidgetItem("" if sample else "—")
                    preview.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
                    self.table.setItem(row, 3, preview)
                if entry.id == selected:
                    self.table.selectRow(row)
        if self.store is not None:
            self.thumbnails.start(self.store, jobs, (56, 72))
        scope = MEMBERS[member] if member else "全部成员"
        self.info.setText(f"{scope} · 已登记 {len(self.entries)} 条成员服装记录")
        self._enable()

    def _thumbnail_ready(self, cancelled, row, image):
        if not cancelled.is_set():
            item = self.table.item(row, 3)
            item.setIcon(thumbnail_icon(image))
            if image.isNull():
                item.setText("—")

    def _selected_entry(self):
        rows = self.table.selectionModel().selectedRows()
        if not rows:
            return None
        return self.entries[rows[0].row()]

    def _enable(self):
        entry = self._selected_entry()
        self.edit.setEnabled(entry is not None)
        self.samples.setEnabled(entry is not None and self.store is not None)

    def _samples(self):
        entry = self._selected_entry()
        if entry and self.store:
            dialog = SamplesDialog(self.store, entry, self)
            dialog.exec()
            if dialog.sample_region is not None:
                self.sample_region = dialog.sample_region
                self.accept()
            else:
                self._refresh(entry.id)

    def _add(self):
        scope = self.member_filter.currentData()
        form = OutfitForm(self.catalog, self, member=scope)
        if form.exec() == QDialog.DialogCode.Accepted:
            owner = form.member.currentData()
            if scope and owner != scope:
                with QSignalBlocker(self.member_filter):
                    self.member_filter.setCurrentIndex(self.member_filter.findData(owner))
            self._refresh(form.outfit_id)

    def _edit(self, *_):
        entry = self._selected_entry()
        if entry:
            form = OutfitForm(self.catalog, self, entry)
            form.exec()
            self._refresh(entry.id)
