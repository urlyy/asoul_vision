"""Native, paged gallery of approved views. Send the entire source back for review."""

from collections import defaultdict
import sqlite3

from PySide6.QtCore import QSize, QSignalBlocker
from PySide6.QtWidgets import (
    QComboBox, QDialog, QHBoxLayout, QLabel, QListWidget, QListWidgetItem,
    QMessageBox, QPushButton, QVBoxLayout,
)

from ..catalog import MEMBERS
from .catalog_gui import ThumbnailLoader, thumbnail_icon
from .dataset import source_key, source_name


class ApprovedOutfitsDialog(QDialog):
    PAGE_SIZE = 60

    def __init__(self, store, parent=None):
        super().__init__(parent)
        self.store = store
        self.sample_region = None
        self.setWindowTitle("已通过画廊")
        self.resize(1140, 790)
        layout = QVBoxLayout(self)
        filters = QHBoxLayout()
        self.member = QComboBox()
        self.member.addItem("全部成员", "")
        for key, text in MEMBERS.items():
            self.member.addItem(text, key)
        self.outfit = QComboBox()
        self.summary = QLabel()
        filters.addWidget(self.member)
        filters.addWidget(self.outfit)
        filters.addStretch()
        filters.addWidget(self.summary)
        layout.addLayout(filters)
        self.images = QListWidget()
        self.images.setViewMode(QListWidget.ViewMode.IconMode)
        self.images.setResizeMode(QListWidget.ResizeMode.Adjust)
        self.images.setMovement(QListWidget.Movement.Static)
        self.images.setIconSize(QSize(160, 198))
        self.images.setGridSize(QSize(182, 242))
        self.images.setWordWrap(True)
        self.images.itemDoubleClicked.connect(self.open_image)
        layout.addWidget(self.images, 1)
        self.loader = ThumbnailLoader(self)
        self.loader.ready.connect(self.show_thumbnail)
        control = QHBoxLayout()
        self.previous = QPushButton("上一页")
        self.previous.clicked.connect(lambda: self.show_page(self.page - 1))
        self.next = QPushButton("下一页")
        self.next.clicked.connect(lambda: self.show_page(self.page + 1))
        control.addWidget(self.previous)
        control.addWidget(self.next)
        control.addStretch()
        self.jump = QPushButton("查看整图")
        self.jump.clicked.connect(self.open_image)
        control.addWidget(self.jump)
        self.reopen = QPushButton("整图退回待确认")
        self.reopen.clicked.connect(self.push_back)
        control.addWidget(self.reopen)
        close = QPushButton("关闭")
        close.clicked.connect(self.accept)
        control.addWidget(close)
        layout.addLayout(control)
        self.images.currentItemChanged.connect(self.selection_changed)
        self.member.currentIndexChanged.connect(self.update_outfits)
        self.outfit.currentIndexChanged.connect(self.filter)
        self.reload()
        self.update_outfits()

    def reload(self):
        self.groups = defaultdict(list)
        self.rows = []
        order = {member: i for i, member in enumerate(MEMBERS)}
        entries = sorted(self.store.catalog.list(), key=lambda e: order[e.member])
        rank = {e.id: i for i, e in enumerate(entries)}
        for row in self.store.db.execute("""SELECT s.id,s.rev,s.status,s.path,s.notes,s.member,s.outfit_id,v.seq
                                          FROM sheets s LEFT JOIN views v ON v.sheet=s.id ORDER BY s.id,v.seq"""):
            self.groups[source_key(row["path"])].append(row)
        for rows in self.groups.values():
            if all(row["status"] == "known" for row in rows):
                self.rows.extend(row for row in rows if row["seq"] is not None)
        self.rows.sort(key=lambda r: (rank.get(r["outfit_id"], len(rank)), -r["id"], r["seq"]))
        self.entries = entries

    def update_outfits(self):
        member = self.member.currentData()
        with QSignalBlocker(self.outfit):
            self.outfit.clear()
            self.outfit.addItem("全部衣款", "")
            for entry in self.entries:
                if not member or entry.member == member:
                    title = entry.name if member else f"{MEMBERS[entry.member]} · {entry.name}"
                    self.outfit.addItem(title, entry.id)
        self.filter()

    def filter(self, *_):
        member, ident = self.member.currentData(), self.outfit.currentData()
        self.filtered = [row for row in self.rows if (not member or member == row["member"])
                         and (not ident or row["outfit_id"] == ident)]
        self.show_page(0)

    def show_page(self, page):
        self.loader.cancel()
        self.images.clear()
        total = max(1, (len(self.filtered) + self.PAGE_SIZE - 1) // self.PAGE_SIZE)
        self.page = max(0, min(page, total - 1))
        self.previous.setEnabled(self.page > 0)
        self.next.setEnabled(self.page + 1 < total)
        start = self.page * self.PAGE_SIZE
        jobs = []
        for index, row in enumerate(self.filtered[start:start + self.PAGE_SIZE]):
            title = source_name(row["path"], row["notes"])
            outfit = f"{MEMBERS.get(row['member'], '')} · {self.store.catalog.name(row['outfit_id'])}"
            item = QListWidgetItem(title)
            item.setToolTip(f"{outfit}\n{row['notes'].splitlines()[0] if row['notes'] else source_key(row['path'])}\n"
                            f"记录 {row['id']} · 区域 {row['seq'] + 1}")
            self.images.addItem(item)
            jobs.append((index, (row["id"], row["rev"], row["seq"])))
        self.loader.start(self.store, jobs, (160, 198))
        count = len({source_key(row["path"]) for row in self.filtered})
        self.summary.setText(f"{count} 张图片 · {len(self.filtered)} 个区域 · 第 {self.page + 1}/{total} 页")
        self.selection_changed()

    def selection_changed(self, *_):
        enabled = self.images.currentRow() >= 0
        self.reopen.setEnabled(enabled)
        self.jump.setEnabled(enabled)

    def show_thumbnail(self, cancelled, row, image):
        if not cancelled.is_set():
            item = self.images.item(row)
            item.setIcon(thumbnail_icon(image))
            if image.isNull():
                item.setText(item.text() + " · 缺图")

    def selected(self):
        index = self.images.currentRow()
        if index >= 0:
            return self.filtered[self.page * self.PAGE_SIZE + index]
        return None

    def open_image(self, *_):
        row = self.selected()
        if row is not None:
            self.sample_region = (row["id"], row["seq"])
            self.accept()

    def push_back(self):
        row = self.selected()
        if row is None:
            return
        key = source_key(row["path"])
        try:
            revisions = {r["id"]: r["rev"] for r in self.groups[key]}
            sheets = [self.store.load(ident) for ident in revisions]
            if any(s.rev != revisions[s.id] for s in sheets):
                raise ValueError("图片已更新，请重新打开画廊。")
            self.store.return_to_pending(sheets)
        except (KeyError, ValueError, sqlite3.Error, OSError) as error:
            QMessageBox.warning(self, "无法退回", str(error))
            return
        self.rows = [r for r in self.rows if r["id"] not in revisions]
        self.filtered = [r for r in self.filtered if r["id"] not in revisions]
        self.show_page(self.page)
