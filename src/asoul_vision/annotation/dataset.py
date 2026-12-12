"""Transactional review storage. One source image can contain several sheets and views."""

import io
import json
from pathlib import Path
import sqlite3
import uuid
from dataclasses import dataclass, replace
from datetime import datetime

from PIL import Image, ImageOps

from ..assets import digest
from ..catalog import MEMBERS
from .directory import OutfitCatalog

STATUSES = ("pending", "known")
IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff"}
Box = tuple[int, int, int, int]


@dataclass
class View:
    box: Box
    mask: Image.Image
    roi: Box
    cloth_mask: Image.Image | None = None
    method: str = "手动"
    seq: int | None = None


@dataclass
class Sheet:
    id: int
    path: str
    member: str
    outfit_id: str
    status: str
    width: int
    height: int
    notes: str
    rev: int
    views: list[View]
    sha256: str
    nbytes: int
    mtime: int
    returned_at: str = ""
    is_complete: bool = True
    manual_label: bool = False


def source_key(path: str) -> str:
    path = path.partition("/#person/")[0]
    return path.partition("#p")[0] if path.startswith("@frames/") else path


def default_roi(box: Box) -> Box:
    """Propose an upper-body reference in sheet coordinates."""
    x, y, right, bottom = box
    w, h = right - x, bottom - y
    return x + int(w * .08), y + int(h * .24), right - int(w * .08), bottom - int(h * .31)


def intersect(a: Box, b: Box) -> Box | None:
    left, top = max(a[0], b[0]), max(a[1], b[1])
    right, bottom = min(a[2], b[2]), min(a[3], b[3])
    return (left, top, right, bottom) if left < right and top < bottom else None


def rebox(view: View, newbox: Box):
    x, y, right, bottom = newbox
    if right <= x or bottom <= y:
        raise ValueError("人框的宽和高必须为正数。")
    offset = (view.box[0] - x, view.box[1] - y)

    def reposition(layer):
        dest = Image.new("L", (right - x, bottom - y))
        dest.paste(layer, offset)
        return dest

    view.mask = reposition(view.mask)
    if view.cloth_mask is not None:
        view.cloth_mask = reposition(view.cloth_mask)
    view.roi = intersect(view.roi, newbox) or default_roi(newbox)
    view.box = newbox


def png_bytes(layer: Image.Image) -> bytes:
    out = io.BytesIO()
    layer.save(out, "PNG", compress_level=1)
    return out.getvalue()


def read_layer(blob: bytes) -> Image.Image:
    with Image.open(io.BytesIO(blob)) as im:
        return im.convert("L")


def validate(sheet: Sheet):
    unassigned = sheet.member == "" and sheet.status == "pending"
    if (sheet.member not in MEMBERS and not unassigned) or sheet.status not in STATUSES:
        raise ValueError("人物或审核状态无效。")
    if sheet.status == "known" and not sheet.outfit_id:
        raise ValueError("请先为当前成员选择一套已登记的服装。")
    if sheet.status == "known" and not sheet.views:
        raise ValueError("确认人物前请保留至少一个视图。")
    frame = (0, 0, sheet.width, sheet.height)
    for view in sheet.views:
        if intersect(frame, view.box) != view.box or intersect(view.box, view.roi) != view.roi:
            raise ValueError("请将人框放在原图内，服装参考框放在人框内。")
        size = (view.box[2] - view.box[0], view.box[3] - view.box[1])
        for layer in (view.mask, view.cloth_mask):
            if layer is not None and (layer.mode != "L" or layer.size != size):
                raise ValueError("蒙版尺寸与人物框不匹配。")
        if sheet.status == "known" and not view.mask.getbbox():
            raise ValueError("视图的人像蒙版为空，请修正或移除该视图。")


def create_schema(db: sqlite3.Connection, gallery: Path):
    db.execute("CREATE TABLE IF NOT EXISTS settings(key TEXT PRIMARY KEY, value TEXT NOT NULL)")
    db.execute("INSERT OR IGNORE INTO settings VALUES('gallery',?)", (str(gallery),))
    db.execute("""CREATE TABLE IF NOT EXISTS sheets(
        id INTEGER PRIMARY KEY AUTOINCREMENT, path TEXT NOT NULL UNIQUE, member TEXT NOT NULL,
        outfit_id TEXT NOT NULL, status TEXT NOT NULL CHECK(status IN ('pending','known')),
        width INTEGER NOT NULL, height INTEGER NOT NULL, notes TEXT NOT NULL,
        rev INTEGER NOT NULL, sha256 TEXT NOT NULL, nbytes INTEGER NOT NULL, mtime INTEGER NOT NULL,
        returned_at TEXT NOT NULL DEFAULT '', is_complete INTEGER NOT NULL DEFAULT 1,
        manual_label INTEGER NOT NULL DEFAULT 0,
        CHECK(status != 'known' OR (member != '' AND outfit_id != ''))
    )""")
    db.execute("CREATE INDEX IF NOT EXISTS by_outfit ON sheets(outfit_id)")
    db.execute("CREATE INDEX IF NOT EXISTS by_digest ON sheets(sha256)")
    db.execute("""CREATE TABLE IF NOT EXISTS views(
        sheet INTEGER NOT NULL REFERENCES sheets(id) ON DELETE CASCADE, seq INTEGER NOT NULL,
        box TEXT NOT NULL, roi TEXT NOT NULL, mask BLOB NOT NULL, cloth BLOB,
        method TEXT NOT NULL, PRIMARY KEY(sheet, seq)
    )""")


class Store:
    def __init__(self, db_path: Path, *, dataset: Path | None = None,
                 readonly=False, catalog_path: Path | None = None):
        self.path = Path(db_path).resolve()
        self.dataset = Path(dataset).resolve() if dataset is not None else self.path.parent.parent
        if readonly:
            self.db = sqlite3.connect(self.path.as_uri() + "?mode=ro", timeout=30, uri=True)
        else:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.db = sqlite3.connect(self.path, timeout=30)
        self.db.row_factory = sqlite3.Row
        try:
            self.db.execute("PRAGMA foreign_keys=ON")
            columns = {row[1] for row in self.db.execute("PRAGMA table_info(sheets)")}
            if columns and "outfit_id" not in columns:
                raise ValueError("请先迁移旧标注库，禁止直接修改原库。")
            if not readonly:
                self.db.execute("PRAGMA journal_mode=WAL")
                with self.db:
                    self.db.execute("BEGIN IMMEDIATE")
                    create_schema(self.db, Path("gallery"))
            row = self.db.execute("SELECT value FROM settings WHERE key='gallery'").fetchone()
            if row is None:
                raise ValueError("标注库缺少图库路径。")
            self.gallery = (self.path.parent / row[0]).resolve()
            self.catalog = OutfitCatalog(self.db, catalog_path)
        except Exception:
            self.close()
            raise

    def close(self):
        self.db.close()

    @property
    def managed_root(self):
        return self.path.parent / "frames"

    def resolve_source(self, relative: str) -> Path:
        relative = source_key(relative)
        if relative.startswith("@frames/"):
            root = self.managed_root
            relative = relative.removeprefix("@frames/")
        else:
            root = self.gallery
        path = (root / relative).resolve()
        if not path.is_relative_to(root.resolve()):
            raise ValueError("源图路径超出图库目录。")
        return path

    def list_sheets(self):
        sql = "SELECT id,path,member,outfit_id,status,notes,returned_at,rev,is_complete FROM sheets ORDER BY member,path"
        return [dict(row) for row in self.db.execute(sql)]

    def load(self, sheet_id: int) -> Sheet:
        row = self.db.execute("SELECT * FROM sheets WHERE id=?", (sheet_id,)).fetchone()
        if row is None:
            raise KeyError(f"找不到图集记录 {sheet_id}")
        views = []
        for v in self.db.execute("SELECT * FROM views WHERE sheet=? ORDER BY seq", (sheet_id,)):
            views.append(View(tuple(json.loads(v["box"])), read_layer(v["mask"]), tuple(json.loads(v["roi"])),
                              read_layer(v["cloth"]) if v["cloth"] is not None else None, v["method"], v["seq"]))
        return Sheet(**dict(row), views=views)

    def image(self, sheet: Sheet) -> Image.Image:
        src = self.resolve_source(sheet.path)
        stat = src.stat()
        if (stat.st_size, stat.st_mtime_ns) != (sheet.nbytes, sheet.mtime) and digest(src) != sheet.sha256:
            raise ValueError(f"原图已变更，为避免坐标错位，请恢复原图或另建标注库。\n{src}")
        with Image.open(src) as im:
            if sheet.path.startswith("@frames/"):
                return ImageOps.exif_transpose(im).convert("RGBA")
            return im.convert("RGBA")

    def _validate(self, sheet):
        validate(sheet)
        if sheet.outfit_id and not self.catalog.contains(sheet.member, sheet.outfit_id):
            raise ValueError("请先为这位成员登记这套服装。")

    def _write_views(self, sheet):
        seq = max((v.seq for v in sheet.views if v.seq is not None), default=-1) + 1
        for v in sheet.views:
            if v.seq is None:
                v.seq = seq
                seq += 1
            self.db.execute("INSERT INTO views VALUES(?,?,?,?,?,?,?)", (
                sheet.id, v.seq, json.dumps(v.box), json.dumps(v.roi), png_bytes(v.mask),
                png_bytes(v.cloth_mask) if v.cloth_mask is not None else None, v.method))

    def _insert_sheet(self, sheet):
        row = self.db.execute("""INSERT INTO sheets(
            path,member,outfit_id,status,width,height,notes,rev,sha256,nbytes,mtime,returned_at,is_complete,manual_label)
            VALUES(:path,:member,:outfit_id,:status,:width,:height,:notes,:rev,:sha256,:nbytes,:mtime,
                   :returned_at,:is_complete,:manual_label)""", vars(sheet))
        sheet.id = row.lastrowid
        self._write_views(sheet)
        return sheet.id

    def insert_many(self, sheets):
        for sheet in sheets:
            self._validate(sheet)
        with self.db:
            self.db.execute("BEGIN IMMEDIATE")
            return [self._insert_sheet(sheet) for sheet in sheets]

    @staticmethod
    def _new_person(sheet, **changes):
        path = f"{source_key(sheet.path)}/#person/{uuid.uuid4().hex}"
        return replace(sheet, id=0, path=path, rev=0, **changes)

    def add_person(self, sheet: Sheet, view: View) -> Sheet:
        person = self._new_person(sheet, member="", outfit_id="", status="pending",
                                  views=[view], manual_label=False)
        self._validate(person)
        with self.db:
            self.db.execute("BEGIN IMMEDIATE")
            if not self.db.execute("SELECT 1 FROM sheets WHERE id=? AND rev=?", (sheet.id, sheet.rev)).fetchone():
                raise ValueError("图片已更新，请重新打开后再编辑。")
            self._insert_sheet(person)
        return person

    def split_people(self, sheet: Sheet, drafts: list[Sheet]) -> list[Sheet]:
        first, *others = drafts
        added = [self._new_person(draft) for draft in others]
        self.save_many([first], added=added, split_from=sheet, group=None if sheet.views else [sheet])
        return [first, *added]

    def save(self, sheet: Sheet):
        self.save_many([sheet])

    def save_many(self, sheets, *, added=(), removed=(), split_from=None, group=None):
        for sheet in [*sheets, *added]:
            self._validate(sheet)
        with self.db:
            self.db.execute("BEGIN IMMEDIATE")
            if group:
                self._check_group(group)
            for sheet in removed:
                cur = self.db.execute("DELETE FROM sheets WHERE id=? AND rev=?", (sheet.id, sheet.rev))
                if cur.rowcount != 1:
                    raise ValueError("记录已更新，请重新打开后再编辑。")
                self.db.execute("DELETE FROM settings WHERE key GLOB 'outfit_preview:*' AND value GLOB ?",
                                (f"{sheet.id}:*",))
            for sheet in sheets:
                cur = self.db.execute("""UPDATE sheets SET member=?,outfit_id=?,status=?,returned_at=?,
                                      rev=rev+1,is_complete=?,manual_label=? WHERE id=? AND rev=?""",
                                      (sheet.member, sheet.outfit_id, sheet.status,
                                       "" if sheet.status == "known" else sheet.returned_at,
                                       sheet.is_complete, sheet.manual_label, sheet.id, sheet.rev))
                if cur.rowcount != 1:
                    raise ValueError("另一窗口已更新这张图。请重新打开此记录再编辑。")
                self.db.execute("DELETE FROM views WHERE sheet=?", (sheet.id,))
                self._write_views(sheet)
            for person in added:
                self._insert_sheet(person)
            if split_from:
                for person, old in zip(added, split_from.views[1:]):
                    self.db.execute(
                        "UPDATE settings SET value=? WHERE key GLOB 'outfit_preview:*' AND value=?",
                        (f"{person.id}:{person.views[0].seq}", f"{split_from.id}:{old.seq}"))
            # Removed regions or relabelled views no longer point at the selected outfit.
            for sheet in sheets:
                self.db.execute("""DELETE FROM settings WHERE key GLOB 'outfit_preview:*' AND value GLOB ?
                    AND NOT EXISTS (SELECT 1 FROM views WHERE sheet=?
                        AND key='outfit_preview:' || ? AND value=sheet || ':' || seq)""",
                    (f"{sheet.id}:*", sheet.id, sheet.outfit_id))
        for sheet in sheets:
            sheet.rev += 1
            if sheet.status == "known":
                sheet.returned_at = ""

    def _check_group(self, sheets):
        first = sheets[0]
        key = source_key(first.path)
        rows = self.db.execute("SELECT id,rev,path FROM sheets WHERE sha256=?", (first.sha256,))
        current = {(row[0], row[1]) for row in rows if source_key(row[2]) == key}
        if current != {(sheet.id, sheet.rev) for sheet in sheets}:
            raise ValueError("图片已更新，请重新打开后再编辑。")

    def approve(self, sheets):
        accepted = [replace(s, status="known") for s in sheets if s.views]
        if not accepted:
            raise ValueError("请先标注人物。")
        self.save_many(accepted, removed=[s for s in sheets if not s.views], group=sheets)

    def return_to_pending(self, sheets):
        now = datetime.now().isoformat(timespec="microseconds")
        self.save_many([replace(s, status="pending", returned_at=now) for s in sheets], group=sheets)

    def delete_region(self, sheets, sheet, view):
        # A removed person may still be visible. Do not turn the remaining labels into detector negatives.
        if not any(s is sheet for s in sheets):
            raise ValueError("当前人物不属于这张图。")
        remaining = [v for v in sheet.views if v is not view]
        if len(remaining) == len(sheet.views):
            raise ValueError("找不到当前区域。")
        others = [replace(s, is_complete=False) for s in sheets if s is not sheet]
        if remaining or not others:
            draft = replace(sheet, status="pending", is_complete=False, views=remaining)
            if not remaining:
                draft = replace(draft, member="", outfit_id="", manual_label=True)
            self.save_many([draft, *others], group=sheets)
        else:
            self.save_many(others, removed=[sheet], group=sheets)

    def delete_image(self, sheets):
        if not sheets:
            return
        first = sheets[0]
        key = source_key(first.path)
        with self.db:
            self.db.execute("BEGIN IMMEDIATE")
            self._check_group(sheets)
            self.db.executemany("DELETE FROM sheets WHERE id=?", [(s.id,) for s in sheets])
            self.db.executemany("DELETE FROM settings WHERE key GLOB 'outfit_preview:*' AND value GLOB ?",
                                [(f"{s.id}:*",) for s in sheets])
            if not key.startswith("@frames/"):
                return
            path = self.managed_root / key.removeprefix("@frames/")
            if (path.parent != self.managed_root or path.stem != first.sha256
                    or path.suffix.lower() not in IMAGE_EXTENSIONS or path.is_symlink()
                    or self.managed_root.resolve() != self.managed_root):
                return
            if path.is_file() and digest(path) == first.sha256:
                path.unlink()
