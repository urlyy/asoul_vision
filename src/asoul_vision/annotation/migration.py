"""One-way conversion of an SQLite backup, never of the original data directory."""

from contextlib import closing
from pathlib import Path
import sqlite3

from ..catalog import load_outfits
from .dataset import create_schema, source_key


def migrate_legacy(db_path: Path, *, dataset: Path | None = None, gallery: Path | None = None,
                   catalog_path: Path | None = None) -> dict:
    """Convert a copy under the dataset's review directory without touching any source image."""
    db_path = Path(db_path).resolve(strict=True)
    dataset = Path(dataset).resolve() if dataset is not None else db_path.parent.parent
    if db_path.parent != dataset / "review" or db_path.stat().st_nlink != 1:
        raise ValueError("仅允许迁移 dataset/review 中的独立标注库副本。")
    catalog = load_outfits(path=catalog_path)
    lookup = {(x["member"], x["name"]): ident for ident, x in catalog.items()}
    with closing(sqlite3.connect(db_path, timeout=30)) as db, db:
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA foreign_keys=ON")
        db.execute("BEGIN IMMEDIATE")
        columns = {row[1] for row in db.execute("PRAGMA table_info(sheets)")}
        if "outfit_id" in columns:
            return _counts(db, migrated=False, skipped=0)
        if "outfit" not in columns:
            raise ValueError("未识别的旧版标注库。")
        settings = dict(db.execute("SELECT key,value FROM settings"))
        if gallery is None:
            gallery = Path(settings.get("gallery", "gallery"))
        tables = {row[0] for row in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        preview_ids = {}
        if "member_outfits" in tables:
            for ident, member, name in db.execute("SELECT id,member,name FROM member_outfits"):
                preview_ids[str(ident)] = lookup.get((member, name.strip()))
        old = list(db.execute("SELECT * FROM sheets ORDER BY id"))
        partial = {source_key(row["path"]) for row in old if row["status"] == "skip"}
        highest = max((row["id"] for row in old), default=0)
        if "sqlite_sequence" in tables:
            saved = db.execute("SELECT seq FROM sqlite_sequence WHERE name='sheets'").fetchone()
            highest = max(highest, saved[0] if saved else 0)
        db.execute("ALTER TABLE sheets RENAME TO legacy_sheets")
        db.execute("ALTER TABLE views RENAME TO legacy_views")
        db.execute("DROP TABLE settings")
        create_schema(db, gallery)
        skipped = 0
        for row in old:
            if row["status"] == "skip":
                skipped += 1
                continue
            status = "known" if row["status"] == "known" else "pending"
            name = row["outfit"].strip()
            ident = lookup.get((row["member"], name), "") if row["status"] != "unknown" else ""
            if not ident and (status == "known" or (name and row["status"] == "pending")):
                raise ValueError(f"标注 {row['id']} 的成员与衣款在统一目录中不存在，请先核对目录。")
            key = source_key(row["path"])
            complete = key.startswith("@frames/") and key not in partial
            db.execute("""INSERT INTO sheets(id,path,member,outfit_id,status,width,height,notes,rev,
                        sha256,nbytes,mtime,returned_at,is_complete,manual_label) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                       (row["id"], row["path"], row["member"], ident, status, row["width"],
                        row["height"], row["notes"], row["rev"], row["sha256"], row["nbytes"], row["mtime"],
                        row["returned_at"] if "returned_at" in columns else "", complete, bool(ident)))
        db.execute("""INSERT INTO views(sheet,seq,box,roi,mask,cloth,method)
                   SELECT sheet,seq,box,roi,mask,cloth,method FROM legacy_views JOIN sheets ON sheets.id=sheet""")
        # Preserve even high IDs occupied only by discarded rows.
        db.execute("DELETE FROM sqlite_sequence WHERE name='sheets'")
        db.execute("INSERT INTO sqlite_sequence(name,seq) VALUES('sheets',?)", (highest,))
        db.execute("DROP TABLE legacy_views")
        db.execute("DROP TABLE legacy_sheets")
        db.execute("DROP TABLE IF EXISTS member_outfits")
        _previews(db, settings, preview_ids)
        if db.execute("PRAGMA foreign_key_check").fetchone():
            raise ValueError("旧标注库中的人物引用不完整。")
        if db.execute("""SELECT 1 FROM sheets WHERE status='known'
                         AND NOT EXISTS (SELECT 1 FROM views WHERE sheet=sheets.id)""").fetchone():
            raise ValueError("旧库存在没有区域的已通过标注。")
        return _counts(db, migrated=True, skipped=skipped)


def _previews(db, settings, preview_ids):
    for key, value in settings.items():
        if not key.startswith("outfit_preview:"):
            continue
        ident = preview_ids.get(key.split(":", 1)[1])
        parts = value.split(":", 2)
        if not ident or not parts[0].isdecimal():
            continue
        rows = db.execute("""SELECT v.seq,v.box FROM sheets s JOIN views v ON s.id=v.sheet
                          WHERE s.id=? AND s.outfit_id=?""", (parts[0], ident)).fetchall()
        if len(parts) == 3:
            rows = [row for row in rows if row["box"] == parts[2]]
        matching = [row for row in rows if str(row["seq"]) == (parts[1] if len(parts) > 1 else "0")]
        if len(matching) == 1 or len(rows) == 1:
            seq = (matching or rows)[0]["seq"]
            db.execute("INSERT INTO settings VALUES(?,?)", (f"outfit_preview:{ident}", f"{parts[0]}:{seq}"))


def _counts(db, **result):
    for table in ("sheets", "views"):
        result[table] = db.execute(f"SELECT count(*) FROM {table}").fetchone()[0]
    for status in ("known", "pending"):
        result[status] = db.execute("SELECT count(*) FROM sheets WHERE status=?", (status,)).fetchone()[0]
    return result
