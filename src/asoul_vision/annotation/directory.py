"""Catalog access for the annotation UI. Only usage and preview references live in SQLite."""

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
import sqlite3

from ..catalog import load_outfits, register_outfit, rename_outfit


@lru_cache(maxsize=1024)
def _sort_key(name):
    try:
        from pypinyin import lazy_pinyin
    except ImportError:
        return name.casefold()
    return tuple(part.casefold() for part in lazy_pinyin(name)), name.casefold()


@dataclass(frozen=True)
class Outfit:
    id: str
    member: str
    name: str
    uses: int


class OutfitCatalog:
    def __init__(self, db: sqlite3.Connection, path: Path | None = None):
        self.db = db
        self.path = path
        self.refresh()

    def refresh(self):
        self.entries = load_outfits(path=self.path)

    def name(self, ident):
        return self.entries.get(ident, {}).get("name", ident)

    def contains(self, member, ident):
        return ident in self.entries and self.entries[ident]["member"] == member

    def list(self, member=None):
        uses = dict(self.db.execute(
            "SELECT outfit_id, count(*) FROM sheets JOIN views ON id=sheet GROUP BY outfit_id"))
        rows = [Outfit(ident, item["member"], item["name"], uses.get(ident, 0))
                for ident, item in self.entries.items() if member is None or item["member"] == member]
        return sorted(rows, key=lambda row: (_sort_key(row.name), row.member))

    def for_member(self, member):
        rows = [(ident, item["name"]) for ident, item in self.entries.items() if item["member"] == member]
        return sorted(rows, key=lambda row: _sort_key(row[1]))

    def register(self, member, name):
        ident = register_outfit(member, name, path=self.path)
        self.refresh()
        return ident

    def edit(self, entry, name):
        self.refresh()
        if not self.contains(entry.member, entry.id) or self.name(entry.id) != entry.name:
            raise ValueError("这个衣款已在另一窗口修改，请重新选择。")
        if name != entry.name:
            rename_outfit(entry.id, name, path=self.path)
            self.refresh()

    def samples(self, ident):
        return self.db.execute("""SELECT s.id,s.rev,s.path,s.notes,s.status,v.seq,v.box
            FROM sheets s JOIN views v ON v.sheet=s.id
            WHERE s.outfit_id=? ORDER BY s.id,v.seq""", (ident,)).fetchall()

    def preview_sample(self, ident):
        rows = self.samples(ident)
        saved = self.db.execute("SELECT value FROM settings WHERE key=?", (f"outfit_preview:{ident}",)).fetchone()
        if saved:
            for row in rows:
                if saved[0] == f"{row[0]}:{row[5]}" or (row[5] == 0 and saved[0] == str(row[0])):
                    return row
        return next((row for row in rows if row[4] == "known"), None)

    def set_preview(self, entry, sheet_id, region):
        with self.db:
            self.db.execute("BEGIN IMMEDIATE")
            if not any(row[0] == sheet_id and row[5] == region for row in self.samples(entry.id)):
                raise ValueError("这个区域已不属于当前衣款，请重新选择。")
            self.db.execute("INSERT OR REPLACE INTO settings(key,value) VALUES(?,?)",
                            (f"outfit_preview:{entry.id}", f"{sheet_id}:{region}"))
