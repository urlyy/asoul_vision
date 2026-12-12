"""A stable class ID survives display name changes and model updates."""
import json
from pathlib import Path
import re

from .assets import PROJECT, ROOT, write_json

MEMBERS = {"bella": "贝拉", "diana": "嘉然", "eileen": "乃琳", "fiona": "心宜", "gladys": "思诺"}
CATALOG = ROOT / "catalog/outfits.json"
if not CATALOG.exists():
    CATALOG = PROJECT / "catalog/outfits.json"


def _unique(pairs):
    data = {}
    for key, value in pairs:
        if key in data:
            raise ValueError(f"重复的键 {key}")
        data[key] = value
    return data


def _check(rows):
    seen = set()
    for key, row in rows.items():
        if not re.fullmatch(r"zv-\d{4,}", key) or set(row) != {"id", "member", "name"}:
            raise ValueError(f"衣款记录无效 {key}")
        member, name = row["member"], row["name"]
        if member not in MEMBERS or not isinstance(name, str) or not name or name.strip() != name:
            raise ValueError(f"成员或衣款名无效 {key}")
        if not name.isprintable() or (member, name) in seen:
            raise ValueError(f"同一成员下衣款名重复或包含控制字符 {member} {name!r}")
        seen.add((member, name))


def load_outfits(path: Path | None = None) -> dict[str, dict]:
    data = json.loads(Path(path or CATALOG).read_text("utf-8-sig"), object_pairs_hook=_unique)
    rows = {key: dict(row, id=key) for key, row in data.items()}
    _check(rows)
    return rows


def _save(rows, path):
    _check(rows)
    write_json(Path(path or CATALOG), {k: {"member": v["member"], "name": v["name"]} for k, v in rows.items()})


def register_outfit(member: str, name: str, *, path: Path | None = None) -> str:
    rows = load_outfits(path)
    name = name.strip()
    for key, row in rows.items():
        if (row["member"], row["name"]) == (member, name):
            return key
    number = max((int(k[3:]) for k in rows), default=0) + 1
    key = f"zv-{number:04d}"
    rows[key] = {"id": key, "member": member, "name": name}
    _save(rows, path)
    return key


def rename_outfit(outfit_id: str, name: str, *, path: Path | None = None) -> None:
    rows = load_outfits(path)
    rows[outfit_id]["name"] = name.strip()
    _save(rows, path)
