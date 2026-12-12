"""Import original images by content, regardless of aspect ratio or person count."""

from pathlib import Path
import shutil
import tempfile

from PIL import Image, ImageOps

from .dataset import IMAGE_EXTENSIONS, Sheet, Store, digest


def image_paths(paths):
    for item in paths:
        path = Path(item)
        if path.is_dir():
            yield from sorted(p for p in path.rglob("*")
                              if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS)
        else:
            yield path


def import_image(store: Store, path: Path) -> list[int]:
    source = Path(path).resolve(strict=True)
    root = store.managed_root
    if root.resolve() != root:
        raise ValueError("原图存储目录超出标注库范围。")
    root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=root, prefix=".import-") as tmp:
        stage = Path(tmp) / "source"
        shutil.copyfile(source, stage)
        sha = digest(stage)
        with Image.open(stage) as im:
            extension = {"JPEG": "jpg", "TIFF": "tif"}.get(im.format, (im.format or "").lower())
            if "." + extension not in IMAGE_EXTENSIONS:
                raise ValueError("不支持的图片格式。")
            width, height = ImageOps.exif_transpose(im).size
        base = f"@frames/{sha}.{extension}"
        target = root / f"{sha}.{extension}"
        with store.db:
            store.db.execute("BEGIN IMMEDIATE")
            existing = store.db.execute("SELECT id,path FROM sheets WHERE sha256=? ORDER BY id", (sha,)).fetchall()
            if existing and not any(row["path"].startswith(base) for row in existing):
                return [row["id"] for row in existing]
            if target.is_symlink() or (target.exists() and digest(target) != sha):
                raise ValueError(f"原图目录中存在冲突文件：{target}")
            created = not target.exists()
            if created:
                stage.replace(target)
            if existing:
                return [row["id"] for row in existing]
            try:
                stat = target.stat()
                sheet = Sheet(id=0, path=f"{base}#p1", member="", outfit_id="", status="pending",
                              width=width, height=height, notes=str(source), rev=1, views=[],
                              sha256=sha, nbytes=stat.st_size, mtime=stat.st_mtime_ns)
                return [store._insert_sheet(sheet)]
            except Exception:
                if created:
                    target.unlink(missing_ok=True)
                raise
