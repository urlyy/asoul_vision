"""Assemble the desktop app's first-run bootstrap and pinned requirements."""
import json
import shutil
import subprocess
import sys
from pathlib import Path

root = Path(__file__).resolve().parents[1]
bundle = root / "desktop" / "bundle"
base = Path(sys.base_prefix)
if bundle.exists():
    if bundle.resolve() != bundle:
        raise RuntimeError(f"Refusing to replace a redirected directory: {bundle}")
    shutil.rmtree(bundle)
bundle.mkdir()
for name in ("python.exe", "python312.dll", "python3.dll", "vcruntime140.dll", "vcruntime140_1.dll"):
    shutil.copy2(base / name, bundle / name)
for name in ("Lib", "DLLs"):
    shutil.copytree(base / name, bundle / name, ignore=shutil.ignore_patterns("__pycache__", "site-packages"))
for name in ("LICENSE.txt",):
    if (base / name).is_file():
        shutil.copy2(base / name, bundle / f"Python-{name}")
shutil.copy2(shutil.which("uv"), bundle / "uv.exe")
shutil.copy2(root / "tools/desktop_bootstrap.py", bundle / "desktop_bootstrap.py")
shutil.copytree(root / "src", bundle / "src", ignore=shutil.ignore_patterns("__pycache__"))
shutil.copytree(root / "models", bundle / "models")
shutil.copy2(root / "site/media/scene-1.webp", bundle / "probe.webp")
(bundle / "dataset").mkdir()
outfits = json.loads((root / "dataset/outfits.json").read_text("utf8"))
gallery = json.loads((root / "site/media/catalog.json").read_text("utf8"))
names = {item["id"]: item["name"] for item in gallery["outfits"]}
for item in outfits:
    item["name"] = names.get(item["id"], item["name"])
(bundle / "dataset/outfits.json").write_text(json.dumps(outfits,ensure_ascii=False,indent=2)+"\n",encoding="utf8")
for mode in ("gpu", "cpu"):
    with (bundle / f"requirements-{mode}.txt").open("wb") as out:
        subprocess.run(["uv", "export", "--locked", "--no-default-groups", "--group", mode,
                        "--no-emit-project", "--format", "requirements-txt"], cwd=root, stdout=out, check=True)
