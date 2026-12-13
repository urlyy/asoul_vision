"""Assemble the desktop app's first-run bootstrap and pinned requirements."""
import argparse
import os
import shutil
import subprocess
import sys
import sysconfig
from pathlib import Path

root = Path(__file__).resolve().parents[1]
bundle = root / "desktop" / "bundle"
base = Path(sys.base_prefix)
if sysconfig.get_platform() != "win-amd64":
    raise SystemExit("This bundle recipe targets Windows x64.")
models = root / "models"
sys.path.insert(0, str(root / "src"))
sys.path.insert(0, str(root / "tools"))
from release_inputs import MODEL_REPO, check_size, edition_info  # noqa: E402
from asoul_vision.assets import RESOURCES, read_manifest, verify_models, write_json  # noqa: E402
from asoul_vision.catalog import load_outfits  # noqa: E402

cli = argparse.ArgumentParser(description=__doc__)
cli.add_argument("--edition", choices=("full", "lite"), default="full")
cli.add_argument("--repo", default=MODEL_REPO, help="Public ModelScope owner/name for Lite")
args = cli.parse_args()
edition = edition_info(args.edition, args.repo)
if args.edition == "full":
    verify_models(models)
else:
    read_manifest(models)
load_outfits(root / "catalog/outfits.json")
vswhere = Path(os.environ["ProgramFiles(x86)"]) / "Microsoft Visual Studio/Installer/vswhere.exe"
installation = subprocess.check_output(
    [vswhere, "-latest", "-products", "*", "-requires",
     "Microsoft.VisualStudio.Component.VC.Tools.x86.x64", "-property", "installationPath",
     "-utf8"],
    encoding="utf-8",
).strip()
redist = Path(installation) / "VC/Redist/MSVC"
crt_dirs = sorted(
    redist.glob("*/x64/Microsoft.VC*.CRT") if installation else (),
    key=lambda path: tuple(map(int, path.parents[1].name.split("."))),
)
if not crt_dirs or not (crt_dirs[-1] / "msvcp140.dll").is_file():
    raise SystemExit("Install the Visual Studio C++ x64 build tools with the MSVC redistributable files.")
if bundle.exists():
    if bundle.resolve() != bundle:
        raise RuntimeError(f"Refusing to replace a redirected directory: {bundle}")
    shutil.rmtree(bundle)
bundle.mkdir()
shutil.copy2(root / "LICENSE", bundle / "LICENSE")
for name in ("python.exe", "python312.dll", "python3.dll"):
    shutil.copy2(base / name, bundle / name)
for dll in crt_dirs[-1].glob("*.dll"):
    shutil.copy2(dll, bundle / dll.name)
for name in ("Lib", "DLLs"):
    shutil.copytree(base / name, bundle / name, ignore=shutil.ignore_patterns("__pycache__", "site-packages"))
for name in ("LICENSE.txt",):
    if (base / name).is_file():
        shutil.copy2(base / name, bundle / f"Python-{name}")
shutil.copy2(shutil.which("uv"), bundle / "uv.exe")
shutil.copy2(root / "tools/desktop_bootstrap.py", bundle / "desktop_bootstrap.py")
# Keep the worker independent of the developer checkout and the review library.
runtime = bundle / "asoul_vision"
source = root / "src/asoul_vision"
(runtime / "cli").mkdir(parents=True)
for module in ("__init__", "__main__", "cli/__init__", "assets", "adaptive", "catalog", "data", "cascade",
               "detector", "live", "pair_rescue", "pipeline", "screen_capture", "temporal", "tracking", "video"):
    shutil.copy2(source / f"{module}.py", runtime / f"{module}.py")
(bundle / "models").mkdir()
write_json(bundle / "edition.json", edition)
resources = RESOURCES if args.edition == "full" else ()
for name in (*resources, "manifest.json"):
    shutil.copy2(models / name, bundle / "models" / name)
shutil.copy2(root / "desktop/probe.webp", bundle / "probe.webp")
(bundle / "catalog").mkdir()
shutil.copy2(root / "catalog/outfits.json", bundle / "catalog/outfits.json")
for mode in ("gpu", "cpu"):
    with (bundle / f"requirements-{mode}.txt").open("wb") as out:
        subprocess.run(["uv", "export", "--locked", "--no-default-groups", "--group", mode,
                        "--no-emit-project", "--format", "requirements-txt"], cwd=root, stdout=out, check=True)

check_size(bundle, root / "desktop/target/release/asoul_vision.exe")
