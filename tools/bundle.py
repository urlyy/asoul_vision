"""Assemble the Windows bootstrap or a self-contained macOS recognition runtime."""
import argparse
import os
import platform
import shutil
import subprocess
import sys
import sysconfig
from pathlib import Path

root = Path(__file__).resolve().parents[1]
bundle = root / "desktop" / "bundle"
base = Path(sys.base_prefix)
macos = sys.platform == "darwin" and platform.machine() == "arm64"
if not macos and sysconfig.get_platform() != "win-amd64":
    raise SystemExit("Desktop builds require Windows x64 or Apple Silicon macOS.")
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
if macos and args.edition != "full":
    cli.error("Only the Full edition is available on macOS.")
edition = edition_info(args.edition, args.repo)
if args.edition == "full":
    verify_models(models)
else:
    read_manifest(models)
load_outfits(root / "catalog/outfits.json")


def prepare_macos():
    # Use a relocatable interpreter. Finder launches the app without the developer's PATH.
    cache = root / "desktop/target/python"
    subprocess.run(["uv", "python", "install", "--no-bin", "--install-dir", cache, "3.12"], check=True)
    python = Path(subprocess.check_output(
        ["uv", "python", "find", "--managed-python", "--system", "--no-project", "3.12"],
        env={**os.environ, "UV_PYTHON_INSTALL_DIR": str(cache)}, text=True,
    ).strip()).resolve()
    (bundle / "bin").mkdir()
    shutil.copy2(python, bundle / "bin/python3.12")
    shutil.copytree(python.parents[1] / "lib", bundle / "lib",
                    ignore=shutil.ignore_patterns("__pycache__", "site-packages"))
    packages = bundle / "lib/python3.12/site-packages"
    requirements = cache / "requirements-cpu.txt"
    export_requirements("cpu", requirements)
    subprocess.run([
        "uv", "pip", "install", "--python", python, "--target", packages, "--require-hashes",
        "--only-binary", ":all:", "--link-mode", "copy", "-r", requirements,
    ], check=True)
    return packages


def export_requirements(mode, path):
    with path.open("wb") as out:
        subprocess.run(["uv", "export", "--locked", "--no-default-groups", "--group", mode,
                        "--no-emit-project", "--format", "requirements-txt"], cwd=root, stdout=out, check=True)


def prepare_windows():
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
    for mode in ("gpu", "cpu"):
        export_requirements(mode, bundle / f"requirements-{mode}.txt")
    return bundle


if bundle.exists():
    if bundle.resolve() != bundle:
        raise RuntimeError(f"Refusing to replace a redirected directory: {bundle}")
    shutil.rmtree(bundle)
bundle.mkdir()
shutil.copy2(root / "LICENSE", bundle / "LICENSE")
shutil.copy2(root / "docs/DINOv3-LICENSE.md", bundle / "DINOv3-LICENSE.md")
# Keep the worker independent of the developer checkout and the review library.
runtime = (prepare_macos() if macos else prepare_windows()) / "asoul_vision"
source = root / "src/asoul_vision"
(runtime / "cli").mkdir(parents=True)
for module in ("__init__", "__main__", "cli/__init__", "assets", "adaptive", "catalog", "data", "cascade",
               "coreml", "detector", "live", "open_set", "pair_rescue", "pipeline", "screen_capture", "temporal", "tracking", "video"):
    shutil.copy2(source / f"{module}.py", runtime / f"{module}.py")
(bundle / "models").mkdir()
write_json(bundle / "edition.json", edition)
resources = RESOURCES if args.edition == "full" else ()
for name in (*resources, "manifest.json"):
    shutil.copy2(models / name, bundle / "models" / name)
shutil.copy2(root / "desktop/probe.webp", bundle / "probe.webp")
(bundle / "catalog").mkdir()
shutil.copy2(root / "catalog/outfits.json", bundle / "catalog/outfits.json")
if macos:
    subprocess.run([bundle / "bin/python3.12", "-I", "-B", "-m", "asoul_vision", "doctor"],
                   cwd=bundle, env={**os.environ, "ZV_HOME": str(bundle)}, check=True)
else:
    check_size(bundle, root / "desktop/target/release/asoul_vision.exe")
