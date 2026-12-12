import os
from contextlib import nullcontext

from .assets import ROOT
from .cli import main


if __name__ == "__main__":
    dlls = os.name == "nt" and (ROOT / "msvcp140.dll").is_file()
    with os.add_dll_directory(str(ROOT)) if dlls else nullcontext():
        raise SystemExit(main())
