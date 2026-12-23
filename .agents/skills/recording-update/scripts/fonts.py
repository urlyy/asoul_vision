# /// script
# requires-python = ">=3.10"
# dependencies = ["fonttools[woff]==4.60.1"]
# ///
"""Build the site's existing font subsets from checksum-verified cached sources."""

import hashlib
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / "tools"))
import site_fonts  # noqa: E402


def cached(name):
    digest = site_fonts.CHECKSUMS[name]
    path = ROOT / ".private" / "recording-fonts" / digest
    if path.exists():
        data = path.read_bytes()
        if hashlib.sha256(data).hexdigest() == digest:
            return data
    for base in [
        site_fonts.SOURCE,
        "https://cdn.jsdelivr.net/gh/lxgw/LxgwWenKai@v1.250/",
    ]:
        attempt = subprocess.run(
            [
                "curl",
                "--fail",
                "--silent",
                "--show-error",
                "--location",
                "--max-time",
                "90",
                "--retry",
                "2",
                base + name,
            ],
            stdout=subprocess.PIPE,
        )
        if (
            not attempt.returncode
            and hashlib.sha256(attempt.stdout).hexdigest() == digest
        ):
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(attempt.stdout)
            return attempt.stdout
    raise RuntimeError("字体源下载或校验失败 " + name)


if __name__ == "__main__":
    if shutil.which("curl"):
        site_fonts.source_file = cached
    site_fonts.SITE = Path(sys.argv[1])
    site_fonts.build()
