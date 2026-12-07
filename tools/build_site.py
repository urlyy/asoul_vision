"""Build a static entry page for each outfit in the gallery."""

import argparse
import hashlib
import json
import re
import shutil
from pathlib import Path


SITE = Path(__file__).resolve().parents[1] / "site"

def outfit_route(outfit):
    name = re.sub(r'[\s/\\:*?"<>|#%]+', "-", outfit["name"]).strip("-.")
    if not name:
        raise ValueError("Outfit name must contain a character usable in a route")
    return f'{outfit["member"]}-{name}'


def build(output: Path) -> None:
    shutil.copytree(SITE, output, dirs_exist_ok=True)
    catalog_path = output / "media/catalog.json"
    catalog = json.loads(catalog_path.read_text(encoding="utf-8"))
    template = (SITE / "index.html").read_text(encoding="utf-8")
    revision = hashlib.sha256(
        (SITE / "gallery.js").read_bytes()
        + (SITE / "style.css").read_bytes()
        + catalog_path.read_bytes()
    ).hexdigest()[:12]
    template = template.replace('src="gallery.js"', f'src="gallery.js?v={revision}"')
    template = template.replace('href="style.css"', f'href="style.css?v={revision}"')
    (output / "index.html").write_text(template, encoding="utf-8")
    routes = set()
    for outfit in catalog["outfits"]:
        route = outfit_route(outfit)
        if route.casefold() in routes:
            raise ValueError(f"Duplicate outfit route: {route}")
        routes.add(route.casefold())
        outfit["route"] = route
        page = output / route / "index.html"
        page.parent.mkdir(exist_ok=True)
        page.write_text(template.replace("<head>", '<head>\n  <base href="../">', 1), encoding="utf-8")
    catalog_path.write_text(json.dumps(catalog, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    build(parser.parse_args().output)
