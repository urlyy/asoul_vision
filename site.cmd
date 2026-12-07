@echo off
cd /d "%~dp0"
uv run --locked --no-sync python tools/build_site.py dist/site || exit /b 1
uv run --locked --no-sync python -m http.server 4173 --bind 127.0.0.1 --directory dist/site
