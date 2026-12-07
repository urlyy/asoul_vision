@echo off
cd /d "%~dp0"
uv run --locked --no-sync python tools/edit_outfit_names.py
if errorlevel 1 pause
