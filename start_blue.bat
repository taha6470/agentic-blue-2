@echo off
title Blue v2 Tray
cd /d "%~dp0"
python tray_app.py
if errorlevel 1 (
  echo tray_app exited with code %errorlevel%.
  pause
)
