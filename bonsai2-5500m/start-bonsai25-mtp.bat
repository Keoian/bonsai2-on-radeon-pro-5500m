@echo off
rem Start Bonsai 2.5 27B with PrismML's MTP head (72k context, q4_0 K mean-centered + q4_0 V) via start-server.ps1.
rem Extra arguments are passed on, e.g.:  start-bonsai25-mtp.bat -Lan   or   start-bonsai25-mtp.bat -Accept escape
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0start-server.ps1" -Version 2.5 -Mtp %*
rem keep the window open if the script failed (e.g. a missing file), so the error can be read
if errorlevel 1 pause
