@echo off
cd /d "%~dp0"
docker compose down
echo.
echo  Application arretee. Les documents importes sont supprimes avec le conteneur.
pause
