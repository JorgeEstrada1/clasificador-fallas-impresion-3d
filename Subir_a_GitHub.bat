@echo off
chcp 65001 >nul
title Subir el proyecto a GitHub con tu autoria
cd /d "%~dp0"
set "REPO=https://github.com/JorgeEstrada1/clasificador-fallas-impresion-3d.git"

if not exist "service\app\main.py" (
  echo Pon este archivo DENTRO de la carpeta trabajo_final y vuelve a ejecutarlo.
  goto fin
)
where git >nul 2>nul
if errorlevel 1 (
  echo No se encontro Git. Instalalo desde https://git-scm.com/download/win y vuelve a ejecutar este archivo.
  goto fin
)

echo Esto reemplaza el contenido del repositorio por un commit hecho solo a tu nombre.
pause

if exist ".git" rmdir /s /q ".git"
git init -b main
git config user.name "Jorge Luis Estrada Guerra"
git config user.email "jorgestrada1@users.noreply.github.com"
git add .
git commit -m "Trabajo final: clasificador de fallas en impresion 3D FDM con MobileNetV3, servicio web y dashboard"
git remote add origin %REPO%
git push -u --force origin main
if errorlevel 1 (
  echo.
  echo No se pudo subir. Revisa tu conexion y que hayas iniciado sesion en GitHub cuando lo pida.
) else (
  echo.
  echo Listo. Revisa https://github.com/JorgeEstrada1/clasificador-fallas-impresion-3d
)
:fin
pause
