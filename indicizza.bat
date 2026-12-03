@echo off
rem Indice offline di una cartella di dati.
rem Doppio clic: si sceglie la cartella. Oppure trascinare una cartella su questo file.
rem Il file indice va in "indici\<nome cartella>.indice.sqlite", con le istruzioni per l'agent accanto.
chcp 65001 >nul
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0scripts\indicizza.ps1" %*
