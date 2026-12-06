#!/bin/zsh
cd "$(dirname "$0")/.."
(sleep 1.2 && open "http://localhost:8088") &
exec .venv/bin/python sunum/sunucu.py
