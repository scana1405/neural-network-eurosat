#!/bin/sh
cd "$(dirname "$0")/.." || exit 1
if [ -x .venv/bin/python ]; then
    exec .venv/bin/python sunum/sunucu.py --tarayici
fi
exec python3 sunum/sunucu.py --tarayici
