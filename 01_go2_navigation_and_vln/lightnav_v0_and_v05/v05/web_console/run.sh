#!/bin/bash
set -eu
cd "$(dirname "$0")"
exec ../".venv/bin/python3" -Bu demo.py
