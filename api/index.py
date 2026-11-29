"""Entrada da Vercel: reaproveita o Handler do app.py (a Vercel procura a classe `handler`)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app import Handler as handler  # noqa: E402,F401
