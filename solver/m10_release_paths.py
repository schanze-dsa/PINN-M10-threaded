"""Locations of local M10 numerical artifacts."""
import os
from pathlib import Path

DATA_ROOT = Path(os.environ.get("M10_DATA_ROOT", Path(__file__).resolve().parent / "artifacts")).expanduser().resolve()
