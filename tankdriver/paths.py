"""Locations shared by the package: the repository root and its generated folders."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MODELS = ROOT / "models"
GODOT = ROOT / "godot"
