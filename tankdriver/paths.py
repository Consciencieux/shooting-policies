"""Locations shared by the package: source, runs, models, and Godot helpers."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RUNS = ROOT / "runs"
MODELS = ROOT / "models"
GODOT = ROOT / "godot"
