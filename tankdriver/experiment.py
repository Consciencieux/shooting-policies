"""Shared training budgets and records for model provenance."""
from collections.abc import Iterable
from dataclasses import asdict, dataclass
from hashlib import file_digest
from importlib.metadata import version
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory

from tankdriver.paths import ROOT
from tankdriver.policy import CONTRACT


@dataclass(frozen=True)
class Budget:
    rounds: int
    matches: int


PRESETS = {
    "quick": Budget(6, 32),
    "standard": Budget(12, 48),
    "scratch": Budget(16, 64),
}

TEST_SEED = 97_000_000
TEST_PAIRS = 32
TEST_SECONDS = 90
TEST_GOAL = 5
TEST_MAX_ROUNDS = 40

DIFFICULTY_NAMES = {0: "简单人机", 1: "中等人机", 2: "困难人机"}


def condition_name(scenario):
    return "历史模型" if scenario.opponent else DIFFICULTY_NAMES[scenario.difficulty]


def default_workers():
    return min(8, max(2, (os.cpu_count() or 4) // 2))


@dataclass(frozen=True)
class PPOSettings:
    batch_size: int = 256
    epochs: int = 3
    discount: float = 0.995
    gae_lambda: float = 0.95
    clip: float = 0.2
    value_weight: float = 0.5
    entropy_start: float = 0.01
    entropy_end: float = 0.002
    max_gradient: float = 0.5


PPO = PPOSettings()


def add_budget(parser, presets=tuple(PRESETS), *, default=None):
    parser.add_argument("--preset", choices=presets, default=default, help="训练预算档位")
    parser.add_argument("--matches", type=int, help="覆盖每轮采样对局数（必须为偶数）")


def set_budget(args, *round_fields):
    budget = PRESETS[args.preset]
    if args.matches is None:
        args.matches = budget.matches
    per_stage = budget.rounds // len(round_fields)
    for field in round_fields:
        if getattr(args, field) is None:
            setattr(args, field, per_stage)


def file_reference(path):
    path = Path(path).resolve()
    with path.open("rb") as stream:
        digest = file_digest(stream, "sha256").hexdigest()
    return {"path": str(path), "sha256": digest}


def command_output(command, cwd):
    try:
        return subprocess.check_output(
            command, cwd=cwd, text=True, stderr=subprocess.STDOUT, timeout=15,
        ).strip()
    except (OSError, subprocess.SubprocessError):
        return None


def git_source(root):
    commit = command_output(["git", "rev-parse", "HEAD"], root)
    status = command_output(["git", "status", "--porcelain"], root) if commit else None
    return {"commit": commit, "dirty": bool(status) if status is not None else None}


def sources(game):
    return {"training": git_source(ROOT), "game": git_source(game)}


def environment(args):
    return {
        "python": sys.version.split()[0],
        "packages": {name: version(name) for name in ("torch", "numpy", "onnx", "onnxruntime")},
        "godot": command_output([args.godot, "--version"], args.game),
        "dotnet_sdk": command_output(["dotnet", "--version"], args.game),
    }


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, default=str) + "\n", encoding="utf-8")


def record_run(args, entrypoint, *, inputs=None, settings=None):
    args.run.mkdir(parents=True, exist_ok=True)
    path = args.run / "metadata.json"
    config = {
        "entrypoint": entrypoint,
        "sources": sources(args.game),
        "environment": environment(args),
        "contract": CONTRACT,
        "arguments": {key: value for key, value in vars(args).items() if key not in {"board", "staged", "quiet"}},
        "inputs": inputs or {},
        "ppo": asdict(PPO),
        "settings": settings or {},
    }
    if getattr(args, "resume", None) and path.is_file():
        previous = json.loads(path.read_text(encoding="utf-8"))
        config["initial_run"] = previous.get("initial_run", previous)
        old_args = previous["arguments"]
        old_archive = previous.get("inputs", {}).get("archive", {})
        new_archive = config["inputs"].get("archive", {})
        config["resumed_with_changes"] = (
            previous.get("resumed_with_changes", False)
            or any(previous.get(key) != config[key] for key in ("sources", "environment", "ppo", "settings"))
            or (old_args["seed"], old_args["matches"]) != (args.seed, args.matches)
            or old_archive.get("sha256") != new_archive.get("sha256")
        )
    write_json(path, config)


def record_ppo(folder, metrics, matches):
    write_json(folder / "ppo.json", {**metrics, "matches": matches})


def release_budget_met(metadata):
    arguments = metadata.get("arguments", {})
    preset = arguments.get("preset")
    if preset not in ("standard", "scratch"):
        return False
    budget = PRESETS[preset]
    progress = metadata.get("progress", {})
    return (
        arguments.get("matches") == budget.matches
        and progress.get("ppo_rounds") == budget.rounds
        and progress.get("matches_per_round") == [budget.matches]
        and progress.get("sampled_decisions", 0) > 0
        and progress.get("optimizer_updates", 0) > 0
        and (not arguments.get("resume") or "initial_run" in metadata)
        and not metadata.get("resumed_with_changes", False)
    )


def save_selected(run, model, weights, architecture, ppo_folders: Iterable[Path]):
    folder = run / "candidate"
    metadata = json.loads((run / "metadata.json").read_text(encoding="utf-8"))
    logs = [item / "ppo.json" for item in ppo_folders]
    rounds = [json.loads(path.read_text(encoding="utf-8")) for path in logs if path.is_file()]
    metadata["progress"] = {
        "ppo_rounds": len(rounds),
        "matches_per_round": sorted({row.get("matches", 0) for row in rounds}),
        "sampled_decisions": sum(row["sampled_decisions"] for row in rounds),
        "optimizer_updates": sum(row["optimizer_updates"] for row in rounds),
    }
    with TemporaryDirectory(prefix=".candidate-", dir=run) as temporary:
        staged = Path(temporary)
        artifacts = {}
        for source, name in ((model, "driver.onnx"), (weights, "driver.pt")):
            target = staged / name
            shutil.copyfile(source, target)
            artifacts[name] = file_reference(target)["sha256"]
        metadata.update({
            "architecture": architecture,
            "selected": str(model.relative_to(run)),
            "artifacts": artifacts,
        })
        write_json(staged / "metadata.json", metadata)
        folder.mkdir(exist_ok=True)
        for name in (*artifacts, "metadata.json"):
            (staged / name).replace(folder / name)
    print(f"选中的车手  {folder / 'driver.onnx'}", flush=True)
