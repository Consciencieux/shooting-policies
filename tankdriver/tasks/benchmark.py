"""Evaluate a Driver ONNX on real-match release benchmarks (Hard Bot + optional Champion)."""
from datetime import datetime
import json
from pathlib import Path
import shutil
import tempfile

from tankdriver.arena import Scenario, evaluate, prepare_game
from tankdriver.experiment import (
    TEST_GOAL, TEST_MAX_ROUNDS, TEST_PAIRS, TEST_SECONDS, TEST_SEED,
    environment, file_reference, release_budget_met, sources, write_json,
)
from tankdriver.paths import MODELS


MODES = (("classic", False), ("items", True))


def hard_scenarios():
    return tuple(
        Scenario(f"hard-{name}", items=items, difficulty=2, seconds=TEST_SECONDS)
        for name, items in MODES
    )


def champion_scenarios(opponent):
    return tuple(
        Scenario(f"champion-{name}", items=items, difficulty=2, seconds=TEST_SECONDS, opponent=opponent)
        for name, items in MODES
    )


def committed(source):
    return bool(source) and all(entry["commit"] and entry["dirty"] is False for entry in source.values())


def benchmark_conditions():
    return {
        "seeds": list(range(TEST_SEED, TEST_SEED + TEST_PAIRS)),
        "swapped_seats": True,
        "round_seconds": TEST_SECONDS,
        "goal": TEST_GOAL,
        "max_rounds": TEST_MAX_ROUNDS,
        "difficulty": 2,
    }


def qualify(candidate, has_baseline):
    hard_classic, hard_items = (candidate[f"hard-{mode}"] for mode, _ in MODES)
    hard_wins = hard_classic["wins"] + hard_items["wins"]
    hard_matches = hard_classic["matches"] + hard_items["matches"]
    checks = {
        "hard": {
            "overall": hard_wins * 2 > hard_matches,
            "classic": hard_classic["wins"] * 2 >= hard_classic["matches"],
            "items": hard_items["wins"] * 2 >= hard_items["matches"],
        },
        "champion": None,
    }
    if has_baseline:
        champ_classic, champ_items = (candidate[f"champion-{mode}"] for mode, _ in MODES)
        champ_wins = champ_classic["wins"] + champ_items["wins"]
        champ_matches = champ_classic["matches"] + champ_items["matches"]
        checks["champion"] = {
            "overall": champ_wins * 100 >= champ_matches * 53,
            "classic": champ_classic["wins"] * 2 >= champ_classic["matches"],
        }
    return checks


def run_benchmark(args, model, baseline=None):
    out = args.run / "heldout"
    out.mkdir(parents=True, exist_ok=True)
    model = model.resolve()
    baseline = baseline.resolve() if baseline else None

    with tempfile.TemporaryDirectory(prefix="tank-benchmark-") as temporary:
        folder = Path(temporary)
        candidate_copy = folder / "candidate.onnx"
        shutil.copyfile(model, candidate_copy)
        reference = {
            "candidate": {**file_reference(candidate_copy), "path": str(model)},
            "baseline": None,
            "sources": sources(args.game),
            "environment": environment(args),
        }
        metadata = model.with_name("metadata.json")
        preset = None
        training_committed = False
        budget_met = False
        provenance = None
        if metadata.is_file():
            reference["training_metadata"] = file_reference(metadata)
            provenance = json.loads(metadata.read_text(encoding="utf-8"))
            if provenance.get("artifacts", {}).get(model.name) == reference["candidate"]["sha256"]:
                preset = provenance.get("arguments", {}).get("preset")
                budget_met = release_budget_met(provenance)
                initial = provenance.get("initial_run", provenance)
                training_committed = committed(provenance.get("sources")) and committed(initial.get("sources"))

        conditions = hard_scenarios()
        if baseline is not None:
            baseline_copy = folder / "baseline.onnx"
            shutil.copyfile(baseline, baseline_copy)
            reference["baseline"] = {**file_reference(baseline_copy), "path": str(baseline)}
            conditions += champion_scenarios(baseline_copy)

        args.staged = folder / "game"
        prepare_game(args.godot, args.game, args.staged, args.run)
        candidate_results = evaluate(
            args, out / "candidate", candidate_copy, conditions, TEST_PAIRS, TEST_SEED,
            goal=TEST_GOAL, title="正式复测",
        )

    checks = qualify(candidate_results, baseline is not None)
    passed = all(all(group.values()) for group in checks.values() if group is not None)
    report = {
        **reference,
        "conditions": benchmark_conditions(),
        "candidate_results": candidate_results,
        "checks": checks,
        "pass": passed,
        "training_preset": preset,
        "training_budget_met": budget_met,
        "release_eligible": bool(
            passed and budget_met and training_committed and committed(reference["sources"])
        ),
    }
    summary_path = out / "summary.json"
    write_json(summary_path, report)
    promoted = None
    if passed and (budget_met or report["release_eligible"]):
        promoted = promote_model(model, args, provenance, summary_path)
    if promoted:
        report["promoted"] = str(promoted)
        write_json(summary_path, report)
        shutil.copyfile(summary_path, promoted / "summary.json")
    print(f"正式复测{'通过' if passed else '未通过'}  {summary_path}", flush=True)
    if promoted:
        print(f"模型晋升  {promoted}", flush=True)
    return passed


def promote_model(model, args, provenance, summary_path):
    if not provenance or not release_budget_met(provenance):
        return None
    if not all((model.with_name("driver.pt").is_file(), model.with_name("metadata.json").is_file())):
        return None
    if file_reference(model)["sha256"] != provenance.get("artifacts", {}).get(model.name):
        return None
    if model.resolve().is_relative_to(MODELS.resolve()):
        return model.parent
    run_name = Path(provenance.get("arguments", {}).get("run", args.run)).name
    MODELS.mkdir(parents=True, exist_ok=True)
    target = MODELS / run_name
    if target.exists():
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        target = MODELS / f"{run_name}-{stamp}"
        suffix = 2
        while target.exists():
            target = MODELS / f"{run_name}-{stamp}-{suffix}"
            suffix += 1
    with tempfile.TemporaryDirectory(prefix=".promote-", dir=MODELS) as temporary:
        staged = Path(temporary)
        for name in ("driver.onnx", "driver.pt", "metadata.json"):
            source = model if name == "driver.onnx" else model.with_name(name)
            shutil.copyfile(source, staged / name)
        shutil.copyfile(summary_path, staged / "summary.json")
        staged.rename(target)
    return target
