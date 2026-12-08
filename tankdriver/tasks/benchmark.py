"""Evaluate a selected ONNX on the project's fixed two-seat release benchmark."""
from datetime import datetime
import json
from pathlib import Path
import shutil
import tempfile

from tankdriver.arena import Scenario, evaluate, prepare_game
from tankdriver.experiment import (TEST_GOAL, TEST_MAX_ROUNDS, TEST_PAIRS, TEST_SECONDS, TEST_SEED,
                                   environment, file_reference, release_budget_met, sources, write_json)
from tankdriver.paths import MODELS


MODES = (("classic", False), ("items", True))
FIXED_OPPONENTS = ("guard", "ambush")
DODGE = (
    Scenario("dodge-mixed", "idle", drill="dodge", seconds=2),
)


def matches(rival, opponent=None):
    return tuple(
        Scenario(f"{rival}-{name}", rival, items, seconds=TEST_SECONDS, opponent=opponent)
        for name, items in MODES
    )


def dodge_score(results):
    totals = {field: sum(results[case.name][field] for case in DODGE)
              for field in ("drillPassed", "drillRounds")}
    return {**totals, "survival_rate": totals["drillPassed"] / totals["drillRounds"]}


def self_harm(results):
    rates = {}
    for mode, _ in MODES:
        rows = [results[f"{rival}-{mode}"] for rival in FIXED_OPPONENTS]
        hits = sum(row["selfHits"] for row in rows)
        rounds = sum(sum(row["rounds"]) for row in rows)
        rates[mode] = {"self_hits": hits, "rounds": rounds, "self_hits_per_100": 100 * hits / rounds}
    return rates


def qualify(candidate, baseline, training_start_dodge=None):
    point_holds = {
        case.name: candidate[case.name]["wins"] * 2 > candidate[case.name]["matches"]
        for rival in FIXED_OPPONENTS for case in matches(rival)
    }
    candidate_dodge = dodge_score(candidate)
    if baseline is None:
        safety = None
        if training_start_dodge is not None:
            safety = {"mixed_dodge": candidate_dodge["survival_rate"] >= training_start_dodge}
        return {"champion": None, "fixed_points": point_holds, "safety": safety}
    classic, items = (candidate[f"champion-{mode}"] for mode, _ in MODES)
    wins = classic["wins"] + items["wins"]
    count = classic["matches"] + items["matches"]
    baseline_dodge = dodge_score(baseline)
    candidate_harm, baseline_harm = self_harm(candidate), self_harm(baseline)
    safety = {
        "mixed_dodge_vs_champion": candidate_dodge["survival_rate"] >= baseline_dodge["survival_rate"],
        **{f"self_harm_{mode}": candidate_harm[mode]["self_hits_per_100"] <= baseline_harm[mode]["self_hits_per_100"]
           for mode, _ in MODES},
    }
    if training_start_dodge is not None:
        safety["mixed_dodge_vs_training_start"] = candidate_dodge["survival_rate"] >= training_start_dodge
    return {
        "champion": {"overall": wins * 100 >= count * 53, "classic": classic["wins"] * 2 >= classic["matches"]},
        "fixed_points": point_holds,
        "safety": safety,
    }


def committed(source):
    return bool(source) and all(entry["commit"] and entry["dirty"] is False for entry in source.values())


def benchmark_conditions():
    return {
        "seeds": list(range(TEST_SEED, TEST_SEED + TEST_PAIRS)),
        "swapped_seats": True,
        "round_seconds": TEST_SECONDS,
        "goal": TEST_GOAL,
        "max_rounds": TEST_MAX_ROUNDS,
        "dodge_seconds": {case.name: case.seconds for case in DODGE},
        "dodge_patterns": ["direct", "banked", "cross", "scatter", "own-return"],
        "dodge_survival_seconds": 1,
    }


def run_benchmark(args, model, baseline=None):
    out = args.run / "heldout"
    out.mkdir(parents=True, exist_ok=True)
    model = model.resolve()
    baseline = baseline.resolve() if baseline else None
    fixed = tuple(case for rival in FIXED_OPPONENTS for case in matches(rival))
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
        training_start_dodge = None
        if metadata.is_file():
            reference["training_metadata"] = file_reference(metadata)
            provenance = json.loads(metadata.read_text(encoding="utf-8"))
            if provenance.get("artifacts", {}).get(model.name) == reference["candidate"]["sha256"]:
                preset = provenance.get("arguments", {}).get("preset")
                budget_met = release_budget_met(provenance)
                initial = provenance.get("initial_run", provenance)
                training_committed = committed(provenance.get("sources")) and committed(initial.get("sources"))
                training_start_dodge = (provenance.get("training_baseline") or {}).get("dodge", {}).get("survival_rate")
        conditions = fixed + DODGE
        baseline_copy = folder / "baseline.onnx"
        if baseline is not None:
            shutil.copyfile(baseline, baseline_copy)
            reference["baseline"] = {**file_reference(baseline_copy), "path": str(baseline)}
            conditions += matches("champion", baseline_copy)
        args.staged = folder / "game"
        prepare_game(args.godot, args.game, args.staged, args.run)
        candidate_results = evaluate(args, out / "candidate", candidate_copy, conditions, TEST_PAIRS, TEST_SEED)
        baseline_results = (evaluate(args, out / "baseline", baseline_copy, fixed + DODGE, TEST_PAIRS, TEST_SEED)
                            if baseline is not None else None)
    checks = qualify(candidate_results, baseline_results, training_start_dodge)
    passed = all(all(group.values()) for group in checks.values() if group is not None)
    report = {
        **reference,
        "conditions": benchmark_conditions(),
        "candidate_results": candidate_results,
        "baseline_results": baseline_results,
        "candidate_dodge": dodge_score(candidate_results),
        "baseline_dodge": dodge_score(baseline_results) if baseline_results is not None else None,
        "training_start_dodge": training_start_dodge,
        "candidate_self_harm": self_harm(candidate_results),
        "baseline_self_harm": self_harm(baseline_results) if baseline_results is not None else None,
        "checks": checks,
        "pass": passed,
        "training_preset": preset,
        "training_budget_met": budget_met,
        "release_eligible": bool(
            passed and budget_met
            and training_committed and committed(reference["sources"])
        ),
    }
    summary_path = out / "summary.json"
    write_json(summary_path, report)
    promoted = None
    if passed and (budget_met or report["release_eligible"]):
        promoted = promote_model(model, args, provenance if metadata.is_file() else None, summary_path)
    if promoted:
        report["promoted"] = str(promoted)
        write_json(summary_path, report)
        shutil.copyfile(summary_path, promoted / "summary.json")
    if baseline is None:
        print(f"基线测试完成  {summary_path}", flush=True)
    else:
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
