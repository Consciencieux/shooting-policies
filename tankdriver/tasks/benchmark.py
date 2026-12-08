"""Evaluate a selected ONNX on the project's fixed two-seat release benchmark."""
import json
from pathlib import Path
import shutil
import tempfile

from tankdriver.arena import Scenario, evaluate, prepare_game
from tankdriver.experiment import (TEST_GOAL, TEST_MAX_ROUNDS, TEST_PAIRS, TEST_SECONDS, TEST_SEED,
                                   environment, file_reference, release_budget_met, sources, write_json)


MODES = (("classic", False), ("items", True))
FIXED_OPPONENTS = ("guard", "ambush")
DODGE = (
    Scenario("dodge-direct", "idle", drill="dodge-direct", seconds=2),
    Scenario("dodge-cross", "idle", drill="dodge-cross", seconds=2),
    Scenario("dodge-return", "idle", drill="self-return", seconds=2),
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


def qualify(candidate, baseline):
    point_holds = {
        case.name: candidate[case.name]["wins"] * 2 > candidate[case.name]["matches"]
        for rival in FIXED_OPPONENTS for case in matches(rival)
    }
    if baseline is None:
        return {"champion": None, "fixed_points": point_holds, "safety": None}
    classic, items = (candidate[f"champion-{mode}"] for mode, _ in MODES)
    wins = classic["wins"] + items["wins"]
    count = classic["matches"] + items["matches"]
    candidate_dodge, baseline_dodge = dodge_score(candidate), dodge_score(baseline)
    candidate_harm, baseline_harm = self_harm(candidate), self_harm(baseline)
    return {
        "champion": {"overall": wins * 100 >= count * 53, "classic": classic["wins"] * 2 >= classic["matches"]},
        "fixed_points": point_holds,
        "safety": {
            "mixed_dodge": candidate_dodge["survival_rate"] >= baseline_dodge["survival_rate"],
            **{f"self_harm_{mode}": candidate_harm[mode]["self_hits_per_100"] <= baseline_harm[mode]["self_hits_per_100"]
               for mode, _ in MODES},
        },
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
        if metadata.is_file():
            reference["training_metadata"] = file_reference(metadata)
            provenance = json.loads(metadata.read_text(encoding="utf-8"))
            if provenance.get("artifacts", {}).get(model.name) == reference["candidate"]["sha256"]:
                preset = provenance.get("arguments", {}).get("preset")
                budget_met = release_budget_met(provenance)
                initial = provenance.get("initial_run", provenance)
                training_committed = committed(provenance.get("sources")) and committed(initial.get("sources"))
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
    checks = qualify(candidate_results, baseline_results)
    passed = all(all(group.values()) for group in checks.values() if group is not None)
    report = {
        **reference,
        "conditions": benchmark_conditions(),
        "candidate_results": candidate_results,
        "baseline_results": baseline_results,
        "candidate_dodge": dodge_score(candidate_results),
        "baseline_dodge": dodge_score(baseline_results) if baseline_results is not None else None,
        "candidate_self_harm": self_harm(candidate_results),
        "baseline_self_harm": self_harm(baseline_results) if baseline_results is not None else None,
        "checks": checks,
        "pass": passed if baseline is not None else None,
        "training_preset": preset,
        "training_budget_met": budget_met,
        "release_eligible": bool(
            baseline is not None and passed and budget_met
            and training_committed and committed(reference["sources"])
        ),
    }
    write_json(out / "summary.json", report)
    if baseline is None:
        print(f"基线测试完成  {out / 'summary.json'}", flush=True)
        return True
    print(f"正式复测{'通过' if passed else '未通过'}  {out / 'summary.json'}", flush=True)
    return passed
