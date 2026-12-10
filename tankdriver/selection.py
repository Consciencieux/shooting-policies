"""Fixed selection evaluation, ranking, and degradation reporting."""
import json
import math
from pathlib import Path

from tankdriver.arena import Scenario, evaluate


SELECTION_SEED = 4_000_000

SELECTION_PAIRS = 8

DODGE_SELECTION_PAIRS = 16

FIXED_OPPONENTS = ("guard", "ambush")

MODES = (("classic", False), ("items", True))

def opponent_scenarios(opponent, prefix):
    return [
        Scenario(f"{prefix}-{label}", "policy", items, opponent=opponent)
        for label, items in MODES
    ]

def offensive_scenarios():
    return (
        Scenario("hard-classic", "hard", False),
        Scenario("coach-classic", "coach", False),
        Scenario("hard-items", "hard", True),
        Scenario("coach-items", "coach", True),
    )

def fixed_scenarios():
    return tuple(
        Scenario(f"{rival}-{label}", rival, items)
        for rival in FIXED_OPPONENTS
        for label, items in MODES
    )

def dodge_scenario():
    return (Scenario("dodge-mixed", "idle", drill="dodge", seconds=2),)

def dodge_rate(report):
    row = report["dodge-mixed"]
    return row["drillPassed"] / max(1, row["drillRounds"])

def load_archive_self_harm(archive):
    if archive is None:
        return None, None
    summary_path = Path(archive).resolve().parent / "summary.json"
    if not summary_path.is_file():
        return None, summary_path
    try:
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        metrics = summary["candidate_self_harm"]
        rates = {
            mode: float(metrics[mode]["self_hits_per_100"])
            for mode, _ in MODES
        }
        if not all(math.isfinite(rate) and rate >= 0 for rate in rates.values()):
            return None, summary_path
        return rates, summary_path
    except (OSError, KeyError, TypeError, ValueError, json.JSONDecodeError):
        return None, summary_path

def rule_rows(report):
    names = (
        scenario.name
        for scenario in (*offensive_scenarios(), *fixed_scenarios())
    )
    return {name: report[name] for name in names}

def selection_metrics(report, starting_dodge, archive_self_harm=None):
    rules = rule_rows(report)
    rule_wins = sum(row["wins"] for row in rules.values())
    rule_matches = sum(row["matches"] for row in rules.values())
    rule_rate = rule_wins / max(1, rule_matches)
    fixed_names = tuple(scenario.name for scenario in fixed_scenarios())
    fixed_checks = {
        name: report[name]["wins"] * 2 > report[name]["matches"]
        for name in fixed_names
    }
    dodge_passed = report["dodge-mixed"]["drillPassed"]

    archive_present = "archive-classic" in report
    archive_wins = archive_matches = 0
    archive_rate = archive_classic_rate = None
    dodge_target = max(starting_dodge, .5625) if archive_present else starting_dodge
    dodge_ok = dodge_rate(report) >= dodge_target
    checks = [*fixed_checks.values(), dodge_ok]
    if archive_present:
        classic = report["archive-classic"]
        items = report["archive-items"]
        archive_wins = classic["wins"] + items["wins"]
        archive_matches = classic["matches"] + items["matches"]
        archive_rate = archive_wins / max(1, archive_matches)
        archive_classic_rate = classic["wins"] / max(1, classic["matches"])
        reference_ok = archive_self_harm is not None and all(
            mode in archive_self_harm for mode, _ in MODES
        )
        checks.extend((
            archive_rate >= .53,
            archive_classic_rate >= .50,
            reference_ok and classic["self_hits_per_100"] <= archive_self_harm["classic"],
            reference_ok and items["self_hits_per_100"] <= archive_self_harm["items"],
        ))
        core_score = archive_rate + rule_rate
    else:
        core_score = rule_wins

    return {
        "all_gates_ok": all(checks),
        "passed_gate_count": sum(checks),
        "gate_count": len(checks),
        "core_score": core_score,
        "dodge_passed": dodge_passed,
        "rule_wins": rule_wins,
        "rule_rate": rule_rate,
        "archive_present": archive_present,
        "archive_wins": archive_wins,
        "archive_matches": archive_matches,
        "archive_rate": archive_rate,
        "archive_classic_rate": archive_classic_rate,
        "fixed_checks": fixed_checks,
        "total_self_harm": sum(row.get("selfHits", 0) for row in report.values()),
    }

def ranking(report, starting_dodge, archive_self_harm=None):
    metrics = selection_metrics(report, starting_dodge, archive_self_harm)
    return (
        metrics["all_gates_ok"],
        metrics["passed_gate_count"],
        metrics["core_score"],
        metrics["dodge_passed"],
        -metrics["total_self_harm"],
    )

def selection_scenarios(history, archive, warm=None):
    if archive is not None:
        anchor, label = archive, "archive"
    elif warm is not None:
        anchor, label = warm, "warm"
    elif history:
        anchor, label = history[0], "warm"
    else:
        raise RuntimeError("Selection requires the fixed archive or warm opponent")
    return (
        *opponent_scenarios(anchor, label),
        *offensive_scenarios(),
        *fixed_scenarios(),
        *dodge_scenario(),
    )

def evaluate_selection(args, model, folder, history, archive, title):
    scenarios = selection_scenarios(
        history, archive, args.run / "candidate" / "work" / "warm.onnx",
    )
    match_scenarios = tuple(scenario for scenario in scenarios if scenario.name != "dodge-mixed")
    dodge_scenarios = tuple(scenario for scenario in scenarios if scenario.name == "dodge-mixed")
    report = evaluate(
        args, folder, model,
        match_scenarios,
        SELECTION_PAIRS, SELECTION_SEED, goal=5, title=title,
    )
    report.update(evaluate(
        args, folder / "dodge", model,
        dodge_scenarios,
        DODGE_SELECTION_PAIRS, SELECTION_SEED, goal=5, title=f"{title} 躲弹",
    ))
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "summary.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8",
    )
    return report

def self_harm_rate(report, mode):
    rows = [
        row for name, row in report.items()
        if name.endswith(f"-{mode}") and name != "dodge-mixed"
    ]
    hits = sum(row.get("selfHits", 0) for row in rows)
    rounds = sum(sum(row.get("rounds", ())) for row in rows)
    return 100 * hits / max(1, rounds)

def report_rank(title, report, rank, selected, elapsed, starting_dodge,
                archive_self_harm=None, ppo_metrics=None, redline_reasons=(), restored=False):
    metrics = selection_metrics(report, starting_dodge, archive_self_harm)
    gate = "通过" if metrics["all_gates_ok"] else "未通过"
    if metrics["archive_present"]:
        archive_summary = (
            f"archive {metrics['archive_wins']}/{metrics['archive_matches']} "
            f"({metrics['archive_rate']:.1%}; classic {report['archive-classic']['wins']}/"
            f"{report['archive-classic']['matches']})"
        )
    else:
        archive_summary = "warm 固定考官"
    fixed = "，".join(
        f"{name} {report[name]['wins']}/{report[name]['matches']}"
        for name in ("guard-classic", "guard-items", "ambush-classic", "ambush-items")
    )
    dodge = report["dodge-mixed"]
    entropy = "—" if ppo_metrics is None else f"{ppo_metrics['mean_entropy']:.3f}"
    kl = "—" if ppo_metrics is None else ("是" if ppo_metrics["kl_early_stop"] else "否")
    reasons = "、".join(redline_reasons) if redline_reasons else "否"
    print(
        f"{title}  门禁 {gate} ({metrics['passed_gate_count']}/{metrics['gate_count']})，"
        f"{archive_summary}，固定点位 {fixed}，dodge {dodge['drillPassed']}/{dodge['drillRounds']}，"
        f"rule_wins {metrics['rule_wins']}，自伤/百回合 classic/items "
        f"{self_harm_rate(report, 'classic'):.2f}/{self_harm_rate(report, 'items'):.2f}，"
        f"mean_entropy {entropy}，KL早停 {kl}，退化红线 {reasons}，读档 {'是' if restored else '否'}，"
        f"当前最佳 {selected}，本轮耗时 {elapsed:.1f} 秒",
        flush=True,
    )
