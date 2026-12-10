"""Train one Driver policy from demonstrations and balanced PPO rollouts."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from time import monotonic

import numpy as np
import torch

from tankdriver.arena import Scenario, evaluate, evaluate_builtin, prepare_game, rollout
from tankdriver.experiment import (
    PPO, add_budget, default_workers, file_reference, record_ppo, record_run,
    save_selected, set_budget,
)
from tankdriver.paths import ROOT
from tankdriver.policy import Driver, RECORD, export
from tankdriver.progress import Progress, Tally, configure_terminal
from tankdriver.ppo import (
    IMITATION_EPOCHS, LEARNING_RATE, SAMPLING_QUOTAS, batches,
    discounted_returns, imitate, ppo, prepare_advantages, quota_counts,
    warmup_critic,
)
from tankdriver.selection import (
    DODGE_SELECTION_PAIRS, FIXED_OPPONENTS, MODES, SELECTION_PAIRS,
    SELECTION_SEED, dodge_rate, dodge_scenario, evaluate_selection,
    fixed_scenarios, load_archive_self_harm, offensive_scenarios,
    opponent_scenarios, ranking, report_rank, rule_rows, selection_metrics,
    selection_scenarios, self_harm_rate,
)


MAX_HISTORY = 8


def default_game():
    if os.getenv("GAME"):
        return Path(os.environ["GAME"])
    sibling = ROOT.parent / "Tank-Trouble"
    if (sibling / "TankGame.csproj").is_file():
        return sibling
    return ROOT.parent.parent / "Development" / "Tank-Trouble"


def _find_windows_godot():
    roots = [
        Path(os.environ["ProgramFiles"]) if os.environ.get("ProgramFiles") else None,
        Path(r"D:\Program Files"),
        Path.home() / "Applications",
        Path.home() / "Downloads",
    ]
    candidates = []
    for root in roots:
        if root is None or not root.is_dir():
            continue
        for exe in root.glob("Godot*/*.exe"):
            name = exe.name.lower()
            if "godot" not in name:
                continue
            score = (
                1 if "mono" in name or "mono" in exe.parent.name.lower() else 0,
                1 if "console" in name else 0,
                exe.parent.name.lower(),
            )
            candidates.append((score, exe))
    if not candidates:
        return None
    candidates.sort(key=lambda item: item[0], reverse=True)
    return str(candidates[0][1])


def default_godot():
    if os.getenv("GODOT"):
        return os.environ["GODOT"]
    if shutil.which("godot"):
        return "godot"
    if sys.platform == "darwin":
        for app in ("Godot_mono.app", "Godot.app"):
            bundle = Path("/Applications") / app / "Contents" / "MacOS" / "Godot"
            if bundle.is_file():
                return str(bundle)
    elif sys.platform == "win32":
        found = _find_windows_godot()
        if found:
            return found
    return "godot"


def load_samples(paths):
    records = np.concatenate([np.fromfile(path, dtype=RECORD) for path in paths])
    if not len(records):
        raise RuntimeError("Training received no decisions")
    names = RECORD.names
    if names is None:
        raise RuntimeError("Training record layout is missing field names")
    return tuple(torch.from_numpy(records[name].copy()) for name in names)


def concatenate(*datasets):
    return tuple(torch.cat(parts) for parts in zip(*datasets))


def distribute_pairs(scenarios, pair_count, offset=0):
    if pair_count <= 0:
        return []
    counts = [0] * len(scenarios)
    for pair in range(pair_count):
        counts[(pair + offset) % len(scenarios)] += 1
    return [(scenario, count * 2) for scenario, count in zip(scenarios, counts) if count]


def unique_opponents(history, archive=None):
    paths = []
    seen = set()
    for path in [*history, *([archive] if archive else [])]:
        key = Path(path).resolve()
        if key not in seen:
            seen.add(key)
            paths.append(key)
    return paths


def history_assignments(history, archive, pair_count, offset=0):
    opponents = unique_opponents(history, archive)
    if not opponents:
        raise RuntimeError("The history opponent pool is empty")
    assignments = {}
    for pair in range(pair_count):
        path = opponents[(pair + offset) % len(opponents)]
        items = bool(pair % 2)
        key = (path, items)
        assignments[key] = assignments.get(key, 0) + 1
    rows = []
    for index, ((path, items), count) in enumerate(assignments.items()):
        label = "items" if items else "classic"
        scenario = Scenario(f"history-{index}-{label}", "policy", items, opponent=path)
        rows.append((scenario, count * 2))
    return rows


def training_assignments(category, history, archive, matches, offset):
    pairs = matches // 2
    if category == "history":
        return history_assignments(history, archive, pairs, offset)
    if category == "offensive":
        scenarios = offensive_scenarios()
    elif category == "fixed":
        scenarios = fixed_scenarios()
    elif category == "dodge":
        scenarios = dodge_scenario()
        return distribute_pairs(scenarios, pairs * 4, offset)
    else:
        raise ValueError(f"Unknown training category: {category}")
    return distribute_pairs(scenarios, pairs, offset)


def collect_category(args, folder, category, assignments, mode, model, seed):
    jobs = [(scenario, count, index) for index, (scenario, count) in enumerate(assignments)]
    if not jobs:
        raise RuntimeError(f"No rollout jobs for {category}")
    board = args.board
    labels = {
        "history": "历史模型",
        "offensive": "主动进攻",
        "fixed": "固定点位",
        "dodge": "混合躲弹",
        "demonstration": "示范对局",
        "dagger": "DAgger 纠偏",
    }
    title = f"{labels.get(category, category)} ({mode})"
    if board:
        board.open(title, [
            (f"job-{index}", scenario.name, scenario.rival, count)
            for scenario, count, index in jobs
        ])

    def task(entry):
        scenario, count, index = entry
        dest = folder / scenario.name
        on_progress = Tally(board, f"job-{index}", scenario.name) if board else None
        rows = rollout(
            args, dest, scenario, mode, seed + index * 10_000, count, model,
            goal=1, pairs=True, on_progress=on_progress,
            on_retry=board.log if board else None,
        )
        return dest.with_suffix(".bin"), rows

    try:
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            outputs = list(pool.map(task, jobs))
    finally:
        if board:
            board.close()
    datasets = load_samples([path for path, _ in outputs])
    return datasets, [row for _, rows in outputs for row in rows]


def cold_start_assignments(matches):
    pairs = matches // 2
    assignments = []
    assignments.extend(distribute_pairs(offensive_scenarios(), pairs))
    assignments.extend(distribute_pairs(fixed_scenarios(), pairs))
    assignments.extend(distribute_pairs(dodge_scenario(), pairs * 4))
    return assignments


def collect_demonstrations(args, folder, seed):
    data, _ = collect_category(
        args, folder, "demonstration", cold_start_assignments(args.matches),
        "demo", None, seed,
    )
    return data


def collect_training(args, folder, model, history, iteration, mode="ppo"):
    datasets = {}
    for index, category in enumerate(SAMPLING_QUOTAS):
        assignments = training_assignments(
            category, history, args.archive, args.matches,
            offset=iteration + index,
        )
        datasets[category], _ = collect_category(
            args, folder / category, category, assignments, mode, model,
            args.seed + iteration * 40_000 + index * 3_000,
        )
    return datasets


def save_checkpoint(path, model, optimizer, iteration, best_rank, selected, history,
                    baseline_report, rng, tracking):
    torch.save({
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "iteration": iteration,
        "best_rank": list(best_rank),
        "selected": str(selected.relative_to(path.parents[3])),
        "history": [str(item.relative_to(path.parents[3])) for item in history],
        "baseline_report": baseline_report,
        "rng": rng,
        "tracking": tracking,
    }, path)


def train(args, parser):
    work = args.run / "candidate" / "work"
    work.mkdir(parents=True, exist_ok=True)
    archive_self_harm, archive_summary_path = load_archive_self_harm(args.archive)
    if args.archive is not None and archive_self_harm is None:
        print(
            f"archive 自伤基线缺失或无效：{archive_summary_path}；对应两项门禁将不通过",
            flush=True,
        )
    record_run(args, "tankdriver.tasks.train", inputs={
        key: file_reference(value)
        for key, value in {
            "init": args.init, "resume": args.resume, "archive": args.archive,
        }.items() if value is not None
    } | {"demonstrations": [file_reference(path) for path in args.demo or []]},
        settings={
            "optimizer": "Adam",
            "learning_rate": LEARNING_RATE,
            "imitation_epochs": IMITATION_EPOCHS,
            "selection_seed": SELECTION_SEED,
            "selection_pairs": {"default": SELECTION_PAIRS, "dodge-mixed": DODGE_SELECTION_PAIRS},
            "sampling_quotas": SAMPLING_QUOTAS,
            "history_pool_size": MAX_HISTORY,
            "selection_archive_self_harm": {
                "source": file_reference(archive_summary_path)
                if archive_summary_path is not None and archive_summary_path.is_file() else None,
                "rates_per_100": archive_self_harm,
            },
            "reward": {
                "win": 1.0, "loss": -1.0, "dodge_pass": 1.0, "dodge_hit": -1.0,
                "ppo_draw": -0.80,
                "stationary_no_threat": {
                    "max_speed": 15, "threat_radius": 160, "after_decisions": 30,
                    "penalty_per_decision": -0.005, "cap_per_match": -0.30,
                },
                "crowded_fire": {
                    "minimum_in_flight": 3, "penalty_per_shot": -0.02,
                    "cap_per_match": -0.12,
                },
                "lethal_self_hit": -0.10,
            },
        })

    model = Driver()
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    warm = work / "warm.onnx"
    warm_weights = work / "warm.pt"
    start = 1

    if args.resume:
        state = torch.load(args.resume, weights_only=True)
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        torch.set_rng_state(state["rng"])
        start = state["iteration"] + 1
        selected = args.run / state["selected"]
        history = [args.run / path for path in state["history"]]
        baseline_report = state["baseline_report"]
        starting_dodge = dodge_rate(baseline_report)
        tracking = state.get("tracking")
        if tracking is None:
            resume_report = evaluate_selection(
                args, selected, work / "selection-resume", history, args.archive, "resume",
            )
            best_rank = ranking(resume_report, starting_dodge, archive_self_harm)
            best_checkpoint = selected.with_suffix(".pt")
            score = selection_metrics(resume_report, starting_dodge, archive_self_harm)
            best_rule_wins = score["rule_wins"]
            best_archive_rate = score["archive_rate"]
            best_core_score = score["core_score"]
            previous_core_score = best_core_score
            core_down_streak = weak_rule_streak = weak_dodge_streak = 0
            readback_count = 0
            last_readback_iteration = -2
            print("旧断点已按固定考卷重评，退化计数从当前模型重新累计", flush=True)
        else:
            best_rank = tuple(state["best_rank"])
            best_checkpoint = Path(tracking["best_checkpoint"])
            best_rule_wins = tracking["best_rule_wins"]
            best_archive_rate = tracking["best_archive_rate"]
            best_core_score = tracking["best_core_score"]
            previous_core_score = tracking["previous_core_score"]
            core_down_streak = tracking["core_down_streak"]
            weak_rule_streak = tracking["weak_rule_streak"]
            weak_dodge_streak = tracking["weak_dodge_streak"]
            readback_count = tracking["readback_count"]
            last_readback_iteration = tracking["last_readback_iteration"]
    else:
        if args.init:
            try:
                model.load_state_dict(torch.load(args.init, weights_only=True))
            except RuntimeError as error:
                parser.error(f"Checkpoint is incompatible with Driver: {error}")
        else:
            demonstrations = load_samples(args.demo) if args.demo else collect_demonstrations(
                args, work / "demonstrations", args.seed + 100,
            )
            imitate(model, demonstrations, IMITATION_EPOCHS[0], args.board)
            export(model, warm, demonstrations[0][0])
            corrections = collect_training(
                args, work / "dagger", warm, [warm], 0, mode="dagger",
            )
            combined = concatenate(demonstrations, *corrections.values())
            imitate(model, combined, IMITATION_EPOCHS[1], args.board)
            export(model, warm, demonstrations[0][0])

        if args.init:
            export(model, warm, torch.zeros(699))
        torch.save(model.state_dict(), warm_weights)
        history = [warm]
        baseline_report = evaluate_selection(
            args, warm, work / "selection-start", [warm], args.archive, "start",
        )
        starting_dodge = dodge_rate(baseline_report)
        best_rank = ranking(baseline_report, starting_dodge, archive_self_harm)
        selected = warm
        best_checkpoint = warm_weights
        score = selection_metrics(baseline_report, starting_dodge, archive_self_harm)
        best_rule_wins = score["rule_wins"]
        best_archive_rate = score["archive_rate"]
        best_core_score = score["core_score"]
        previous_core_score = best_core_score
        core_down_streak = weak_rule_streak = weak_dodge_streak = 0
        readback_count = 0
        last_readback_iteration = -2
        report_rank(
            "start", baseline_report, best_rank, selected.relative_to(args.run), 0.,
            starting_dodge, archive_self_harm,
        )

    for iteration in range(start, args.iterations + 1):
        started = monotonic()
        print(f"\n── 第 {iteration}/{args.iterations} 轮训练 ──", flush=True)
        folder = work / f"iter-{iteration:03d}"
        folder.mkdir(parents=True, exist_ok=True)
        rollout_policy = folder / "policy.onnx"
        export(model, rollout_policy, torch.zeros(699))
        datasets = collect_training(args, folder / "rollouts", rollout_policy, history, iteration)
        if iteration == 1 and not args.resume:
            warmup_critic(model, datasets)
        if args.iterations <= 1:
            entropy_weight = PPO.entropy_weight
        else:
            progress = (iteration - 1) / (args.iterations - 1)
            entropy_weight = PPO.entropy_weight + (0.001 - PPO.entropy_weight) * progress
        ppo_metrics = ppo(model, optimizer, datasets, args.board, entropy_weight=entropy_weight)
        record_ppo(folder, ppo_metrics, args.matches)

        candidate = folder / "driver.onnx"
        candidate_weights = folder / "driver.pt"
        export(model, candidate, datasets["history"][0][0])
        torch.save(model.state_dict(), candidate_weights)
        report = evaluate_selection(
            args, candidate, folder / "selection", history, args.archive,
            f"iter-{iteration:03d}",
        )
        rank = ranking(report, starting_dodge, archive_self_harm)
        score = selection_metrics(report, starting_dodge, archive_self_harm)
        current_rule_wins = score["rule_wins"]
        current_archive_rate = score["archive_rate"]
        current_core_score = score["core_score"]
        current_dodge_rate = dodge_rate(report)

        weak_rule_streak = (
            weak_rule_streak + 1 if current_rule_wins < best_rule_wins * .90 else 0
        )
        weak_dodge_streak = (
            weak_dodge_streak + 1 if current_dodge_rate < starting_dodge else 0
        )
        if current_core_score < previous_core_score:
            core_down_streak += 1
        else:
            core_down_streak = 0

        redline_reasons = []
        if current_rule_wins < best_rule_wins * .80:
            redline_reasons.append("rule_wins 单轮下跌超过20%")
        if (
            current_archive_rate is not None
            and best_archive_rate is not None
            and current_archive_rate < best_archive_rate - .22
        ):
            redline_reasons.append("archive 胜率单轮下跌超过15个百分点")
        if weak_rule_streak >= 3 and weak_dodge_streak >= 3:
            redline_reasons.append("连续3轮 rule_wins 与 dodge 均未恢复")
        if ppo_metrics["mean_entropy"] < .2 and core_down_streak >= 2:
            redline_reasons.append("mean_entropy低于0.2且core_score连续下滑")

        restored = False
        if redline_reasons:
            if readback_count < 1 and iteration - last_readback_iteration > 1:
                model.load_state_dict(torch.load(best_checkpoint, weights_only=True))
                optimizer.state.clear()
                for group in optimizer.param_groups:
                    group["lr"] *= .5
                readback_count += 1
                last_readback_iteration = iteration
                restored = True
                core_down_streak = weak_rule_streak = weak_dodge_streak = 0
                previous_core_score = best_core_score
                print(
                    f"训练退化读档：{'；'.join(redline_reasons)}；回退至 {best_checkpoint}，"
                    f"学习率减半至 {optimizer.param_groups[0]['lr']:.8f}，优化器状态已重置",
                    flush=True,
                )
            else:
                previous_core_score = current_core_score
                print(
                    f"训练退化红线：{'；'.join(redline_reasons)}；本次读档已用尽或仍在冷却期",
                    flush=True,
                )
        else:
            if rank > best_rank:
                selected = candidate
                best_rank = rank
                best_checkpoint = candidate_weights
            if current_core_score > best_core_score or iteration % 2 == 0:
                history.append(candidate)
                history = history[-MAX_HISTORY:]
            best_rule_wins = max(best_rule_wins, current_rule_wins)
            if current_archive_rate is not None:
                best_archive_rate = max(best_archive_rate or 0.0, current_archive_rate)
            best_core_score = max(best_core_score, current_core_score)
            previous_core_score = current_core_score

        report_rank(
            f"iter-{iteration:03d}", report, rank, selected.relative_to(args.run),
            monotonic() - started, starting_dodge, archive_self_harm,
            ppo_metrics, redline_reasons, restored,
        )
        tracking = {
            "best_checkpoint": str(best_checkpoint.resolve()),
            "best_rule_wins": best_rule_wins,
            "best_archive_rate": best_archive_rate,
            "best_core_score": best_core_score,
            "previous_core_score": previous_core_score,
            "core_down_streak": core_down_streak,
            "weak_rule_streak": weak_rule_streak,
            "weak_dodge_streak": weak_dodge_streak,
            "readback_count": readback_count,
            "last_readback_iteration": last_readback_iteration,
        }
        save_checkpoint(
            folder / "resume.pt", model, optimizer, iteration, best_rank, selected,
            history, baseline_report, torch.get_rng_state(), tracking,
        )

    selected_weights = selected.with_suffix(".pt")
    save_selected(
        args.run, selected, selected_weights, "Driver",
        (work / f"iter-{iteration:03d}" for iteration in range(1, args.iterations + 1)),
        training_baseline={"dodge": {
            "drillPassed": baseline_report["dodge-mixed"]["drillPassed"],
            "drillRounds": baseline_report["dodge-mixed"]["drillRounds"],
            "survival_rate": starting_dodge,
        }},
    )


def _format_failure(error, run_dir):
    if isinstance(error, subprocess.TimeoutExpired):
        return f"子进程超时（{error.timeout} 秒），请检查日志目录：{run_dir}"
    if isinstance(error, subprocess.CalledProcessError):
        cmd = " ".join(str(part) for part in error.cmd[:4])
        return f"子进程执行失败（退出码 {error.returncode}）：{cmd} ...，请检查日志目录：{run_dir}"
    return f"运行失败：{error}"


def main():
    configure_terminal()
    parser = argparse.ArgumentParser(
        prog="train",
        description="训练、评估或正式复测 Tank Trouble 坦克 AI。",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "常用示例:\n"
            "  uv run --locked python -m tankdriver.tasks.train --choose\n"
            "  uv run --locked python -m tankdriver.tasks.train --preset quick --run runs/smoke\n"
            "  uv run --locked python -m tankdriver.tasks.train --benchmark runs/v0.2.0/candidate/driver.onnx "
            "--baseline models/v0.1.0/driver.onnx --run runs/v0.2.0\n"
        ),
    )
    parser.add_argument("--game", type=Path, default=default_game(), help="Tank-Trouble 游戏源码目录")
    parser.add_argument("--godot", default=default_godot(), help="Godot .NET 控制台可执行文件路径")
    parser.add_argument("--run", type=Path, help="输出与日志目录（默认 runs/pilot）")
    parser.add_argument("--demo", nargs="+", type=Path, help="离线示范样本 .bin 文件")
    add_budget(parser, default=None)
    parser.add_argument("--iterations", type=int, help="覆盖训练轮数")
    parser.add_argument("--archive", type=Path, help="训练期保留在历史池并对标门禁的基线 ONNX")
    parser.add_argument("--baseline", type=Path, help="正式复测对比的上一代冠军 ONNX（需配合 --benchmark）")
    parser.add_argument("--workers", type=int, default=default_workers(), help="并行采样进程数")
    parser.add_argument("--timeout", type=int, default=1800, help="单次采样进程超时秒数")
    parser.add_argument("--seed", type=int, default=731, help="随机种子")
    evaluation = parser.add_mutually_exclusive_group()
    evaluation.add_argument("--benchmark", type=Path, help="对指定 ONNX 运行正式复测")
    evaluation.add_argument("--eval-only", type=Path, help="对指定 ONNX 运行快速诊断对局")
    parser.add_argument("--hide-items", action="store_true", help="快速诊断时隐藏道具信息（需配合 --eval-only）")
    parser.add_argument("--players", choices=(2, 3, 4), type=int, default=2, help="快速诊断上阵车数")
    parser.add_argument("--pairs", type=int, default=32, help="快速诊断每模式地图对数")
    parser.add_argument("--pairs-per-job", type=int, default=4, help="快速诊断单进程地图对数")
    parser.add_argument("--choose", action="store_true", help="打开交互式配置面板")
    parser.add_argument("-q", "--quiet", action="store_true", help="静默进度条输出，仅保留关键结果与告警")
    initial = parser.add_mutually_exclusive_group()
    initial.add_argument("--resume", type=Path, help="从已有 iter-*/resume.pt 断点恢复训练")
    initial.add_argument("--init", type=Path, help="接力训练的初始 .pt 权重文件")
    args = parser.parse_args()

    if args.run is None:
        args.run = args.resume.resolve().parents[3] if args.resume else Path("runs/pilot")
    args.run = args.run.resolve()
    args.game = args.game.resolve()

    explicit_task = any((args.preset, args.resume, args.eval_only, args.benchmark, args.init, args.demo))
    if args.choose or (not explicit_task and sys.stdin.isatty() and sys.stdout.isatty()):
        from tankdriver.panel import choose
        if choose(args) is None:
            print("已取消。")
            return
    elif not explicit_task:
        parser.error("请指定任务参数（例如 --preset quick/scratch、--benchmark、--eval-only 或 --choose）")

    args.run.mkdir(parents=True, exist_ok=True)

    if args.baseline and not args.benchmark:
        parser.error("--baseline requires --benchmark")
    if args.hide_items and not args.eval_only:
        parser.error("--hide-items requires --eval-only")

    if args.benchmark:
        for path in (args.benchmark, args.baseline):
            if path is not None and not path.is_file():
                parser.error(f"Model file not found: {path}")
        if min(args.workers, args.timeout) <= 0:
            parser.error("--workers and --timeout must be positive")
        if not (args.game / "TankGame.csproj").is_file():
            parser.error(f"Tank Trouble source not found in {args.game}. Set --game.")
        editor = shutil.which(args.godot)
        if not editor:
            parser.error(f"Godot .NET editor not found: {args.godot}. Set --godot or GODOT.")
        args.godot = str(Path(editor).absolute())
        if not shutil.which("dotnet"):
            parser.error("Install the .NET 11 SDK and add dotnet to PATH.")
        args.board = Progress(quiet=args.quiet)
        from tankdriver.tasks.benchmark import run_benchmark
        try:
            passed = run_benchmark(args, args.benchmark, args.baseline)
        except KeyboardInterrupt:
            print("\n已中断。", file=sys.stderr)
            raise SystemExit(130)
        except (subprocess.CalledProcessError, subprocess.TimeoutExpired, RuntimeError, OSError) as error:
            print(_format_failure(error, args.run), file=sys.stderr)
            raise SystemExit(1)
        raise SystemExit(0 if passed else 1)

    if args.resume:
        metadata_path = args.run / "metadata.json"
        if not metadata_path.is_file():
            parser.error(f"Resume metadata not found: {metadata_path}")
        previous = json.loads(metadata_path.read_text(encoding="utf-8"))["arguments"]
        args.preset = args.preset or previous["preset"]
        args.matches = args.matches if args.matches is not None else previous["matches"]
        args.iterations = args.iterations if args.iterations is not None else previous["iterations"]
        args.archive = args.archive or (Path(previous["archive"]) if previous.get("archive") else None)
    elif args.preset is None and not args.eval_only:
        args.preset = "standard" if args.init else "scratch"

    if not args.eval_only:
        if args.preset == "standard" and not (args.init or args.resume):
            parser.error("--preset standard requires --init with a trained Driver checkpoint")
        if args.preset == "scratch" and args.init:
            parser.error("--preset scratch starts from fresh weights and cannot use --init")
        if args.preset not in ("quick", "standard", "scratch"):
            parser.error("--preset must be quick, standard, or scratch")
        if args.iterations is None:
            set_budget(args, "iterations")
        elif args.matches is None:
            from tankdriver.experiment import PRESETS
            args.matches = PRESETS[args.preset].matches
        if min(args.iterations, args.matches, args.workers, args.timeout) <= 0 or args.matches % 2:
            parser.error("Iterations, workers and timeout must be positive; matches must be an even number")

    if min(args.workers, args.timeout, args.pairs, args.pairs_per_job) <= 0:
        parser.error("Workers, timeout, pairs and pairs-per-job must be positive")
    for path in (args.init, args.resume, args.archive, *(args.demo or []), args.eval_only):
        if path is not None and not path.is_file():
            parser.error(f"Input file not found: {path}")
    if args.archive:
        args.archive = args.archive.resolve()

    editor = shutil.which(args.godot)
    if not editor:
        parser.error(f"Godot .NET editor not found: {args.godot}. Set --godot or GODOT.")
    args.godot = str(Path(editor).absolute())
    if not shutil.which("dotnet"):
        parser.error("Install the .NET 11 SDK and add dotnet to PATH.")
    if not (args.game / "TankGame.csproj").is_file():
        parser.error(f"Tank Trouble source not found in {args.game}. Set --game.")

    args.board = Progress(quiet=args.quiet)
    torch.set_num_threads(2)
    torch.manual_seed(args.seed)

    try:
        if args.eval_only:
            with tempfile.TemporaryDirectory(prefix="tank-diagnostic-") as temporary:
                args.staged = Path(temporary) / "game"
                prepare_game(args.godot, args.game, args.staged, args.run / "diagnostic")
                evaluate_builtin(args, args.eval_only.resolve(), args.pairs, args.run / "diagnostic", args.players)
            return

        with tempfile.TemporaryDirectory(prefix="tank-train-") as temporary:
            args.staged = Path(temporary) / "game"
            args.board.open("准备游戏环境", [
                ("copy", "游戏副本", "复制源码", 1),
                ("build", "游戏副本", "编译 .NET 11", 1),
                ("import", "Godot", "导入资源", 1),
            ])
            try:
                prepare_game(
                    args.godot, args.game, args.staged, args.run / "candidate" / "work",
                    on_step=lambda step: args.board.set(step, 1, "完成"),
                )
            finally:
                args.board.close()
            train(args, parser)
    except KeyboardInterrupt:
        from tankdriver.panel import latest_resume
        print("\n已中断。", file=sys.stderr)
        pending = latest_resume(args.run, args.iterations)
        if pending is not None:
            print(
                f"可通过以下命令接着训练：\n  uv run --locked python -m tankdriver.tasks.train --resume {pending}",
                file=sys.stderr,
            )
        raise SystemExit(130)
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired, RuntimeError, OSError) as error:
        print(_format_failure(error, args.run), file=sys.stderr)
        raise SystemExit(1)


if __name__ == "__main__":
    main()
