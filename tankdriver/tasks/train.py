"""Train one Driver policy directly on real Tank Trouble matches."""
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
    PPO, TEST_SECONDS, add_budget, condition_name, default_workers, file_reference,
    record_ppo, record_run, save_selected, set_budget,
)
from tankdriver.paths import ROOT
from tankdriver.policy import Driver, RECORD, export
from tankdriver.imitation import IMITATION_EPOCHS, imitate
from tankdriver.progress import Progress, Tally, configure_terminal
from tankdriver.ppo import (
    CRITIC_WARMUP_EPOCHS, CRITIC_WARMUP_RATE, LEARNING_RATE, ppo, warmup_critic,
)


TEMPERATURE_START = 0.60
TEMPERATURE_END = 0.35
DAGGER_TEMPERATURE = 0.55
MAX_HISTORY = 6
SELECTION_PAIRS = 8
BOT_LEVELS = (0, 1, 2)
BOT_NAMES = {0: "easy", 1: "medium", 2: "hard"}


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


def bot_scenarios(pairs):
    """Split paired bot matches across easy/medium/hard, classic and items."""
    keys = [(level, items) for level in BOT_LEVELS for items in (False, True)]
    counts = {key: 0 for key in keys}
    for index in range(pairs):
        counts[keys[index % len(keys)]] += 1
    jobs = []
    for (level, items), count in counts.items():
        if not count:
            continue
        mode = "items" if items else "classic"
        jobs.append((
            Scenario(f"bot-{BOT_NAMES[level]}-{mode}", items=items, difficulty=level, seconds=TEST_SECONDS),
            count * 2,
        ))
    return jobs


def build_jobs(matches, history, archive, iteration):
    """Build paired real-match rollout jobs: Bot difficulty ladder + History/Archive self-play."""
    opponents = []
    seen = set()
    for path in [*history, *([archive] if archive else [])]:
        resolved = Path(path).resolve()
        if resolved not in seen and resolved.is_file():
            seen.add(resolved)
            opponents.append(resolved)

    # First round or empty pool: 100% bots; later rounds: 50% bots + 50% History/Archive.
    jobs = []
    pairs = matches // 2
    bot_pairs = pairs if not opponents else pairs // 2
    self_pairs = pairs - bot_pairs

    jobs.extend(bot_scenarios(bot_pairs))

    if self_pairs:
        counts = {}
        for pair in range(self_pairs):
            opp = opponents[(pair + iteration) % len(opponents)]
            items = bool(pair % 2)
            key = (opp, items)
            counts[key] = counts.get(key, 0) + 1
        for index, ((opp, items), count) in enumerate(counts.items()):
            label = "items" if items else "classic"
            jobs.append((Scenario(f"self-{index}-{label}", items=items, difficulty=2, seconds=TEST_SECONDS, opponent=opp), count * 2))
    return jobs


def rollout_temperature(iteration, iterations):
    progress = (iteration - 1) / max(1, iterations - 1)
    return TEMPERATURE_START + (TEMPERATURE_END - TEMPERATURE_START) * progress


def collect_rollouts(args, folder, model, history, iteration, temperature):
    assignments = build_jobs(args.matches, history, args.archive, iteration)
    jobs = [(scenario, count, index) for index, (scenario, count) in enumerate(assignments)]
    board = args.board
    if board:
        board.open(f"第 {iteration}/{args.iterations} 轮对局采样", [
            (
                f"job-{index}",
                scenario.name,
                f"{condition_name(scenario)}，{'有道具' if scenario.items else '经典'}",
                count,
            )
            for scenario, count, index in jobs
        ])

    def task(entry):
        scenario, count, index = entry
        dest = folder / scenario.name
        on_progress = Tally(board, f"job-{index}", scenario.name) if board else None
        rollout(
            args, dest, scenario, "ppo", args.seed + iteration * 10_000 + index * 1_000,
            count, model, goal=1, pairs=True, temperature=temperature, on_progress=on_progress,
            on_retry=board.log if board else None,
        )
        return dest.with_suffix(".bin")

    try:
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            bin_paths = list(pool.map(task, jobs))
    finally:
        if board:
            board.close()
    return load_samples(bin_paths)


def collect_imitation(args, folder, mode, model, count, title, seed_offset, temperature=1.0):
    """Collect demonstration or DAgger decisions with the bot ladder as opponents."""
    jobs = bot_scenarios(count // 2)
    board = args.board
    if board:
        board.open(title, [
            (
                f"job-{index}",
                scenario.name,
                f"{condition_name(scenario)}，{'有道具' if scenario.items else '经典'}",
                total,
            )
            for index, (scenario, total) in enumerate(jobs)
        ])

    def task(entry):
        index, (scenario, total) = entry
        dest = folder / scenario.name
        on_progress = Tally(board, f"job-{index}", scenario.name) if board else None
        rollout(
            args, dest, scenario, mode, args.seed + seed_offset + index * 1_000,
            total, model, goal=1, pairs=True, temperature=temperature, on_progress=on_progress,
            on_retry=board.log if board else None,
        )
        return dest.with_suffix(".bin")

    try:
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            paths = list(pool.map(task, enumerate(jobs)))
    finally:
        if board:
            board.close()
    return load_samples(paths)


def evaluate_candidate(args, folder, model, iteration, title=None):
    scenarios = [
        Scenario("hard-classic", items=False, difficulty=2, seconds=TEST_SECONDS),
        Scenario("hard-items", items=True, difficulty=2, seconds=TEST_SECONDS),
    ]
    if args.archive:
        scenarios.extend([
            Scenario("archive-classic", items=False, difficulty=2, seconds=TEST_SECONDS, opponent=args.archive),
            Scenario("archive-items", items=True, difficulty=2, seconds=TEST_SECONDS, opponent=args.archive),
        ])
    report = evaluate(
        args, folder, model, scenarios, SELECTION_PAIRS,
        seed=5_000_000 + iteration * 100, goal=3, title=title or f"第 {iteration} 轮实测",
    )
    hard_wins = report["hard-classic"]["wins"] + report["hard-items"]["wins"]
    hard_total = report["hard-classic"]["matches"] + report["hard-items"]["matches"]
    hard_draws = report["hard-classic"]["draws"] + report["hard-items"]["draws"]
    hard_rate = hard_wins / max(1, hard_total)
    if args.archive:
        arch_wins = report["archive-classic"]["wins"] + report["archive-items"]["wins"]
        arch_total = report["archive-classic"]["matches"] + report["archive-items"]["matches"]
        arch_rate = arch_wins / max(1, arch_total)
        score = (round(arch_rate, 4), round(hard_rate, 4), -hard_draws)
    else:
        score = (round(hard_rate, 4), -hard_draws)
    return report, score


def save_checkpoint(path, model, optimizer, iteration, best_score, selected, history, rng):
    torch.save({
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "iteration": iteration,
        "best_score": list(best_score),
        "selected": str(selected.relative_to(path.parents[3])),
        "history": [str(item.relative_to(path.parents[3])) for item in history],
        "rng": rng,
    }, path)


def train(args, parser):
    work = args.run / "candidate" / "work"
    work.mkdir(parents=True, exist_ok=True)
    record_run(
        args,
        "tankdriver.tasks.train",
        inputs={
            key: file_reference(value)
            for key, value in {"init": args.init, "resume": args.resume, "archive": args.archive}.items()
            if value is not None
        },
        settings={
            "optimizer": "Adam",
            "learning_rate": LEARNING_RATE,
            "critic_warmup_epochs": CRITIC_WARMUP_EPOCHS,
            "critic_warmup_rate": CRITIC_WARMUP_RATE,
            "temperature_start": TEMPERATURE_START,
            "temperature_end": TEMPERATURE_END,
            "dagger_temperature": DAGGER_TEMPERATURE,
            "history_pool_size": MAX_HISTORY,
            "match_seconds": TEST_SECONDS,
            "training_difficulties": list(BOT_LEVELS),
            "selection_difficulty": 2,
            "imitation_epochs": list(IMITATION_EPOCHS),
            "reward": {
                "win": 1.0,
                "loss": -1.0,
                "draw": -1.0,
            },
        },
    )

    model = Driver()
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    start = 1
    history = []
    selected = work / "init.onnx"
    best_score = (-1.0, -1.0, -999) if args.archive else (-1.0, -999)

    if args.resume:
        state = torch.load(args.resume, weights_only=True)
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        torch.set_rng_state(state["rng"])
        start = state["iteration"] + 1
        selected = args.run / state["selected"]
        history = [args.run / path for path in state["history"]]
        best_score = tuple(state["best_score"])
    else:
        if args.init:
            try:
                model.load_state_dict(torch.load(args.init, weights_only=True))
            except RuntimeError as error:
                parser.error(f"Checkpoint is incompatible with Driver: {error}")
            export(model, selected)
            shutil.copyfile(args.init, work / "init.pt")
            history.append(selected)
        else:
            demonstrations = collect_imitation(
                args, work / "demonstrations", "demo", "", args.matches, "采集示范对局", 500_000,
            )
            imitate(model, demonstrations, IMITATION_EPOCHS[0], args.board)
            warm = work / "warm.onnx"
            export(model, warm)
            corrections = collect_imitation(
                args, work / "dagger", "dagger", warm, args.matches, "采集纠偏对局", 600_000,
                temperature=DAGGER_TEMPERATURE,
            )
            imitate(
                model,
                tuple(torch.cat([demo, correction]) for demo, correction in zip(demonstrations, corrections)),
                IMITATION_EPOCHS[1],
                args.board,
            )
            export(model, warm)
            selected = warm
            history.append(warm)
            torch.save(model.state_dict(), work / "warm.pt")
            _, best_score = evaluate_candidate(args, work / "selection-warm", warm, 0, title="热身模型实测")

    for iteration in range(start, args.iterations + 1):
        started = monotonic()
        print(f"\n── 第 {iteration}/{args.iterations} 轮训练 ──", flush=True)
        folder = work / f"iter-{iteration:03d}"
        folder.mkdir(parents=True, exist_ok=True)
        rollout_policy = folder / "policy.onnx"
        export(model, rollout_policy)

        temperature = rollout_temperature(iteration, args.iterations)
        data = collect_rollouts(
            args, folder / "rollouts", rollout_policy, history, iteration, temperature,
        )
        progress = (iteration - 1) / max(1, args.iterations - 1)
        entropy_weight = PPO.entropy_start + (PPO.entropy_end - PPO.entropy_start) * progress
        if iteration == 1:
            warmup_critic(model, data)
        ppo_metrics = ppo(
            model, optimizer, data, args.board,
            entropy_weight=entropy_weight, temperature=temperature,
        )
        record_ppo(folder, ppo_metrics, args.matches)

        candidate = folder / "driver.onnx"
        candidate_weights = folder / "driver.pt"
        export(model, candidate)
        torch.save(model.state_dict(), candidate_weights)

        if iteration % 2 == 0 or iteration == args.iterations:
            _, score = evaluate_candidate(args, folder / "eval", candidate, iteration)
            if score >= best_score:
                best_score = score
                selected = candidate
                print(f"  新最佳模型  score={best_score}", flush=True)

        history.append(candidate)
        history = history[-MAX_HISTORY:]
        save_checkpoint(
            folder / "resume.pt", model, optimizer, iteration, best_score,
            selected, history, torch.get_rng_state(),
        )
        print(f"  本轮总耗时 {monotonic() - started:.1f} 秒", flush=True)

    if not selected.is_file():
        selected = work / f"iter-{args.iterations:03d}" / "driver.onnx"
    save_selected(
        args.run, selected, selected.with_suffix(".pt"), "Driver",
        (work / f"iter-{iteration:03d}" for iteration in range(1, args.iterations + 1)),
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
        description="直接在真实规则对局上训练、评估或复测 Tank Trouble 坦克 AI。",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "常用示例:\n"
            "  uv run --locked python -m tankdriver.tasks.train --choose\n"
            "  uv run --locked python -m tankdriver.tasks.train --preset quick --run runs/smoke\n"
            "  uv run --locked python -m tankdriver.tasks.train --benchmark runs/v0.3.0/candidate/driver.onnx "
            "--baseline models/v0.2.0/driver.onnx --run runs/v0.3.0\n"
        ),
    )
    parser.add_argument("--game", type=Path, default=default_game(), help="Tank-Trouble 游戏源码目录")
    parser.add_argument("--godot", default=default_godot(), help="Godot .NET 控制台可执行文件路径")
    parser.add_argument("--run", type=Path, help="输出与日志目录（默认 runs/pilot）")
    add_budget(parser, default=None)
    parser.add_argument("--iterations", type=int, help="覆盖训练轮数")
    parser.add_argument("--archive", type=Path, help="训练期保留在历史池并对标的基线 ONNX")
    parser.add_argument("--baseline", type=Path, help="正式复测对比的上一代冠军 ONNX（需配合 --benchmark）")
    parser.add_argument("--workers", type=int, default=default_workers(), help="并行采样进程数")
    parser.add_argument("--timeout", type=int, default=1800, help="单次采样进程超时秒数")
    parser.add_argument("--seed", type=int, default=731, help="随机种子")
    evaluation = parser.add_mutually_exclusive_group()
    evaluation.add_argument("--benchmark", type=Path, help="对指定 ONNX 运行正式复测")
    evaluation.add_argument("--eval-only", type=Path, help="对指定 ONNX 运行快速诊断对局")
    parser.add_argument("--players", choices=(2,), type=int, default=2, help="快速诊断上阵车数")
    parser.add_argument("--pairs", type=int, default=16, help="快速诊断每模式地图对数")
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

    explicit_task = any((args.preset, args.resume, args.eval_only, args.benchmark, args.init))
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

    if min(args.workers, args.timeout, args.pairs) <= 0:
        parser.error("Workers, timeout and pairs must be positive")
    for path in (args.init, args.resume, args.archive, args.eval_only):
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
