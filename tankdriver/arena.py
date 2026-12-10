"""Stage the game and run paired training or evaluation rollouts."""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import json
from pathlib import Path
import shutil
import signal
import subprocess
import tempfile

import numpy as np

from tankdriver.experiment import TEST_GOAL, TEST_MAX_ROUNDS
from tankdriver.paths import GODOT
from tankdriver.policy import RECORD
from tankdriver.progress import Tally, run_process


@dataclass(frozen=True)
class Scenario:
    name: str
    rival: str
    items: bool = False
    drill: str = "match"
    seconds: int = 38
    opponent: Path | None = None


def prepare_game(godot, source, staged, logs, on_step=None):
    def ignore(_directory, names):
        excluded = {".git", ".godot", "dist", ".workbuddy", "bin", "obj", "models", "runs", "baselines"}
        return {
            name for name in names
            if name in excluded or Path(name).suffix.lower() in {".onnx", ".pt"}
        }

    shutil.copytree(source, staged, ignore=ignore)
    training = staged / "training"
    training.mkdir(exist_ok=True)
    for file in GODOT.iterdir():
        if file.suffix in {".cs", ".tscn"}:
            shutil.copy2(file, training / file.name)
    if on_step:
        on_step("copy")
    controller = staged / "src" / "MatchController.cs"
    text = controller.read_text(encoding="utf-8")
    hook = "if(Shots[i].Tick(dt,t=>{"
    if text.count(hook) != 1:
        raise RuntimeError("The game projectile loop is missing the supported rollout hook")
    controller.write_text(text.replace(hook, hook + "\n                    RecordPracticeHit(t,Shots[i]);"),
                          encoding="utf-8")
    projectile = staged / "src" / "Projectile.cs"
    text = projectile.read_text(encoding="utf-8")
    bounce = "Direction=Direction.Bounce(normal).Normalized();"
    if text.count(bounce) != 1:
        raise RuntimeError("The game projectile loop is missing the bounce counter hook")
    projectile.write_text(text.replace(bounce, bounce + "\n            PracticeBounces++;"), encoding="utf-8")
    logs.mkdir(parents=True, exist_ok=True)
    for name, command in (
        ("build", ["dotnet", "build", "TankGame.csproj", "--disable-build-servers", "-p:NuGetAudit=false"]),
        ("import", [godot, "--headless", "--editor", "--import"]),
    ):
        with (logs / f"{name}.log").open("w") as log:
            subprocess.run(command, cwd=staged, stdout=log, stderr=subprocess.STDOUT, check=True)
        if on_step:
            on_step(name)


def completed_rollout(output, samples, mode, job):
    rows = json.loads(output.read_text())
    if len(rows) != job["Matches"] or any(
        row.get("seed") != job["Seed"] + (index // 2 if job["Pair"] else index)
        or row.get("seat") != index % 2
        for index, row in enumerate(rows)
    ):
        raise ValueError(f"{output}: incomplete or mismatched matches")
    if mode != "eval":
        size = samples.stat().st_size
        if size == 0 or size % RECORD.itemsize:
            raise ValueError(f"{samples}: incomplete sample records")
        records = np.memmap(samples, dtype=RECORD, mode="r")
        expected = sum(row["wins"] + row["losses"] + row["draws"] for row in rows)
        if records["end"][-1] != 1 or np.count_nonzero(records["end"]) != expected:
            raise ValueError(f"{samples}: incomplete round endings")
    return rows


def rollout(args, dest, scenario, mode, seed, count, model=None, goal=1, pairs=False,
            max_rounds=None, on_progress=None, on_retry=None):
    dest.parent.mkdir(parents=True, exist_ok=True)
    job = dict(
        Output=str(dest), Mode=mode, Model=str(model or ""), Opponent=str(scenario.opponent or ""),
        Rival=scenario.rival, Drill=scenario.drill, Seed=seed, Matches=count, Goal=goal,
        Seconds=scenario.seconds, Items=scenario.items, Pair=pairs,
        MaxRounds=max_rounds if max_rounds is not None else (1 if goal == 1 else TEST_MAX_ROUNDS),
    )
    config = dest.with_suffix(".job")
    config.write_text(json.dumps(job))
    command = [
        args.godot, "--headless", "--fixed-fps", "60", "--path", str(args.staged),
        "--log-file", str(dest.with_suffix(".engine.log")),
        "res://training/CurriculumRollouts.tscn", "--", str(config),
    ]
    output, samples = dest.with_suffix(".json"), dest.with_suffix(".bin")
    progress_path = dest.with_suffix(".progress")
    for attempt in range(3):
        output.unlink(missing_ok=True)
        samples.unlink(missing_ok=True)
        try:
            run_process(command, dest.with_suffix(".log"), args.timeout,
                        progress_path=progress_path, on_progress=on_progress, append=attempt > 0)
            return completed_rollout(output, samples, mode, job)
        except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as error:
            if getattr(error, "returncode", None) in (-signal.SIGABRT, 3221225501, -1073741819) or isinstance(error, subprocess.TimeoutExpired):
                try:
                    return completed_rollout(output, samples, mode, job)
                except (OSError, ValueError):
                    pass
            if attempt == 2:
                raise
            message = f"{dest.name}: Godot 未完成采样，重试 {attempt + 1}/2"
            if on_retry:
                on_retry(message)
            else:
                print(message, flush=True)
    raise RuntimeError(f"{dest}: Godot 未完成采样")


def stats(rows):
    wins = sum(row["result"] == 1 for row in rows)
    rounds = [sum(row.get(key, 0) for row in rows) for key in ("wins", "losses", "draws")]
    total_rounds = sum(rounds)
    self_hits = sum(row.get("selfHits", 0) for row in rows)
    return {
        "matches": len(rows), "wins": wins, "win_rate": wins / len(rows),
        "losses": sum(row["result"] == -1 for row in rows),
        "draws": sum(row["result"] == 0 for row in rows),
        "rounds": rounds,
        "self_hits_per_100": 100 * self_hits / max(1, total_rounds),
        "pickups": np.sum([row.get("pickups", [0] * 5) for row in rows], axis=0).tolist(),
        "uses": np.sum([row.get("uses", [0] * 5) for row in rows], axis=0).tolist(),
        "selfHits": self_hits,
        "muzzleSelfHits": sum(row.get("muzzleSelfHits", 0) for row in rows),
        "reflectedSelfHits": sum(row.get("reflectedSelfHits", 0) for row in rows),
        "reflectedEliminations": sum(row.get("reflectedEliminations", 0) for row in rows),
        "drillRounds": sum(row.get("drillRounds", 0) for row in rows),
        "drillPassed": sum(row.get("drillPassed", 0) for row in rows),
    }


def evaluate(args, folder, model, scenarios, pairs, seed, goal=TEST_GOAL, title="效果测试"):
    folder.mkdir(parents=True, exist_ok=True)
    jobs = [
        (scenario, start, min(4, pairs - start))
        for scenario in scenarios for start in range(0, pairs, 4)
    ]
    board = getattr(args, "board", None)
    if board:
        board.open(title, [
            (scenario.name, scenario.name, f"{scenario.rival}，{'有道具' if scenario.items else '经典'}"
             if scenario.drill == "match" else f"躲弹练习 ({scenario.drill})", pairs * 2)
            for scenario in scenarios
        ])

    def task(entry):
        scenario, start, batch_pairs = entry
        dest = folder / f"{scenario.name}-{start}"
        on_progress = Tally(board, scenario.name, scenario.name) if board else None
        rows = rollout(
            args, dest, scenario, "eval", seed + start, batch_pairs * 2, model,
            goal=1 if scenario.drill != "match" else goal, pairs=True,
            on_progress=on_progress, on_retry=board.log if board else None,
        )
        return scenario.name, rows

    rows = {scenario.name: [] for scenario in scenarios}
    try:
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            for name, batch in pool.map(task, jobs):
                rows[name].extend(batch)
    finally:
        if board:
            board.close()
    summary = {name: stats(batch) for name, batch in rows.items()}
    for name, batch in rows.items():
        paired = np.array([row["result"] == 1 for row in batch]).reshape(-1, 2).mean(axis=1)
        bootstrap = np.random.default_rng(42).choice(paired, (5000, pairs)).mean(axis=1)
        summary[name]["paired95"] = np.quantile(bootstrap, [.025, .975]).tolist()
    (folder / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    parts = [f"{name} {summary[name]['wins']}/{summary[name]['matches']}" for name in rows]
    print(f"  {title}  {'，'.join(parts)}", flush=True)
    return summary


def evaluate_builtin(args, model, pairs, folder, players=2):
    folder.mkdir(parents=True, exist_ok=True)
    board = getattr(args, "board", None)
    modes = (("classic", False), ("items", True))
    jobs = [(name, items, start, min(args.pairs_per_job, pairs - start))
            for name, items in modes for start in range(0, pairs, args.pairs_per_job)]
    if board:
        board.open("测试现有模型", [
            (name, name, f"{players} 台车，{'有道具' if items else '经典'}", pairs * 2)
            for name, items in modes
        ])

    def task(entry):
        name, items, start, batch_pairs = entry
        dest = folder / f"{name}-{start}"
        dest.parent.mkdir(parents=True, exist_ok=True)
        job = dict(
            Mode="eval", Output=str(dest), Model=str(model), Opponent="",
            Seed=7_000_000 + start, Matches=batch_pairs * 2, Size=-1, Players=players,
            Goal=5, Difficulty=2, Items=items, Swap=False, Pair=True, MaxRounds=100,
            HideItems=args.hide_items,
        )
        config = dest.with_suffix(".job")
        config.write_text(json.dumps(job))
        command = [
            args.godot, "--headless", "--fixed-fps", "60", "--path", str(args.staged),
            "--log-file", str(dest.with_suffix(".engine.log")),
            "res://training/Rollouts.tscn", "--", str(config),
        ]
        on_progress = Tally(board, name, name) if board else None
        run_process(command, dest.with_suffix(".log"), args.timeout,
                    progress_path=dest.with_suffix(".progress"), on_progress=on_progress)
        return name, json.loads(dest.with_suffix(".json").read_text())

    grouped = {name: [] for name, _ in modes}
    try:
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            for name, batch in pool.map(task, jobs):
                grouped[name].extend(batch)
    finally:
        if board:
            board.close()
    summary = {name: stats(batch) for name, batch in grouped.items()}
    (folder / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("  测试结果  " + "，".join(f"{name} {summary[name]['wins']}/{summary[name]['matches']}"
                                  for name in summary), flush=True)
    return summary
