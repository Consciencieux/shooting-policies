from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
import json
from pathlib import Path
import shutil
import subprocess
import sys
import warnings

import numpy as np
import torch

from policy import RECORD, export


@dataclass(frozen=True)
class Scenario:
    name: str
    rival: str
    items: bool = False
    drill: str = "match"
    seconds: int = 38
    opponent: Path | None = None
    trial: str = "policy"


DODGE = Scenario("dodge", "idle", drill="dodge", seconds=1)
COMBAT = (
    Scenario("guard", "guard"),
    Scenario("watcher", "watcher"),
    Scenario("hard", "hard"),
    Scenario("coach", "coach"),
    replace(DODGE, name="dodge-single", trial="single"),
    DODGE,
)
ITEMS = (
    Scenario("items-guard", "guard", True),
    Scenario("items-hard", "hard", True),
    Scenario("burst-pick", "guard", True, "burst-pick", 12),
    Scenario("burst-fire", "watcher", True, "burst-fire", 10),
)


def prepare_game(godot, source, staged, logs, *, training):
    ignore = shutil.ignore_patterns(
        ".git", ".godot", "dist", ".workbuddy", "bin", "obj", ".DS_Store"
    )
    shutil.copytree(source, staged, ignore=ignore)
    if training:
        for file in (Path(__file__).parent / "godot").iterdir():
            shutil.copy2(file, staged / "training" / file.name)
        controller = staged / "src" / "MatchController.cs"
        text = controller.read_text(encoding="utf-8")
        hook = "if(Shots[i].Tick(dt,t=>{"
        if text.count(hook) != 1:
            raise RuntimeError(
                "The game projectile loop is missing the supported rollout hook"
            )
        controller.write_text(
            text.replace(
                hook, hook + "\n                    RecordPracticeHit(t,Shots[i]);"
            ),
            encoding="utf-8",
        )
    for name, cmd in (
        (
            "build",
            [
                "dotnet",
                "build",
                "TankGame.csproj",
                "--disable-build-servers",
                "-p:NuGetAudit=false",
            ],
        ),
        ("import", [godot, "--headless", "--editor", "--import"]),
    ):
        with (logs / f"{name}.log").open("w") as log:
            proc = subprocess.run(cmd, cwd=staged, stdout=log, stderr=subprocess.STDOUT)
            if proc.returncode:
                raise RuntimeError(f"{name} 失败，请查看 {log.name}")


def rollout(args, dest, scenario, mode, seed, count, model=None, pairs=False):
    dest.parent.mkdir(parents=True, exist_ok=True)
    job = dict(
        Output=str(dest),
        Mode=mode,
        Model=str(model or ""),
        Opponent=str(scenario.opponent or ""),
        Rival=scenario.rival,
        Drill=scenario.drill,
        Seed=seed,
        Matches=count,
        Goal=1,
        Seconds=scenario.seconds,
        Items=scenario.items,
        Pair=pairs,
        MaxRounds=1,
        Trial=scenario.trial,
    )
    return execute(args, dest, job)


def execute(args, dest, job):
    config = dest.with_suffix(".job")
    config.write_text(json.dumps(job))
    count, seed, pairs, mode = job["Matches"], job["Seed"], job["Pair"], job["Mode"]
    scene = "Rollouts" if mode == "eval" else "CurriculumRollouts"
    command = [
        args.godot,
        "--headless",
        "--fixed-fps",
        "60",
        "--path",
        str(args.staged),
        "--log-file",
        str(dest.with_suffix(".engine.log")),
        f"res://training/{scene}.tscn",
        "--",
        str(config),
    ]

    with dest.with_suffix(".log").open("w") as log:
        proc = subprocess.run(
            command, stdout=log, stderr=subprocess.STDOUT, timeout=args.timeout
        )
    dest.with_suffix(".exit").write_text(str(proc.returncode))
    if proc.returncode not in (0, 0xC000001D, 0xC0000005):
        raise RuntimeError(f"Godot exited {proc.returncode}, see {dest}.log")
    rows = json.loads(dest.with_suffix(".json").read_text())
    expected = [(seed + (i // 2 if pairs else i), i % 2) for i in range(count)]
    if [(r["seed"], r["seat"]) for r in rows] != expected:
        raise RuntimeError(f"Incomplete or unexpected results: {dest}")
    if any(
        r["result"] != (int(r["wins"] == job["Goal"]) - int(r["losses"] == job["Goal"]))
        or not 1 <= r["wins"] + r["losses"] + r["draws"] <= job["MaxRounds"]
        for r in rows
    ):
        raise RuntimeError(f"Inconsistent scores: {dest}")
    if mode != "eval":
        path = dest.with_suffix(".bin")
        if not path.stat().st_size or path.stat().st_size % RECORD.itemsize:
            raise RuntimeError(f"Truncated samples: {path}")
        records = np.memmap(path, dtype=RECORD, mode="r")
        if records["end"][-1] != 1 or records["end"].sum() != count:
            raise RuntimeError(f"Incomplete episodes: {path}")
    if proc.returncode:
        warnings.warn(f"{dest}: Godot exited {proc.returncode} with complete output")
    return rows


def sample(args, folder, scenarios, mode, seed, count, model=None):
    def task(entry):
        index, scenario = entry
        output = folder / scenario.name
        rows = rollout(args, output, scenario, mode, seed + index * count, count, model)
        if scenario.drill == "dodge":
            passed = sum(r["drillPassed"] for r in rows)
            result = f"{passed}/{count} 存活"
        else:
            wins = sum(r["result"] == 1 for r in rows)
            result = f"{wins}/{count} 胜"
        return output.with_suffix(".bin"), result

    with ThreadPoolExecutor(args.workers) as pool:
        files = []
        for file, result in pool.map(task, enumerate(scenarios)):
            files.append(file)
            print(
                f"  {folder.name}  {len(files)}/{len(scenarios)}  {file.stem}  {result}",
                file=sys.stderr,
                flush=True,
            )
    return tensors([np.fromfile(file, dtype=RECORD) for file in files])


def tensors(samples):
    records = np.concatenate(samples)
    return tuple(
        torch.from_numpy(records[key].copy())
        for key in ("board", "action", "reward", "end")
    )


def burst_comparisons(args, folder):
    opening_samples = []
    report = {}
    for scenario, choices in (
        (ITEMS[2], ("take", "pass")),
        (ITEMS[3], ("now", "wait")),
    ):

        def trial(choice):
            path = folder / f"{scenario.name}-{choice}"
            rows = rollout(
                args,
                path,
                replace(scenario, trial=choice),
                "demo",
                args.seed + 360_000,
                args.items,
                pairs=True,
            )
            records = np.fromfile(path.with_suffix(".bin"), dtype=RECORD)
            rounds = np.split(records, np.flatnonzero(records["end"])[:-1] + 1)
            if len(rounds) != len(rows):
                raise RuntimeError(f"Incomplete scatter comparison: {path}")
            return rows, rounds

        with ThreadPoolExecutor(min(2, args.workers)) as pool:
            a, b = pool.map(trial, choices)
        betters = [0, 0]
        for ar, br, ad, bd in zip(a[0], b[0], a[1], b[1]):
            if (ar["seed"], ar["seat"]) != (br["seed"], br["seat"]):
                raise RuntimeError("Scatter trial pair has mismatched starts")
            if not ar["drillRounds"] or (
                scenario.drill == "burst-pick" and not ar["offered"]
            ):
                continue
            if ar["result"] == br["result"]:
                continue
            winner = int(br["result"] > ar["result"])
            betters[winner] += 1
            opening_samples.append((ad, bd)[winner][:24])
        report[scenario.name] = {
            choice: {"better": betters[i], **stats(trial_run[0])}
            for i, (choice, trial_run) in enumerate(zip(choices, (a, b)))
        }
    (folder / "summary.json").write_text(json.dumps(report, indent=2))
    print(
        f"  散射对照保留了 {len(opening_samples)} 组样本", file=sys.stderr, flush=True
    )
    return tensors(opening_samples) if opening_samples else None


def stats(rows):
    return {
        "matches": len(rows),
        "wins": sum(row["result"] == 1 for row in rows),
        "losses": sum(row["result"] == -1 for row in rows),
        "draws": sum(row["result"] == 0 for row in rows),
        "rounds": [sum(row[k] for row in rows) for k in ("wins", "losses", "draws")],
        "pickups": np.sum([r["pickups"] for r in rows], axis=0).tolist(),
        "uses": np.sum([r["uses"] for r in rows], axis=0).tolist(),
        "offered": sum(r["offered"] for r in rows),
        "burst_fire_before_250ms": sum(0 <= r["firstBurstTick"] < 15 for r in rows),
        **{
            k: sum(r[k] for r in rows)
            for k in (
                "selfHits",
                "burstHits",
                "burstSelfHits",
                "sideHits",
                "sideSelfHits",
                "drillRounds",
                "drillPassed",
            )
        },
    }


def save_candidate(model, folder, sample):
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "driver.onnx"
    export(model, path, sample)
    torch.save(model.state_dict(), folder / "driver.pt")
    return path


def history_opponents(history):
    return tuple(
        Scenario(f"past-{index}", "policy", opponent=path)
        for index, path in enumerate(history[-2:])
    )
