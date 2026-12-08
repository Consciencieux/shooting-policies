"""Run paired two-seat experiments in a staged copy of the game."""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import json
from pathlib import Path
import shutil
import signal
import subprocess

import numpy as np

from tankdriver.experiment import TEST_GOAL, TEST_MAX_ROUNDS
from tankdriver.paths import GODOT
from tankdriver.policy import RECORD


@dataclass(frozen=True)
class Scenario:
    name: str
    rival: str
    items: bool = False
    drill: str = "match"
    seconds: int = 38
    opponent: Path | None = None
    trial: str = "policy"
    self_return_penalty: int = 0


def prepare_game(godot, source, staged, logs):
    ignore = shutil.ignore_patterns(".git", ".godot", "dist", ".workbuddy", "bin", "obj", ".DS_Store")
    shutil.copytree(source, staged, ignore=ignore)
    for file in GODOT.iterdir():
        shutil.copy2(file, staged / "training" / file.name)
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
    projectile.write_text(text.replace(bounce, bounce+"\n            PracticeBounces++;"),encoding="utf-8")
    for name, cmd in (("build", ["dotnet", "build", "TankGame.csproj", "--disable-build-servers", "-p:NuGetAudit=false"]),
                      ("import", [godot, "--headless", "--editor", "--import"])):
        with (logs / f"{name}.log").open("w") as log:
            subprocess.run(cmd, cwd=staged, stdout=log, stderr=subprocess.STDOUT, check=True)


def rollout(args, dest, scenario, mode, seed, count, model=None, goal=1, pairs=False, max_rounds=None):
    dest.parent.mkdir(parents=True, exist_ok=True)
    job = dict(Output=str(dest), Mode=mode, Model=str(model or ""), Opponent=str(scenario.opponent or ""),
               Rival=scenario.rival, Drill=scenario.drill, Seed=seed, Matches=count, Goal=goal,
               Seconds=scenario.seconds, Items=scenario.items, Pair=pairs,
               MaxRounds=max_rounds if max_rounds else (1 if goal == 1 else TEST_MAX_ROUNDS), Trial=scenario.trial,
               SelfReturnPenalty=scenario.self_return_penalty)
    config = dest.with_suffix(".job")
    config.write_text(json.dumps(job))
    command = [args.godot, "--headless", "--fixed-fps", "60", "--path", str(args.staged),
               "--log-file", str(dest.with_suffix(".engine.log")), "res://training/CurriculumRollouts.tscn", "--", str(config)]
    output=dest.with_suffix(".json")
    samples=dest.with_suffix(".bin")
    for attempt in range(3):
        for file in (output,samples,dest.with_suffix(".progress")):
            file.unlink(missing_ok=True)
        try:
            with dest.with_suffix(".log").open("w" if not attempt else "a") as log:
                subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=True, timeout=args.timeout)
            return completed_rollout(output,samples,mode,job)
        except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as error:
            if getattr(error,"returncode",None)==-signal.SIGABRT or isinstance(error,subprocess.TimeoutExpired):
                try:
                    rows=completed_rollout(output,samples,mode,job)
                except (OSError,ValueError):
                    pass
                else:
                    print(f"{dest.name}: 已核对完整结果，保留 Godot 退出异常前写完的数据",flush=True)
                    return rows
            if attempt==2:
                raise
            print(f"{dest.name}: Godot 未完成采样，重试 {attempt+1}/2",flush=True)
    raise RuntimeError(f"{dest}: Godot 未完成采样")


def completed_rollout(output,samples,mode,job):
    rows=json.loads(output.read_text())
    if len(rows)!=job["Matches"] or any(
        row.get("seed")!=job["Seed"]+(i//2 if job["Pair"] else i) or row.get("seat")!=i%2
        for i,row in enumerate(rows)
    ):
        raise ValueError(f"{output}: incomplete or mismatched matches")
    if mode!="eval":
        size=samples.stat().st_size
        if size==0 or size%RECORD.itemsize:
            raise ValueError(f"{samples}: incomplete sample records")
        records=np.memmap(samples,dtype=RECORD,mode="r")
        expected=sum(row["wins"]+row["losses"]+row["draws"] for row in rows)
        if records["end"][-1]!=1 or np.count_nonzero(records["end"])!=expected:
            raise ValueError(f"{samples}: incomplete round endings")
    return rows


def stats(rows):
    wins = sum(row["result"] == 1 for row in rows)
    rounds = [sum(row[key] for row in rows) for key in ("wins", "losses", "draws")]
    self_hits = sum(row["selfHits"] for row in rows)
    return {
        "matches": len(rows), "wins": wins, "win_rate": wins / len(rows),
        "self_hits_per_100": 100 * self_hits / sum(rounds),
        "losses": sum(row["result"] == -1 for row in rows), "draws": sum(row["result"] == 0 for row in rows),
        "rounds": rounds,
        "pickups": np.sum([r["pickups"] for r in rows], axis=0).tolist(),
        "uses": np.sum([r["uses"] for r in rows], axis=0).tolist(),
        "offered": sum(r["offered"] for r in rows),
        "burst_fire_before_250ms": sum(0<=r["firstBurstTick"]<15 for r in rows),
        **{k: sum(r[k] for r in rows) for k in ("selfHits", "burstHits", "burstSelfHits", "sideHits",
                                               "sideSelfHits", "drillRounds", "drillPassed")},
        **{k:sum(r[k] for r in rows) for k in ("muzzleSelfHits","reflectedSelfHits","reflectedEliminations")},
    }


def evaluate(args, folder, model, scenarios, pairs, seed, goal=TEST_GOAL):
    jobs = [(scenario, start) for scenario in scenarios for start in range(0, pairs, 4)]
    def task(job):
        scenario, start = job
        rows = rollout(args, folder / f"{scenario.name}-{start}", scenario, "eval", seed+start,
                       2 * min(4, pairs-start), model, goal=1 if scenario.drill != "match" else goal, pairs=True)
        return scenario.name, rows
    rows = {scenario.name: [] for scenario in scenarios}
    with ThreadPoolExecutor(args.workers) as pool:
        for name, batch in pool.map(task, jobs):
            rows[name].extend(batch)
    summary = {name: stats(batch) for name, batch in rows.items()}
    (folder / "summary.json").write_text(json.dumps(summary, indent=2))
    print(folder.name, summary, flush=True)
    return summary
