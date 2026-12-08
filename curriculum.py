"""Train combat and item decisions in a temporary copy of the real Godot game."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
import json
from pathlib import Path
import shutil
import signal
import subprocess
import tempfile

import numpy as np
import torch
import torch.nn.functional as F

from policy import RECORD, export
from tactics import CombinedDriver, TacticalDriver
from train import default_game, default_godot, ppo, publish

GUARD_RETEST_SEED = 8_807_000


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


COMBAT = (
    Scenario("guard", "guard"), Scenario("watcher", "watcher"),
    Scenario("hard", "hard"), Scenario("coach", "coach"),
    Scenario("dodge", "idle", drill="dodge", seconds=6),
    Scenario("dodge-hard", "idle", drill="dodge", seconds=6),
)
ITEMS = (
    Scenario("items-guard", "guard", True), Scenario("items-hard", "hard", True),
    Scenario("burst-pick", "guard", True, "burst-pick", 12),
    Scenario("burst-fire", "watcher", True, "burst-fire", 10),
)


def prepare_game(godot, source, staged, logs):
    ignore = shutil.ignore_patterns(".git", ".godot", "dist", ".workbuddy", "bin", "obj", ".DS_Store")
    shutil.copytree(source, staged, ignore=ignore)
    for file in (Path(__file__).parent / "godot").iterdir():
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
               MaxRounds=max_rounds if max_rounds else (1 if goal == 1 else 40), Trial=scenario.trial,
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


def sample(args, folder, scenarios, mode, seed, count, model=None):
    def task(entry):
        index, scenario = entry
        output = folder / scenario.name
        rows = rollout(args, output, scenario, mode, seed+index*count, count, model)
        print(f"{folder.name}/{scenario.name}: {stats(rows)}", flush=True)
        return output.with_suffix(".bin")

    with ThreadPoolExecutor(args.workers) as pool:
        files = list(pool.map(task, enumerate(scenarios)))
    return tensors([np.fromfile(file, dtype=RECORD) for file in files])


def tensors(samples):
    records = np.concatenate(samples)
    return tuple(torch.from_numpy(records[key].copy()) for key in ("board", "action", "reward", "end"))


def burst_comparisons(args, folder):
    opening_samples = []
    report = {}
    for scenario, choices in ((ITEMS[2], ("take", "pass")), (ITEMS[3], ("now", "wait"))):
        def trial(choice):
            path = folder / f"{scenario.name}-{choice}"
            rows = rollout(args, path, replace(scenario, trial=choice), "demo",
                           args.seed+360_000, args.matches, pairs=True)
            records = np.fromfile(path.with_suffix(".bin"), dtype=RECORD)
            rounds = np.split(records, np.flatnonzero(records["end"])[:-1]+1)
            if len(rounds)!=len(rows):
                raise RuntimeError(f"Incomplete scatter comparison: {path}")
            return rows, rounds

        with ThreadPoolExecutor(min(2,args.workers)) as pool:
            a, b = pool.map(trial, choices)
        betters = [0,0]
        for ar, br, ad, bd in zip(a[0],b[0],a[1],b[1]):
            if (ar["seed"],ar["seat"])!=(br["seed"],br["seat"]):
                raise RuntimeError("Scatter trial pair has mismatched starts")
            if not ar["drillRounds"] or (scenario.drill=="burst-pick" and not ar["offered"]):
                continue
            if ar["result"]==br["result"]:
                continue
            winner=int(br["result"]>ar["result"])
            betters[winner]+=1
            opening_samples.append((ad,bd)[winner][:24])
        report[scenario.name]={choice: {"better": betters[i], **stats(trial_run[0])}
                               for i,(choice,trial_run) in enumerate(zip(choices,(a,b)))}
    (folder/"summary.json").write_text(json.dumps(report,indent=2))
    print("散射对照", report, flush=True)
    return tensors(opening_samples) if opening_samples else None


def mix(*sets):
    return tuple(torch.cat(parts) for parts in zip(*sets))


def imitate(model, data, epochs):
    board, action, _, _ = data
    optimizer = torch.optim.AdamW(model.parameters(), lr=.0012)
    weights = torch.tensor([1.55 if i < 6 else 1. for i in range(18)])
    weights[1::2] *= 2.25
    for epoch in range(epochs):
        model.train()
        for index in torch.randperm(len(board)).split(512):
            output = model(board[index])
            loss = F.cross_entropy(output, action[index].long(), weight=weights)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        if (epoch+1) % 4 == 0 or epoch+1 == epochs:
            print(f"  imitation {epoch+1}/{epochs}: {len(board)} actions, loss={loss.item():.3f}", flush=True)


def stats(rows):
    return {
        "matches": len(rows), "wins": sum(row["result"] == 1 for row in rows),
        "losses": sum(row["result"] == -1 for row in rows), "draws": sum(row["result"] == 0 for row in rows),
        "rounds": [sum(row[k] for row in rows) for k in ("wins", "losses", "draws")],
        "pickups": np.sum([r["pickups"] for r in rows], axis=0).tolist(),
        "uses": np.sum([r["uses"] for r in rows], axis=0).tolist(),
        "offered": sum(r["offered"] for r in rows),
        "burst_fire_before_250ms": sum(0<=r["firstBurstTick"]<15 for r in rows),
        **{k: sum(r[k] for r in rows) for k in ("selfHits", "burstHits", "burstSelfHits", "sideHits",
                                               "sideSelfHits", "drillRounds", "drillPassed")},
        **{k:sum(r[k] for r in rows) for k in ("muzzleSelfHits","reflectedSelfHits","reflectedEliminations")},
    }


def evaluate(args, folder, model, scenarios, pairs, seed, goal=5):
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


def rate(summary, key):
    return summary[key]["wins"] / summary[key]["matches"]


def combat_score(rows):
    guard = rate(rows, "guard")
    watcher = rate(rows, "watcher")
    hard = rate(rows, "hard")
    dodge = rows["dodge"]["drillPassed"] / max(1, rows["dodge"]["drillRounds"])
    return .55*guard + .15*watcher + .15*hard + .15*dodge


def power_score(rows):
    scatter=rows["burst-fire"]
    side_self_hits=scatter["sideSelfHits"]/scatter["matches"]
    return (.40*rate(rows,"items-guard") + .30*rate(rows,"items-hard") +
            .15*rate(rows,"burst-fire") + .15*rate(rows,"burst-pick") - .06*side_self_hits)


def save_candidate(model, folder, sample):
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "driver.onnx"
    export(model, path, sample)
    torch.save(model.state_dict(), folder / "driver.pt")
    return path


def load(model, path):
    model.load_state_dict(torch.load(path.with_suffix(".pt"), weights_only=True))


def history_opponents(history):
    return tuple(Scenario(f"past-{index}", "policy", opponent=path)
                 for index, path in enumerate(history[-2:]))


def train(args):
    out = args.run
    model = TacticalDriver()
    optimizer = torch.optim.Adam(model.parameters(), lr=.00014)
    selection = tuple(replace(s, seconds=60) for s in COMBAT[:3]) + (COMBAT[4],)

    if args.resume_combat:
        source=args.resume_combat.resolve()
        load(model, source)
        combat_path=save_candidate(model,out/"combat-start",torch.zeros(699))
        anchor_files=sorted((source.parent.parent/"combat-demo").glob("*.bin"))
        combat_data=tensors([np.fromfile(path,dtype=RECORD) for path in anchor_files]) if anchor_files else None
    else:
        combat_path, combat_data=train_combat(args,model,optimizer,selection)

    train_items(args, model, combat_path, combat_data)


def train_combat(args,model,optimizer,selection):
    out=args.run
    print("阶段一  躲弹与反蹲守", flush=True)
    demos = sample(args, out/"combat-demo", COMBAT, "demo", args.seed, args.matches)
    imitate(model, demos, 24)
    warm = save_candidate(model, out/"combat-demo", demos[0][0])
    correction = sample(args, out/"combat-corrections", COMBAT, "dagger", args.seed+20_000, args.matches, warm)
    combat_data = mix(demos, correction)
    imitate(model, combat_data, 16)
    selected = save_candidate(model, out/"combat-corrections", combat_data[0][0])
    best = combat_score(evaluate(args, out/"combat-selection", selected, selection, 8, 4_200_000, goal=3))
    history = [selected]
    for i in range(args.combat_rounds):
        folder = out / f"combat-ppo-{i+1}"
        data = sample(args, folder, COMBAT[:4] + history_opponents(history), "ppo",
                      args.seed+40_000+10_000*i, args.matches, history[-1])
        ppo(model, optimizer, data)
        path = save_candidate(model, folder, data[0][0])
        history.append(path)
        score = combat_score(evaluate(args, folder/"selection", path, selection, 8, 4_200_000, goal=3))
        if score >= best:
            selected, best = path, score
    load(model, selected)
    print(f"阶段一选中 {selected}", flush=True)
    return selected, combat_data


def train_items(args, model, combat_path, combat_data):
    out=args.run
    print("阶段二  道具选择和散射专项", flush=True)
    item_demo = sample(args, out/"item-demo", ITEMS, "demo", args.seed+150_000, args.matches)
    item_correction = sample(args,out/"item-corrections",ITEMS,"dagger",args.seed+170_000,args.matches,combat_path)
    burst = burst_comparisons(args, out/"burst-comparisons")
    data=[item_demo,item_correction]
    if combat_data is not None:
        data.append(tuple(part[::2] for part in combat_data))
    if burst is not None:
        data.extend((burst,burst,burst,burst))
    powers = mix(*data)
    imitate(model,powers,14)
    first = save_candidate(model, out/"item-corrections", powers[0][0])
    history = [combat_path, first]
    optimizer = torch.optim.Adam(model.parameters(), lr=.00010)
    for i in range(args.item_rounds):
        folder = out / f"item-ppo-{i+1}"
        data = sample(args, folder, ITEMS + COMBAT[:3] + history_opponents(history), "ppo",
                      args.seed+190_000+10_000*i, args.matches, history[-1])
        ppo(model,optimizer,data)
        path = save_candidate(model,folder,data[0][0])
        history.append(path)
    selected=select_items(args,combat_path,history[1:])
    finish(args, combat_path, selected)


def combined_policy(combat_path,item_path):
    combat, items = TacticalDriver(), TacticalDriver()
    load(combat,combat_path)
    load(items,item_path)
    return CombinedDriver(combat,items)


def select_items(args,combat_path,candidates):
    selection = tuple(replace(s,seconds=60) for s in ITEMS[:2]) + ITEMS[2:]
    scores=[]
    for item_path in candidates:
        folder=args.run/"item-choice"/item_path.parent.name
        combined=save_candidate(combined_policy(combat_path,item_path),folder,torch.zeros(699))
        score=power_score(evaluate(args,folder/"selection",combined,selection,8,4_400_000,goal=3))
        scores.append(score)
    return candidates[max(range(len(scores)),key=scores.__getitem__)]


def finish(args, combat_path, item_path):
    out=args.run
    selected=save_candidate(combined_policy(combat_path,item_path),out/"combined",torch.zeros(699))
    retest(args, selected, out/"heldout", combat_path, item_path)
    publish(out,selected)
    name=(out/"published").read_text().strip()
    shutil.copyfile(selected.with_suffix(".pt"), Path(__file__).resolve().parent/"models"/name/"driver.pt")


def retest(args, model, folder, combat_path=None, item_path=None):
    benchmark = (replace(COMBAT[0], seconds=90), replace(ITEMS[0], seconds=90),
                 COMBAT[4], ITEMS[2], ITEMS[3])
    results = evaluate(args, folder, model, benchmark, args.pairs, GUARD_RETEST_SEED)
    if combat_path:
        stage_one = evaluate(args, folder/"combat-stage", combat_path, benchmark[:1]+benchmark[2:3],
                             args.pairs, GUARD_RETEST_SEED)
        report = {"seed_start": GUARD_RETEST_SEED, "seed_pairs": args.pairs, "selected": str(model.relative_to(args.run)),
                  "combat_checkpoint": str(combat_path.relative_to(args.run)), "combat_stage": stage_one,
                  "item_checkpoint": str(item_path.relative_to(args.run)),
                  "final": results, "scatter_comparison": json.loads((folder.parent/"burst-comparisons"/"summary.json").read_text()),
                  "power_order": ["none", "shield", "boost", "burst", "laser"]}
        if args.baseline:
            report["baseline"]=evaluate(args,folder/"baseline",args.baseline.resolve(),benchmark[:3],
                                         args.pairs,GUARD_RETEST_SEED)
        (folder/"summary.json").write_text(json.dumps(report, indent=2) + "\n")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--game", type=Path, default=default_game())
    parser.add_argument("--godot", default=default_godot())
    parser.add_argument("--run", type=Path, default=Path("runs/guard-and-items"))
    parser.add_argument("--matches", type=int, default=120)
    parser.add_argument("--pairs", type=int, default=24)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--timeout", type=int, default=1800)
    parser.add_argument("--seed", type=int, default=1837)
    parser.add_argument("--combat-rounds", type=int, default=2)
    parser.add_argument("--item-rounds", type=int, default=2)
    parser.add_argument("--eval-only", type=Path)
    parser.add_argument("--resume-combat", type=Path, help="Start the item stage from a combat driver.onnx with its driver.pt")
    parser.add_argument("--baseline", type=Path, help="Compare an older policy on the same held-out starts")
    args=parser.parse_args(argv)
    if min(args.matches,args.pairs,args.workers,args.timeout)<=0 or min(args.combat_rounds,args.item_rounds)<0:
        parser.error("Enter positive counts and nonnegative PPO rounds.")
    args.game=args.game.resolve()
    args.run=args.run.resolve()
    args.run.mkdir(parents=True,exist_ok=True)
    if not (args.game/"TankGame.csproj").is_file():
        parser.error("Supply the Tank-Trouble source directory using --game.")
    if args.baseline and not args.baseline.is_file():
        parser.error(f"Baseline model is missing: {args.baseline}")
    if args.eval_only and not args.eval_only.is_file():
        parser.error(f"Evaluation model is missing: {args.eval_only}")
    if not (editor:=shutil.which(args.godot)):
        parser.error("Supply the Godot .NET executable using --godot.")
    args.godot=str(Path(editor).resolve())
    torch.set_num_threads(2)
    torch.manual_seed(args.seed)
    with tempfile.TemporaryDirectory(prefix="tank-curriculum-") as directory:
        args.staged=Path(directory)/"game"
        prepare_game(args.godot,args.game,args.staged,args.run)
        if args.eval_only:
            retest(args,args.eval_only.resolve(),args.run/"heldout")
        else:
            train(args)


if __name__=="__main__":
    main()

