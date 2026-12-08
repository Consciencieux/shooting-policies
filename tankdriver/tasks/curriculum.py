"""Train combat and item decisions in a temporary copy of the real Godot game."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
import json
from pathlib import Path
import shutil
import tempfile

import numpy as np
import torch
import torch.nn.functional as F

from tankdriver.arena import Scenario, evaluate, prepare_game, rollout, stats
from tankdriver.experiment import (DEFAULT_WORKERS, add_budget, file_reference, record_ppo, record_run,
                                   save_selected, set_budget)
from tankdriver.policy import RECORD, export
from tankdriver.tactics import CombinedDriver, TacticalDriver
from tankdriver.tasks.train import default_game, default_godot, ppo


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
    reported = float("nan")
    for epoch in range(epochs):
        model.train()
        for index in torch.randperm(len(board)).split(512):
            output = model(board[index])
            loss = F.cross_entropy(output, action[index].long(), weight=weights)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            reported = float(loss.detach())
        if (epoch+1) % 4 == 0 or epoch+1 == epochs:
            print(f"  imitation {epoch+1}/{epochs}: {len(board)} actions, loss={reported:.3f}", flush=True)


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
        record_ppo(folder, ppo(model, optimizer, data), args.matches)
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
        record_ppo(folder, ppo(model, optimizer, data), args.matches)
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
    combat_rounds = 0 if args.resume_combat else args.combat_rounds
    ppo_folders = [out / f"combat-ppo-{i + 1}" for i in range(combat_rounds)]
    ppo_folders.extend(out / f"item-ppo-{i + 1}" for i in range(args.item_rounds))
    save_selected(out, selected, selected.with_suffix(".pt"), "CombinedDriver", ppo_folders)


def main(argv=None):
    parser = argparse.ArgumentParser(prog="curriculum", description=__doc__)
    parser.add_argument("--game", type=Path, default=default_game())
    parser.add_argument("--godot", default=default_godot())
    parser.add_argument("--run", type=Path, default=Path("runs/guard-and-items"))
    add_budget(parser, default="scratch")
    parser.add_argument("--workers", type=int, default=DEFAULT_WORKERS)
    parser.add_argument("--timeout", type=int, default=1800)
    parser.add_argument("--seed", type=int, default=1837)
    parser.add_argument("--combat-rounds", type=int)
    parser.add_argument("--item-rounds", type=int)
    parser.add_argument("--resume-combat", type=Path, help="Start the item stage from a combat driver.onnx with its driver.pt")
    args = parser.parse_args(argv)
    set_budget(args, "combat_rounds", "item_rounds")
    if min(args.matches,args.workers,args.timeout)<=0 or min(args.combat_rounds,args.item_rounds)<0:
        parser.error("Enter positive counts and nonnegative PPO rounds.")
    args.game=args.game.resolve()
    args.run=args.run.resolve()
    args.run.mkdir(parents=True,exist_ok=True)
    if not (args.game/"TankGame.csproj").is_file():
        parser.error("Supply the Tank-Trouble source directory using --game.")
    if args.preset == "standard" and args.resume_combat is None:
        parser.error("--preset standard requires --resume-combat with a tactical combat checkpoint")
    if args.preset == "scratch" and args.resume_combat is not None:
        parser.error("--preset scratch starts from fresh weights and cannot use --resume-combat")
    if args.resume_combat:
        for model_path in (args.resume_combat, args.resume_combat.with_suffix(".pt")):
            if not model_path.is_file():
                parser.error(f"Input file not found: {model_path}")
    if not (editor:=shutil.which(args.godot)):
        parser.error("Supply the Godot .NET executable using --godot.")
    args.godot=str(Path(editor).resolve())
    inputs = {}
    if args.resume_combat:
        inputs = {"combat_model": file_reference(args.resume_combat),
                  "combat_weights": file_reference(args.resume_combat.with_suffix(".pt"))}
    record_run(args, "curriculum.py", inputs=inputs, settings={
        "optimizer": "Adam",
        "learning_rates": {"combat": .00014, "items": .00010},
        "imitation_epochs": [24, 16, 14],
        "selection_seeds": {"combat": 4_200_000, "items": 4_400_000},
        "selection_pairs": 8,
    })
    torch.set_num_threads(2)
    torch.manual_seed(args.seed)
    with tempfile.TemporaryDirectory(prefix="tank-curriculum-") as directory:
        args.staged=Path(directory)/"game"
        prepare_game(args.godot,args.game,args.staged,args.run)
        train(args)


if __name__=="__main__":
    main()

