"""Fine-tune escape from a player's own ricochets and benchmark the result."""
import argparse
from dataclasses import replace
import json
from pathlib import Path
import tempfile

import torch

from tankdriver.arena import Scenario, evaluate, prepare_game
from tankdriver.experiment import (DEFAULT_WORKERS, add_budget, file_reference, record_ppo, record_run,
                                   save_selected, set_budget)
from tankdriver.self_return import ReturnDriver
from tankdriver.tactics import TacticalDriver
from tankdriver.tasks.curriculum import sample, save_candidate
from tankdriver.tasks.guard_finetune import DuelDriver, scenarios
from tankdriver.tasks.train import default_game, default_godot, ppo

SELECTION_SEED = 14_420_000
DRILL = Scenario("self-return","idle",drill="self-return",seconds=2)


def damage_rate(row):
    return row["reflectedSelfHits"] / max(1,sum(row["rounds"]))


def score(report, baseline):
    modes=("classic","items")
    rates=[report[name]["wins"]/report[name]["matches"] for name in modes]
    change=sum(damage_rate(baseline[name])-damage_rate(report[name]) for name in modes)
    drill=report["self-return"]
    survival=drill["drillPassed"]/max(1,drill["drillRounds"])
    return (min(rates)>=.60,change+.18*min(rates)+.12*survival)


def train(args):
    if not args.weights or not args.previous:
        raise ValueError("Fine-tuning requires --weights and --previous")
    selection=scenarios(90,args.guard)+(DRILL,)
    baseline=evaluate(args,args.run/"baseline",args.previous,selection,args.selection_pairs,SELECTION_SEED)
    model=ReturnDriver(DuelDriver(TacticalDriver(),TacticalDriver()),
                       dodge_strength=args.dodge_strength)
    model.load_state_dict(torch.load(args.weights,map_location="cpu",weights_only=True))
    optimizer=torch.optim.AdamW(model.parameters(),lr=.000075)
    latest=save_candidate(model,args.run/"start",torch.zeros(699))
    current=evaluate(args,args.run/"start"/"selection",latest,selection,args.selection_pairs,SELECTION_SEED)
    print("Before PPO",score(current,baseline),flush=True)
    chosen=None
    best=(False,float("-inf"))
    ppo_folders: list[Path] = []
    for i in range(1,args.rounds+1):
        folder=args.run/f"iter-{i:03d}"
        matches=tuple(replace(s,name=f"{s.name}-{batch}",self_return_penalty=1) for batch in range(2)
                      for s in scenarios(38,args.guard))
        data=sample(args,folder,matches+(DRILL,),"ppo",args.seed+20_000*i,args.matches,latest)
        record_ppo(folder, ppo(model, optimizer, data), args.matches)
        ppo_folders.append(folder)
        latest=save_candidate(model,folder,data[0][0])
        metrics=evaluate(args,folder/"selection",latest,selection,args.selection_pairs,SELECTION_SEED)
        quality=score(metrics,baseline)
        if quality>best:
            chosen,best=latest,quality
        if chosen is not None:
            (args.run/"selection.json").write_text(json.dumps({
                "selected":str(chosen.relative_to(args.run)),
                "latest":str(latest.relative_to(args.run)), "iteration":i, "score":best,
            },indent=2)+"\n")
        print(f"Round {i}: {quality}; best {best}",flush=True)
    if chosen is None:
        raise RuntimeError("No round reached the selection threshold; nothing to save")
    save_selected(args.run, chosen, chosen.with_suffix(".pt"), "ReturnDriver", ppo_folders)


def main():
    p=argparse.ArgumentParser(prog="return_finetune",description=__doc__)
    p.add_argument("--weights", type=Path, required=True)
    p.add_argument("--previous", type=Path, required=True, help="Reference ONNX for selection")
    p.add_argument("--run",type=Path,required=True)
    p.add_argument("--guard",type=Path,help="Frozen stationary guard ONNX. The built-in training guard has the same rule.")
    p.add_argument("--game",type=Path,default=default_game())
    p.add_argument("--godot",default=default_godot())
    add_budget(p, ("quick", "standard"))
    p.add_argument("--workers", type=int, default=DEFAULT_WORKERS)
    p.add_argument("--rounds", type=int)
    p.add_argument("--selection-pairs",type=int,default=12)
    p.add_argument("--timeout",type=int,default=900)
    p.add_argument("--dodge-strength",type=float,default=9.)
    p.add_argument("--seed",type=int,default=14_020_000)
    args = p.parse_args()
    set_budget(args, "rounds")
    if min(args.matches,args.workers,args.rounds,args.selection_pairs,args.timeout)<=0:
        p.error("Counts and timeout must be positive.")
    for key in ("previous", "weights", "guard"):
        path=getattr(args,key)
        if path is not None:
            if not path.is_file():
                p.error(f"Model file not found: {path}")
            setattr(args,key,path.resolve())
    args.game = args.game.resolve()
    args.run = args.run.resolve()
    args.run.mkdir(parents=True,exist_ok=True)
    record_run(args, "return_finetune.py", inputs={
        key: file_reference(value)
        for key, value in {"weights": args.weights, "previous": args.previous, "guard": args.guard}.items()
        if value is not None
    }, settings={"optimizer": "AdamW", "learning_rate": .000075, "selection_seed": SELECTION_SEED,
                 "self_return_penalty": 1})
    torch.set_num_threads(2)
    torch.manual_seed(args.seed)
    with tempfile.TemporaryDirectory(prefix="tank-return-") as folder:
        args.staged=Path(folder)/"game"
        prepare_game(args.godot,args.game.resolve(),args.staged,args.run)
        train(args)


if __name__=="__main__":
    main()
