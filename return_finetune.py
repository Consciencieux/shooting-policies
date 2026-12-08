"""Fine-tune escape from a player's own ricochets and benchmark the result."""
import argparse
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import shutil
import tempfile

import torch

from curriculum import (Scenario, default_game, default_godot, evaluate,
                        prepare_game, sample, save_candidate)
from guard_finetune import DuelDriver, scenarios
from self_return import ReturnDriver
from tactics import TacticalDriver
from train import ppo, publish

SELECTION_SEED = 14_420_000
FINAL_SEED = 15_200_000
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
    for i in range(1,args.rounds+1):
        folder=args.run/f"iter-{i:03d}"
        matches=tuple(replace(s,name=f"{s.name}-{batch}",self_return_penalty=1) for batch in range(2)
                      for s in scenarios(38,args.guard))
        data=sample(args,folder,matches+(DRILL,),"ppo",args.seed+20_000*i,args.matches,latest)
        ppo(model,optimizer,data)
        latest=save_candidate(model,folder,data[0][0])
        metrics=evaluate(args,folder/"selection",latest,selection,args.selection_pairs,SELECTION_SEED)
        quality=score(metrics,baseline)
        if quality>best:
            chosen,best=latest,quality
        (args.run/"selection.json").write_text(json.dumps({
            "selected":str(chosen.relative_to(args.run)),
            "latest":str(latest.relative_to(args.run)), "iteration":i, "score":best,
        },indent=2)+"\n")
        print(f"Round {i}: {quality}; best {best}",flush=True)
    print(f"Selected {chosen}",flush=True)
    return chosen


def final(args, model):
    heldout=args.run/"heldout"
    benchmark=scenarios(90,args.guard)+(DRILL,)
    candidate=evaluate(args,heldout,model,benchmark,args.test_pairs,args.test_seed)
    baseline=evaluate(args,heldout/"previous",args.previous,benchmark,args.test_pairs,args.test_seed)
    modes=("classic","items")
    checks={key: {
        "majority":candidate[key]["wins"]>candidate[key]["matches"]/2,
        "muzzle_clear":candidate[key]["muzzleSelfHits"]==0,
        "reflection_reduced":candidate[key]["reflectedSelfHits"]<baseline[key]["reflectedSelfHits"],
    } for key in modes}
    report={"final":candidate,"previous":baseline,"checks":checks,"seed_start":args.test_seed,
            "seed_pairs":args.test_pairs,"swapped_seats":True,"seconds":90,"goal":5,
            "candidate_sha256":hashlib.sha256(model.read_bytes()).hexdigest(),
            "guard_sha256":hashlib.sha256(args.guard.read_bytes()).hexdigest() if args.guard else None,
            "baseline_uses_fixed_muzzle":True}
    (heldout/"summary.json").write_text(json.dumps(report,indent=2)+"\n")
    print("Holdout checks",checks,flush=True)
    if not all(all(mode.values()) for mode in checks.values()):
        return False
    publish(args.run,model)
    name=(args.run/"published").read_text().strip()
    if model.with_suffix(".pt").is_file():
        shutil.copyfile(model.with_suffix(".pt"),Path(__file__).resolve().parent/"models"/name/"driver.pt")
    return True


def main():
    p=argparse.ArgumentParser(description=__doc__)
    mode=p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--weights",type=Path)
    mode.add_argument("--finalize",type=Path)
    p.add_argument("--previous",type=Path,required=True,help="Previous ONNX on the repaired game")
    p.add_argument("--run",type=Path,required=True)
    p.add_argument("--guard",type=Path,help="Frozen stationary guard ONNX. The built-in training guard has the same rule.")
    p.add_argument("--game",type=Path,default=default_game())
    p.add_argument("--godot",default=default_godot())
    p.add_argument("--matches",type=int,default=96)
    p.add_argument("--workers",type=int,default=4)
    p.add_argument("--rounds",type=int,default=3)
    p.add_argument("--selection-pairs",type=int,default=12)
    p.add_argument("--test-pairs",type=int,default=32)
    p.add_argument("--timeout",type=int,default=900)
    p.add_argument("--dodge-strength",type=float,default=9.)
    p.add_argument("--seed",type=int,default=14_020_000)
    p.add_argument("--test-seed",type=int,default=FINAL_SEED)
    args=p.parse_args()
    if min(args.matches,args.workers,args.rounds,args.selection_pairs,args.test_pairs,args.timeout)<=0:
        p.error("Counts and timeout must be positive.")
    for key in ("previous","weights","guard","finalize"):
        path=getattr(args,key)
        if path is not None:
            if not path.is_file():
                p.error(f"Model file not found: {path}")
            setattr(args,key,path.resolve())
    args.run=args.run.resolve()
    args.run.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(2)
    torch.manual_seed(args.seed)
    with tempfile.TemporaryDirectory(prefix="tank-return-") as folder:
        args.staged=Path(folder)/"game"
        prepare_game(args.godot,args.game.resolve(),args.staged,args.run)
        if args.finalize:
            if not final(args,args.finalize):
                raise SystemExit("The candidate did not meet both holdout targets.")
        else:
            train(args)


if __name__=="__main__":
    main()
