"""Continue both branches of an ONNX driver against the frozen stationary guard."""
import argparse
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import shutil
import tempfile

import torch

from bank_shots import BankShots
from curriculum import (Scenario, default_game, default_godot, evaluate,
                        prepare_game, sample, save_candidate)
from tactics import CombinedDriver, TacticalDriver
from train import ppo, publish

SELECTION_SEED = 12_420_000


class DuelDriver(CombinedDriver):
    """Use the same action distribution during rollout, PPO and deployment."""

    def features(self, board):
        nearby = (board[:, 20:21] < .18) & (board[:, 26:29].sum(1, keepdim=True) > 0)
        holding = board[:, 5:8].sum(1, keepdim=True) > 0
        return torch.cat((self.combat.features(board), self.items.features(board), nearby | holding), dim=1)

    def logits(self, features):
        combat, items, use_items = features.split((160, 160, 1), dim=1)
        return torch.where(use_items > 0, self.items.logits(items), self.combat.logits(combat))

    def value(self, features):
        combat, items, use_items = features.split((160, 160, 1), dim=1)
        return torch.where(use_items > 0, self.items.value(items), self.combat.value(combat))

    def forward(self, board):
        return self.logits(self.features(board))


class BankDuel(BankShots):
    def features(self, board):
        return torch.cat((self.model.features(board),self.adjustment(board)),dim=1)

    def logits(self, features):
        policy,geometry=features.split((321,18),dim=1)
        return self.model.logits(policy)+geometry

    def value(self, features):
        return self.model.value(features[:,:321])


def scenarios(seconds=90, guard=None):
    return (Scenario("classic", "guard", False, seconds=seconds, opponent=guard),
            Scenario("items", "guard", True, seconds=seconds, opponent=guard))


def score(report):
    rates = [entry["wins"] / entry["matches"] for entry in report.values()]
    return min(rates),sum(rates)


def train(args):
    neural = DuelDriver(TacticalDriver(), TacticalDriver())
    state = torch.load(args.weights, map_location="cpu", weights_only=True)
    if "model.combat.actor.weight" in state:
        model=BankDuel(neural,args.banks)
        model.load_state_dict(state)
    else:
        neural.load_state_dict(state)
        model=BankDuel(neural,args.banks) if args.banks>0 else neural
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)
    initial = save_candidate(model, args.run/"start", torch.zeros(699))
    selection = scenarios(90, args.guard)
    evaluate(args,args.run/"start"/"selection",initial,selection,args.selection_pairs,SELECTION_SEED)
    best = initial
    best_score = (-1.,-1.)
    latest = initial
    for iteration in range(1, args.rounds+1):
        folder = args.run/f"iter-{iteration:03d}"
        batch = tuple(replace(s, name=f"{s.name}-{i}") for i in range(2)
                      for s in scenarios(40,args.guard))
        data = sample(args, folder, batch, "ppo", args.seed+iteration*20_000, args.matches, latest)
        ppo(model,optimizer,data)
        latest = save_candidate(model,folder,data[0][0])
        report = evaluate(args,folder/"selection",latest,selection,args.selection_pairs,SELECTION_SEED)
        current = score(report)
        if current > best_score:
            best,best_score = latest,current
        (args.run/"selection.json").write_text(json.dumps({
            "selected": str(best.relative_to(args.run)), "score": best_score,
            "iteration": iteration, "latest": str(latest.relative_to(args.run)),
        }, indent=2) + "\n")
        print(f"Round {iteration}: {current}; best {best_score}", flush=True)
        if best_score[0]>=args.target and iteration>=args.min_rounds:
            break
    return best


def evaluate_final(args, model):
    heldout=args.run/"heldout"
    result=evaluate(args,heldout,model,scenarios(90,args.guard),args.test_pairs,args.test_seed)
    report={"final":result, "seed_start":args.test_seed,"seed_pairs":args.test_pairs,
            "seconds":90,"goal":5,"swapped_seats":True,
            "checkpoint_sha256":hashlib.sha256(model.read_bytes()).hexdigest(),
            "guard_sha256":hashlib.sha256(args.guard.read_bytes()).hexdigest() if args.guard else None,
            "pass":all(entry["wins"]>entry["matches"]/2 for entry in result.values())}
    if args.previous_onnx:
        report["previous"]=evaluate(args,heldout/"previous",args.previous_onnx,scenarios(90,args.guard),
                                    args.test_pairs,args.test_seed)
    (heldout/"summary.json").write_text(json.dumps(report,indent=2)+"\n")
    if report["pass"]:
        publish(args.run,model)
        root=Path(__file__).resolve().parent
        name=(args.run/"published").read_text().strip()
        checkpoint=model.with_suffix(".pt")
        if checkpoint.is_file():
            shutil.copyfile(checkpoint,root/"models"/name/"driver.pt")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    task=p.add_mutually_exclusive_group(required=True)
    task.add_argument("--weights", type=Path)
    task.add_argument("--finalize", type=Path, help="Test a chosen ONNX on fresh maps and publish if both win rates exceed 50%")
    p.add_argument("--run", required=True, type=Path)
    p.add_argument("--game", type=Path, default=default_game())
    p.add_argument("--godot", default=default_godot())
    p.add_argument("--guard", type=Path)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--matches", type=int, default=120)
    p.add_argument("--rounds", type=int, default=12)
    p.add_argument("--min-rounds", type=int, default=2)
    p.add_argument("--selection-pairs", type=int, default=12)
    p.add_argument("--learning-rate", type=float, default=.00016)
    p.add_argument("--target", type=float, default=.62)
    p.add_argument("--banks", type=float, default=1.7)
    p.add_argument("--test-seed", type=int, default=13_100_000)
    p.add_argument("--test-pairs", type=int, default=32)
    p.add_argument("--previous-onnx",type=Path)
    p.add_argument("--seed", type=int, default=12_040_000)
    p.add_argument("--timeout", type=int, default=900)
    args=p.parse_args()
    if min(args.matches,args.rounds,args.selection_pairs,args.test_pairs,args.workers,args.timeout)<=0:
        p.error("Matches, rounds, pairs, workers and timeout must be positive.")
    for path in (args.weights,args.finalize,args.guard,args.previous_onnx):
        if path is not None and not path.is_file():
            p.error(f"Model file not found: {path}")
    args.run=args.run.resolve()
    args.run.mkdir(parents=True, exist_ok=True)
    if args.guard:
        args.guard=args.guard.resolve()
    torch.set_num_threads(2)
    torch.manual_seed(args.seed)
    with tempfile.TemporaryDirectory(prefix="guard-finetune-") as temp:
        args.staged=Path(temp)/"game"
        prepare_game(args.godot,args.game.resolve(),args.staged,args.run)
        if args.finalize:
            evaluate_final(args,args.finalize.resolve())
        else:
            chosen=train(args)
            print(f"Selected {chosen}",flush=True)


if __name__=="__main__":
    main()
