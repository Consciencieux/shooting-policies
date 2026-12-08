"""Continue both branches of an ONNX driver against the frozen stationary guard."""
import argparse
from dataclasses import replace
import json
from pathlib import Path
import tempfile

import torch

from tankdriver.arena import Scenario, evaluate, prepare_game
from tankdriver.bank_shots import BankShots
from tankdriver.experiment import (DEFAULT_WORKERS, add_budget, file_reference, record_ppo, record_run,
                                   save_selected, set_budget)
from tankdriver.tactics import CombinedDriver, TacticalDriver
from tankdriver.tasks.curriculum import sample, save_candidate
from tankdriver.tasks.train import default_game, default_godot, ppo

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
    ppo_folders: list[Path] = []
    for iteration in range(1, args.rounds+1):
        folder = args.run/f"iter-{iteration:03d}"
        batch = tuple(replace(s, name=f"{s.name}-{i}") for i in range(2)
                      for s in scenarios(40,args.guard))
        data = sample(args, folder, batch, "ppo", args.seed+iteration*20_000, args.matches, latest)
        record_ppo(folder, ppo(model, optimizer, data), args.matches)
        ppo_folders.append(folder)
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
    save_selected(args.run, best, best.with_suffix(".pt"), type(model).__name__, ppo_folders)


def main():
    p = argparse.ArgumentParser(prog="guard_finetune", description=__doc__)
    p.add_argument("--weights", required=True, type=Path)
    p.add_argument("--run", required=True, type=Path)
    p.add_argument("--game", type=Path, default=default_game())
    p.add_argument("--godot", default=default_godot())
    p.add_argument("--guard", type=Path)
    p.add_argument("--workers", type=int, default=DEFAULT_WORKERS)
    add_budget(p, ("quick", "standard"))
    p.add_argument("--rounds", type=int)
    p.add_argument("--min-rounds", type=int, default=2)
    p.add_argument("--selection-pairs", type=int, default=12)
    p.add_argument("--learning-rate", type=float, default=.00016)
    p.add_argument("--target", type=float, default=.62)
    p.add_argument("--banks", type=float, default=1.7)
    p.add_argument("--seed", type=int, default=12_040_000)
    p.add_argument("--timeout", type=int, default=900)
    args = p.parse_args()
    set_budget(args, "rounds")
    if min(args.matches,args.rounds,args.selection_pairs,args.workers,args.timeout)<=0:
        p.error("Matches, rounds, pairs, workers and timeout must be positive.")
    for path in (args.weights, args.guard):
        if path is not None and not path.is_file():
            p.error(f"Model file not found: {path}")
    args.game = args.game.resolve()
    args.run = args.run.resolve()
    args.run.mkdir(parents=True, exist_ok=True)
    if args.guard:
        args.guard=args.guard.resolve()
    record_run(args, "guard_finetune.py", inputs={
        key: file_reference(value) for key, value in {"weights": args.weights, "guard": args.guard}.items()
        if value is not None
    }, settings={"optimizer": "AdamW", "selection_seed": SELECTION_SEED})
    torch.set_num_threads(2)
    torch.manual_seed(args.seed)
    with tempfile.TemporaryDirectory(prefix="guard-finetune-") as temp:
        args.staged=Path(temp)/"game"
        prepare_game(args.godot,args.game.resolve(),args.staged,args.run)
        train(args)


if __name__=="__main__":
    main()
