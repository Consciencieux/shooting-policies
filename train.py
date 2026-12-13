"""Train a single policy from live Godot matches, then verify its deployment graph."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile

import torch

from bank_shots import BankShots
from curriculum import (COMBAT, ITEMS, Scenario, burst_comparisons, execute, history_opponents,
                        prepare_game, sample, save_candidate)
from learning import imitate, mix, ppo
from self_return import ReturnDriver
from tactics import TacticalDriver


def default_game():
    if os.getenv("GAME"):
        return Path(os.environ["GAME"])
    parent = Path(__file__).resolve().parent.parent
    sibling = parent / "Tank-Trouble"
    if (sibling / "TankGame.csproj").is_file():
        return sibling
    return parent.parent / "Development" / "Tank-Trouble"


def default_godot():
    if os.getenv("GODOT"):
        return os.environ["GODOT"]
    if sys.platform == "darwin" and not shutil.which("godot"):
        bundle = Path("/Applications/Godot_mono.app/Contents/MacOS/Godot")
        if bundle.is_file():
            return str(bundle)
    if sys.platform == "win32" and not shutil.which("godot"):
        root = Path(os.getenv("ProgramFiles", "C:/Program Files"))
        for parent in (root, Path(Path(__file__).resolve().anchor) / "Program Files"):
            for exe in Path(parent).glob("Godot*mono*/Godot*mono*console.exe"):
                return str(exe)
    return "godot"


def train(args):
    out, seed = args.run, args.seed
    model = TacticalDriver()
    demos = sample(args, out/"combat-demo", COMBAT, "demo", seed, args.combat)
    imitate(model, demos, 1 if args.quick else 24)
    warm = save_candidate(model, out/"combat-demo", demos[0][0])
    corrections = sample(args, out/"combat-corrections", COMBAT, "dagger",
                         seed+20_000, args.combat, warm)
    combat = mix(demos, corrections)
    imitate(model, combat, 1 if args.quick else 16)
    anchor = tuple(x[::2].clone() for x in combat)
    del demos, corrections, combat

    history = [save_candidate(model, out/"combat-corrections", anchor[0][0])]
    optimizer = torch.optim.Adam(model.parameters(), lr=.00014)
    for i in range(2):
        folder = out/f"combat-ppo-{i+1}"
        data = sample(args, folder, COMBAT[:4] + history_opponents(history), "ppo",
                      seed+40_000+i*10_000, args.combat, history[-1])
        ppo(model, optimizer, data)
        history.append(save_candidate(model, folder, data[0][0]))

    demo = sample(args, out/"item-demo", ITEMS, "demo", seed+150_000, args.items)
    labels = sample(args, out/"item-corrections", ITEMS, "dagger", seed+170_000, args.items, history[-1])
    burst = burst_comparisons(args, out/"burst-comparisons")
    powers = mix(demo, labels, anchor, *([burst]*4 if burst else []))
    imitate(model, powers, 1 if args.quick else 14)
    history.append(save_candidate(model, out/"item-imitate", powers[0][0]))
    del powers, demo, labels, anchor, burst
    data = sample(args, out/"item-ppo-1", ITEMS + COMBAT[:3] + history_opponents(history),
                  "ppo", seed+190_000, args.items, history[-1])
    ppo(model, torch.optim.Adam(model.parameters(), lr=.00010), data)
    save_candidate(model, out/"item-ppo-1", data[0][0])

    # The guard sampler and its PPO updates use the same limited scoring graph.
    guard = BankShots(model, strength=1.7)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.000065)
    scenarios = tuple(Scenario(f"{mode}-{i}", "guard", items, seconds=40)
                      for i in range(2) for mode, items in (("classic", False), ("items", True)))
    for i in range(2):
        folder = out/f"guard-{i+1}"
        sampler = save_candidate(guard, folder/"sampler", data[0][0])
        data = sample(args, folder, scenarios, "ppo", seed+400_000+i*20_000, args.guard, sampler)
        ppo(guard, optimizer, data)
        torch.save(model.state_dict(), folder/"neural.pt")

    deployed = ReturnDriver(model, strength=1.7, dodge_strength=9.)
    return save_candidate(deployed, out, data[0][0])


def evaluate(args, model):
    folder = args.run/"evaluation"
    folder.mkdir()

    def batch(key):
        items, start = key
        count = min(args.pairs-start, 4)*2
        dest = folder/f"{'items' if items else 'classic'}-{start:04d}"
        seed = args.seed+500_000+start
        job = dict(Mode="eval", Output=str(dest), Model=str(model), Opponent=str(args.opponent or ""),
                   Seed=seed, Matches=count, Size=-1, Players=2, Goal=5, Difficulty=2,
                   Items=items, Swap=False, Pair=True, MaxRounds=40, HideItems=False)
        return execute(args, dest, job)

    summary = {}
    with ThreadPoolExecutor(args.workers) as pool:
        for items in (False, True):
            jobs = [(items, start) for start in range(0, args.pairs, 4)]
            rows = [row for group in pool.map(batch, jobs) for row in group]
            scores = [r["result"] for r in rows]
            summary["items" if items else "classic"] = dict(
                wins=scores.count(1), losses=scores.count(-1), draws=scores.count(0))
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--game", type=Path, default=default_game())
    parser.add_argument("--godot", default=default_godot())
    parser.add_argument("--run", type=Path, default=Path("runs")/datetime.now().strftime("%Y%m%d-%H%M%S"))
    parser.add_argument("--quick", action="store_true", help="smoke test with reduced sampling and imitation")
    parser.add_argument("--eval-only", type=Path, metavar="MODEL")
    parser.add_argument("--opponent", type=Path, help="evaluation ONNX, defaults to the hard bot")
    parser.add_argument("--seed", type=int, default=181_000_000)
    parser.add_argument("--pairs", type=int, help="evaluation seed pairs per mode")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--timeout", type=int, default=3600)
    args = parser.parse_args()
    args.combat, args.items, args.guard = (2, 2, 2) if args.quick else (120, 140, 100)
    if args.pairs is None:
        args.pairs = 1 if args.quick else 48
    if min(args.pairs, args.workers, args.timeout) < 1 or not 0 <= args.seed <= 2**31 - 500_000 - args.pairs:
        parser.error("Invalid batch count, timeout or seed range")
    args.game = args.game.resolve()
    args.run = args.run.resolve()
    for field in ("opponent", "eval_only"):
        path = getattr(args, field)
        if path:
            setattr(args, field, path.resolve(strict=True))
    if not (args.game/"TankGame.csproj").is_file() or args.game in args.run.parents:
        parser.error("Use --game to select Tank-Trouble and keep --run outside it")
    executable = shutil.which(args.godot)
    if not executable:
        parser.error("Set GODOT or --godot to the Godot .NET executable")
    args.godot = str(Path(executable).resolve())
    if args.run.exists():
        parser.error(f"Output already exists: {args.run}")
    args.run.mkdir(parents=True)
    print(args.run, flush=True)
    (args.run/"config.json").write_text(json.dumps(vars(args), default=str, indent=2))
    torch.set_num_threads(2)
    torch.manual_seed(args.seed)
    with tempfile.TemporaryDirectory(dir=args.run) as tmp:
        args.staged = Path(tmp)/"game"
        prepare_game(args.godot, args.game, args.staged, args.run, training=args.eval_only is None)
        model = args.eval_only or train(args)
        result = evaluate(args, model)
    result["sha256"] = hashlib.sha256(model.read_bytes()).hexdigest()
    (args.run/"summary.json").write_text(json.dumps(result, indent=2))
    print(model, result)


if __name__ == "__main__":
    main()
