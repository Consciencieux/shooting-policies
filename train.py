"""Collect real Godot rounds, warm-start, and iterate PPO with archived opponents."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

import numpy as np
import torch
import torch.nn.functional as F
from policy import Driver, RECORD, export


def rollout(args, dest, mode, model, seed, matches, index=0, opponent=None, items=True, players=2,
            goal=1, difficulty=2, paired=False):
    dest = dest.resolve()
    dest.parent.mkdir(parents=True, exist_ok=True)
    job = dict(Mode=mode, Output=str(dest), Model=str(model or ""), Opponent=str(opponent or ""),
               Seed=seed, Matches=matches, Size=-1, Players=players, Goal=goal, Difficulty=difficulty,
               Items=items, Swap=False, Pair=paired, MaxRounds=8 if mode=="demo" else 100, HideItems=args.hide_items)
    with tempfile.TemporaryDirectory() as tmp:
        config = Path(tmp, "job.json")
        config.write_text(json.dumps(job))
        with dest.with_suffix(".log").open("w") as log:
            command = [args.godot, "--headless", "--fixed-fps", "60", "--path", str(args.game),
                            "--log-file", str(Path(tmp, "godot.log")), "res://training/Rollouts.tscn", "--",
                            str(config)]
            for attempt in range(2):
                try:
                    subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=True, timeout=args.timeout)
                    break
                except subprocess.CalledProcessError:
                    if attempt:
                        raise
                    print(f"Retrying headless rollout {dest}", flush=True)
    results = json.loads(dest.with_suffix(".json").read_text())
    if len(results) != matches:
        raise RuntimeError(f"Incomplete rollout: {dest}")
    return dest


def collect(args, folder, mode, policy, seed, count, history):
    # Jobs cover classic and item-enabled matches as well as variable seat counts.
    def work(i):
        rival = history[i % len(history)] if history and i % 4 == 3 else None
        return rollout(args, folder / f"part{i}", mode, policy, seed+i*count, count, i, rival,
                       items=i%4 != 0, players=0 if i%4 == 3 else 2, difficulty=i%3 if mode=="demo" else (2,0,2,1)[i%4])
    with ThreadPoolExecutor(args.workers) as pool:
        paths = list(pool.map(work, range(4)))
    return load_samples([p.with_suffix(".bin") for p in paths])


def load_samples(paths):
    data = np.concatenate([np.fromfile(p, dtype=RECORD) for p in paths])
    return tuple(torch.from_numpy(data[k].copy()) for k in RECORD.names)


def batches(n, size=256):
    return torch.randperm(n).split(size)


def imitate(model, data, epochs):
    x, a, _, _ = data
    opt = torch.optim.Adam(model.parameters(), lr=.002)
    for epoch in range(epochs):
        for ix in batches(len(x)):
            heads = model.heads(model.features(x[ix]))
            labels = a[ix].long()
            loss = sum(F.cross_entropy(head, label) for head, label in zip(
                heads, [labels//6, labels//2%3, labels%2]))
            opt.zero_grad(); loss.backward(); opt.step()
    print(f"Imitation: {len(x)} decisions, loss {loss.item():.3f}", flush=True)


def ppo(model, optimizer, data):
    x, a, reward, end = data
    with torch.no_grad():
        features = torch.cat([model.features(part) for part in x.split(512)])
        value = model.value(features).squeeze(-1)
        old = model.logits(features).log_softmax(-1).gather(1, a.long()[:,None]).ravel()
        advantages = np.zeros(len(x), np.float32)
        values, terminal, r = value.numpy(), end.numpy(), reward.numpy()
        acc = next_v = 0.
        for i in reversed(range(len(x))):
            live = 1-terminal[i]
            acc = r[i] + .995*next_v*live - values[i] + .995*.95*acc*live
            advantages[i], next_v = acc, values[i]
        adv = torch.from_numpy(advantages)
        returns = adv+value
        adv = (adv-adv.mean())/(adv.std()+1e-6)
    for _ in range(3):
        for ix in batches(len(x)):
            h = model.features(x[ix])
            dist = torch.distributions.Categorical(logits=model.logits(h))
            ratio = (dist.log_prob(a[ix])-old[ix]).exp()
            policy = -torch.minimum(ratio*adv[ix], ratio.clamp(.8,1.2)*adv[ix]).mean()
            loss = policy + .5*F.mse_loss(model.value(h).ravel(), returns[ix]) - .004*dist.entropy().mean()
            optimizer.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), .5)
            optimizer.step()


def summary(rows):
    results=np.array([r["result"] for r in rows])
    return dict(matches=len(rows), wins=int(sum(results==1)), losses=int(sum(results==-1)), draws=int(sum(results==0)),
                rounds=sum(r["wins"]+r["losses"]+r["draws"] for r in rows),
                pickups=np.sum([r["pickups"] for r in rows],0).tolist(),
                uses=np.sum([r["uses"] for r in rows],0).tolist(), boostTicks=sum(r["boostTicks"] for r in rows))


def evaluate(args, path, seed, pairs, folder, players=2):
    # The two games for each seed swap the learner's seat in duels.
    def work(job):
        items, offset = job
        dest = folder / f"{int(items)}-{offset}"
        p = rollout(args, dest, "eval", path, seed+offset, min(args.pairs_per_job,pairs-offset)*2,
                    items=items, players=players, goal=5, paired=True)
        return items, json.loads(p.with_suffix(".json").read_text())
    grouped = {False:[], True:[]}
    with ThreadPoolExecutor(args.workers) as pool:
        for items, rows in pool.map(work, [(i,k) for i in grouped for k in range(0,pairs,args.pairs_per_job)]):
            grouped[items].extend(rows)
    metrics = {}
    for items, rows in grouped.items():
        item = summary(rows)
        paired = np.array([r["result"]==1 for r in rows]).reshape(-1,2).mean(axis=1)
        bootstrap = np.random.default_rng(42).choice(paired,(5000,pairs)).mean(axis=1)
        item["paired95"] = np.quantile(bootstrap,[.025,.975]).tolist()
        metrics["items" if items else "classic"] = item
    (folder/"summary.json").write_text(json.dumps(metrics, indent=2))
    print(folder, metrics, flush=True)
    return min(m["wins"]/m["matches"] for m in metrics.values())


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
    return "godot"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--game", type=Path, default=default_game())
    parser.add_argument("--godot", default=default_godot())
    parser.add_argument("--run", type=Path, default=Path("runs/pilot"))
    parser.add_argument("--prepare-game", action="store_true",
                        help="Build the .NET game and import its Godot resources before training")
    parser.add_argument("--demo", nargs="+", type=Path)
    parser.add_argument("--iterations", type=int, default=5)
    parser.add_argument("--matches", type=int, default=64, help="Matches per rollout group")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--timeout", type=int, default=1800)
    parser.add_argument("--seed", type=int, default=731)
    parser.add_argument("--eval-only", type=Path)
    parser.add_argument("--hide-items", action="store_true", help="Evaluate with ground item observations masked")
    parser.add_argument("--players", choices=(2,3,4), type=int, default=2)
    parser.add_argument("--pairs", type=int, default=40)
    parser.add_argument("--pairs-per-job", type=int, default=4)
    parser.add_argument("--choose", action="store_true",
                        help="Open the start panel before building the game")
    initial = parser.add_mutually_exclusive_group()
    initial.add_argument("--resume", type=Path)
    initial.add_argument("--init", type=Path, help="Start PPO from a trained Driver state dict")
    args = parser.parse_args()
    if args.hide_items and not args.eval_only:
        parser.error("--hide-items requires --eval-only")
    if not (args.resume or args.eval_only or args.init or args.demo):
        from panel import choose, latest_resume
        if "--choose" in sys.argv or latest_resume(args.run, args.iterations) is not None:
            if choose(args, settings="--choose" in sys.argv) is None:
                print("已取消。")
                return
    torch.set_num_threads(2); torch.manual_seed(args.seed)
    args.game = args.game.resolve()
    if args.prepare_game:
        if not (args.game / "training" / "Rollouts.tscn").is_file():
            parser.error(f"Tank Trouble training scene missing in {args.game}. Set --game or GAME.")
        editor = shutil.which(args.godot)
        if not editor:
            parser.error(f"Godot .NET editor not found: {args.godot}. Set --godot or GODOT.")
        args.godot = str(Path(editor).absolute())
        if not shutil.which("dotnet"):
            parser.error("Install the .NET 11 SDK and add dotnet to PATH.")
        subprocess.run(["dotnet", "build", "TankGame.csproj"], cwd=args.game, check=True)
        subprocess.run([args.godot, "--headless", "--editor", "--import"], cwd=args.game, check=True)
    args.run=args.run.resolve(); args.run.mkdir(parents=True,exist_ok=True)
    out=args.run
    if args.eval_only:
        evaluate(args,args.eval_only.resolve(),7_000_000,args.pairs,out/"heldout",args.players)
        return
    model=Driver()
    optimizer=torch.optim.Adam(model.parameters(), lr=.00018)
    if args.resume:
        state=torch.load(args.resume,weights_only=True)
        model.load_state_dict(state["model"]); optimizer.load_state_dict(state["optimizer"])
        torch.set_rng_state(state["rng"])
        start=state["iteration"]+1; best=state["best"]
        history=[out / p for p in state["history"]]
    else:
        start=1
        warm=out/"warm.onnx"
        if args.init:
            model.load_state_dict(torch.load(args.init,weights_only=True))
            export(model,warm,torch.zeros(699))
        else:
            demos=load_samples(args.demo) if args.demo else collect(args,out/"demo","demo",None,100,args.matches,[])
            imitate(model,demos,16)
            export(model,warm,demos[0][0])
            corrections=collect(args,out/"dagger","dagger",warm,args.seed+20_000,args.matches,[])
            combined=tuple(torch.cat([a,b]) for a,b in zip(demos,corrections))
            imitate(model,combined,12)
            export(model,warm,combined[0][0])
        torch.save(model.state_dict(),out/"warm.pt")
        torch.save(model.state_dict(),out/"best.pt")
        history=[warm]; best=evaluate(args,warm,4_000_000,8,out/"selection-warm")
        shutil.copyfile(warm,out/"best.onnx")
    for iteration in range(start,args.iterations+1):
        folder=out/f"iter-{iteration:03d}"
        data=collect(args,folder,"ppo",history[-1],args.seed+iteration*40_000,args.matches,history)
        ppo(model,optimizer,data)
        candidate=folder/"driver.onnx"; export(model,candidate,data[0][0])
        history.append(candidate)
        score=evaluate(args,candidate,4_000_000,8,folder/"selection")
        if score>=best:
            best=score; shutil.copyfile(candidate,out/"best.onnx")
            torch.save(model.state_dict(),out/"best.pt")
        torch.save(dict(model=model.state_dict(),optimizer=optimizer.state_dict(),iteration=iteration,
                        best=best,history=[str(p.relative_to(out)) for p in history],rng=torch.get_rng_state()),folder/"resume.pt")
    evaluate(args,out/"best.onnx",7_000_000,args.pairs,out/"heldout")


if __name__ == "__main__":
    main()

