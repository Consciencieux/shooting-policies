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
from time import monotonic

import numpy as np
import torch
import torch.nn.functional as F
from tankdriver.experiment import (DEFAULT_WORKERS, PPO, TEST_PAIRS, add_budget, file_reference, record_ppo, record_run,
                                   save_selected, set_budget)
from tankdriver.paths import ROOT
from tankdriver.policy import Driver, RECORD, export
from tankdriver.progress import Progress, Tally, rollout_detail, run_process


LEARNING_RATE = .00018
IMITATION_EPOCHS = (16, 12)
SELECTION_SEED = 4_000_000
SELECTION_PAIRS = 8


def rollout(args, dest, mode, model, seed, matches, index=0, opponent=None, items=True, players=2,
            goal=1, difficulty=2, paired=False, on_progress=None, on_retry=None):
    dest = dest.resolve()
    dest.parent.mkdir(parents=True, exist_ok=True)
    job = dict(Mode=mode, Output=str(dest), Model=str(model or ""), Opponent=str(opponent or ""),
               Seed=seed, Matches=matches, Size=-1, Players=players, Goal=goal, Difficulty=difficulty,
               Items=items, Swap=False, Pair=paired, MaxRounds=8 if mode=="demo" else 100, HideItems=args.hide_items)
    progress_path = Path(str(dest) + ".progress")
    with tempfile.TemporaryDirectory() as tmp:
        config = Path(tmp, "job.json")
        config.write_text(json.dumps(job))
        command = [args.godot, "--headless", "--fixed-fps", "60", "--path", str(args.game),
                        "--log-file", str(Path(tmp, "godot.log")), "res://training/Rollouts.tscn", "--",
                        str(config)]
        seen = None
        for attempt in range(2):
            if on_progress is None:
                report = None
            else:
                callback = on_progress
                report = lambda done, total, callback=callback: callback(done, total)
            try:
                seen = run_process(command, dest.with_suffix(".log"), args.timeout, progress_path=progress_path,
                                   on_progress=report, append=attempt > 0)
                break
            except subprocess.CalledProcessError:
                if attempt:
                    raise
                if on_progress:
                    on_progress(0, matches, "重试")
                message = f"{dest.name} 采样异常，正在进行第 {attempt + 2} 次采样"
                if on_retry:
                    on_retry(message)
                else:
                    print(message, flush=True)
    if on_progress and (seen is None or seen < matches):
        on_progress(matches, matches)
    results = json.loads(dest.with_suffix(".json").read_text())
    if len(results) != matches:
        raise RuntimeError(f"Incomplete rollout: {dest}")
    return dest


def collect(args, folder, mode, policy, seed, count, opponent=None, title=None):
    # Jobs cover classic and item-enabled matches as well as variable seat counts.
    title = title or {"demo": "采集示范对局", "dagger": "采集纠偏对局", "ppo": "采集训练对局"}[mode]
    board = getattr(args, "board", None)
    against = opponent is not None
    if board:
        board.open(title, [
            (f"part{i}", f"第 {i + 1} 组", rollout_detail(mode, i, against_history=against), count)
            for i in range(4)
        ])

    def work(i):
        detail = rollout_detail(mode, i, against_history=against)
        def on_progress(done, total, note=None):
            if board:
                board.set(f"part{i}", done, note or detail)
        rival = opponent if i == 3 else None
        return rollout(args, folder / f"part{i}", mode, policy, seed+i*count, count, i, rival,
                       items=i%4 != 0, players=0 if i%4 == 3 else 2, difficulty=i%3 if mode=="demo" else (2,0,2,1)[i%4],
                       on_progress=on_progress if board else None, on_retry=board.log if board else None)
    paths = []
    try:
        with ThreadPoolExecutor(args.workers) as pool:
            paths = list(pool.map(work, range(4)))
    finally:
        if board:
            board.close()
    return load_samples([p.with_suffix(".bin") for p in paths])


def load_samples(paths):
    data = np.concatenate([np.fromfile(p, dtype=RECORD) for p in paths])
    names = RECORD.names
    if names is None:
        raise RuntimeError("Sample record has no fields")
    return tuple(torch.from_numpy(data[k].copy()) for k in names)


def batches(n, size=256):
    return torch.randperm(n).split(size)


def imitate(model, data, epochs, board=None):
    started = monotonic()
    x, a, _, _ = data
    if not len(x) or epochs < 1:
        raise RuntimeError("Imitation received no decisions")
    opt = torch.optim.Adam(model.parameters(), lr=.002)
    steps = math.ceil(len(x) / 256)
    if board:
        board.open("模仿预训练", [("fit", "训练批次", f"共 {epochs} 轮", epochs * steps)])
    epoch_loss = 0.
    try:
        for epoch in range(epochs):
            epoch_loss = 0.
            for n, ix in enumerate(batches(len(x)), 1):
                heads = model.heads(model.features(x[ix]))
                labels = a[ix].long()
                loss = torch.stack([F.cross_entropy(head, label) for head, label in zip(
                    heads, (labels // 6, labels // 2 % 3, labels % 2))]).sum()
                opt.zero_grad(); loss.backward(); opt.step()
                epoch_loss += float(loss.detach())
                if board:
                    board.set("fit", epoch * steps + n, f"第 {epoch + 1}/{epochs} 轮")
    finally:
        if board:
            board.close()
    print(f"模仿预训练完成，共 {len(x)} 步，末轮平均损失 {epoch_loss / steps:.4f}，"
          f"耗时 {monotonic() - started:.1f} 秒", flush=True)


def ppo(model, optimizer, data, board=None):
    started = monotonic()
    x, a, reward, end = data
    steps = math.ceil(len(x) / PPO.batch_size)
    total_loss = 0.
    if board:
        board.open("策略更新 (PPO)", [("ppo", "训练批次", "估计优势", PPO.epochs * steps)])
    try:
        with torch.no_grad():
            features = torch.cat([model.features(part) for part in x.split(512)])
            value = model.value(features).squeeze(-1)
            old = model.logits(features).log_softmax(-1).gather(1, a.long()[:,None]).ravel()
            advantages = np.zeros(len(x), np.float32)
            values, terminal, r = value.numpy(), end.numpy(), reward.numpy()
            acc = next_v = 0.
            for i in reversed(range(len(x))):
                live = 1-terminal[i]
                acc = r[i] + PPO.discount*next_v*live - values[i] + PPO.discount*PPO.gae_lambda*acc*live
                advantages[i], next_v = acc, values[i]
            adv = torch.from_numpy(advantages)
            returns = adv+value
            adv = (adv-adv.mean())/(adv.std()+1e-6)
        for epoch in range(PPO.epochs):
            for n, ix in enumerate(batches(len(x), PPO.batch_size), 1):
                h = model.features(x[ix])
                dist = torch.distributions.Categorical(logits=model.logits(h))
                ratio = (dist.log_prob(a[ix])-old[ix]).exp()
                policy = -torch.minimum(ratio*adv[ix], ratio.clamp(1 - PPO.clip, 1 + PPO.clip)*adv[ix]).mean()
                value_loss = F.mse_loss(model.value(h).ravel(), returns[ix])
                loss = policy + PPO.value_weight * value_loss - PPO.entropy_weight * dist.entropy().mean()
                optimizer.zero_grad(); loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), PPO.max_gradient)
                optimizer.step()
                total_loss += float(loss.detach())
                if board:
                    board.set("ppo", epoch * steps + n, f"第 {epoch + 1}/{PPO.epochs} 轮")
    finally:
        if board:
            board.close()
    print(f"策略更新完成，共 {PPO.epochs * steps} 批次，平均损失 {total_loss / (PPO.epochs * steps):.4f}，"
          f"耗时 {monotonic() - started:.1f} 秒", flush=True)
    return {"sampled_decisions": len(x), "optimizer_updates": PPO.epochs * steps}


def summary(rows):
    results=np.array([r["result"] for r in rows])
    return dict(matches=len(rows), wins=int(sum(results==1)), losses=int(sum(results==-1)), draws=int(sum(results==0)),
                rounds=sum(r["wins"]+r["losses"]+r["draws"] for r in rows),
                pickups=np.sum([r["pickups"] for r in rows],0).tolist(),
                uses=np.sum([r["uses"] for r in rows],0).tolist(), boostTicks=sum(r["boostTicks"] for r in rows))


def evaluate(args, path, seed, pairs, folder, players=2, title="本轮效果测试", opponent=None):
    # The two games for each seed swap the learner's seat in duels.
    board = getattr(args, "board", None)
    detail = f"{players} 台车"
    if opponent:
        detail += "，固定模型对手"
    if args.hide_items:
        detail += "，隐藏道具观测"
    if board:
        board.open(title, [("classic", "关道具", detail, pairs * 2), ("items", "开道具", detail, pairs * 2)])
    def work(job):
        items, offset = job
        dest = folder / f"{int(items)}-{offset}"
        on_progress = Tally(board, "items" if items else "classic", detail) if board else None
        p = rollout(args, dest, "eval", path, seed+offset, min(args.pairs_per_job,pairs-offset)*2,
                    opponent=opponent, items=items, players=players, goal=5, paired=True,
                    on_progress=on_progress,
                    on_retry=board.log if board else None)
        return items, json.loads(p.with_suffix(".json").read_text())
    grouped = {False:[], True:[]}
    try:
        with ThreadPoolExecutor(args.workers) as pool:
            for items, rows in pool.map(work, [(i,k) for i in grouped for k in range(0,pairs,args.pairs_per_job)]):
                grouped[items].extend(rows)
    finally:
        if board:
            board.close()
    metrics = {}
    for items, rows in grouped.items():
        item = summary(rows)
        paired = np.array([r["result"]==1 for r in rows]).reshape(-1,2).mean(axis=1)
        bootstrap = np.random.default_rng(42).choice(paired,(5000,pairs)).mean(axis=1)
        item["paired95"] = np.quantile(bootstrap,[.025,.975]).tolist()
        metrics["items" if items else "classic"] = item
    (folder/"summary.json").write_text(json.dumps(metrics, indent=2))
    score = min(m["wins"]/m["matches"] for m in metrics.values())
    parts = [f"{label} {metrics[key]['wins']}/{metrics[key]['matches']}" for key, label in (("classic", "关道具"), ("items", "开道具"))]
    print(f"  {title}  {'，'.join(parts)}，较低胜率 {score:.1%}", flush=True)
    return score


def default_game():
    if os.getenv("GAME"):
        return Path(os.environ["GAME"])
    parent = ROOT.parent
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
    parser = argparse.ArgumentParser(prog="train")
    parser.add_argument("--game", type=Path, default=default_game())
    parser.add_argument("--godot", default=default_godot())
    parser.add_argument("--run", type=Path, default=Path("runs/pilot"))
    parser.add_argument("--prepare-game", action="store_true",
                        help="Build the .NET game and import its Godot resources before training")
    parser.add_argument("--demo", nargs="+", type=Path)
    add_budget(parser)
    parser.add_argument("--iterations", type=int, help="Override the number of PPO rounds")
    parser.add_argument("--archive", type=Path, help="Frozen ONNX opponent for PPO")
    parser.add_argument("--baseline", type=Path, help="Champion ONNX for --benchmark")
    parser.add_argument("--workers", type=int, default=DEFAULT_WORKERS)
    parser.add_argument("--timeout", type=int, default=1800)
    parser.add_argument("--seed", type=int, default=731)
    evaluation = parser.add_mutually_exclusive_group()
    evaluation.add_argument("--benchmark", type=Path, help="Run the fixed release benchmark on an ONNX model")
    evaluation.add_argument("--eval-only", type=Path, help="Test an ONNX model against the game's built-in computers")
    parser.add_argument("--hide-items", action="store_true", help="Evaluate with ground item observations masked")
    parser.add_argument("--players", choices=(2,3,4), type=int, default=2)
    parser.add_argument("--pairs", type=int, default=TEST_PAIRS, help="Map pairs for --eval-only")
    parser.add_argument("--pairs-per-job", type=int, default=4)
    parser.add_argument("--choose", action="store_true",
                        help="Open the start panel before building the game")
    initial = parser.add_mutually_exclusive_group()
    initial.add_argument("--resume", type=Path)
    initial.add_argument("--init", type=Path, help="Start PPO from a trained Driver state dict")
    args = parser.parse_args()
    explicit_budget = args.iterations, args.matches
    set_budget(args, "iterations")
    args.game = args.game.resolve()
    args.run = args.run.resolve()
    if args.baseline and not args.benchmark:
        parser.error("--baseline requires --benchmark")
    if args.benchmark:
        for model_path in (args.benchmark, args.baseline):
            if model_path is not None and not model_path.is_file():
                parser.error(f"Model file not found: {model_path}")
        if min(args.workers, args.timeout) <= 0:
            parser.error("--workers and --timeout must be positive")
        if not (args.game / "TankGame.csproj").is_file():
            parser.error(f"Tank Trouble source not found in {args.game}. Set --game.")
        from tankdriver.tasks.benchmark import run_benchmark
        raise SystemExit(0 if run_benchmark(args, args.benchmark, args.baseline) else 1)
    if args.hide_items and not args.eval_only:
        parser.error("--hide-items requires --eval-only")
    if not (args.resume or args.eval_only or args.init or args.demo):
        from tankdriver.panel import choose, latest_resume
        if args.choose or latest_resume(args.run, args.iterations) is not None:
            if choose(args, settings=args.choose) is None:
                print("已取消。")
                return
    if args.resume:
        existing = args.run / "metadata.json"
        if existing.is_file():
            previous = json.loads(existing.read_text(encoding="utf-8"))["arguments"]
            args.preset = previous["preset"]
            args.archive = args.archive or (Path(previous["archive"]) if previous["archive"] else None)
            args.matches = explicit_budget[1] if explicit_budget[1] is not None else previous["matches"]
            args.iterations = explicit_budget[0] if explicit_budget[0] is not None else previous["iterations"]
    if not (args.eval_only or args.resume):
        if args.preset == "standard":
            if args.init is None:
                parser.error("--preset standard requires --init with a trained Driver checkpoint")
            if args.archive is None:
                args.archive = args.init.with_suffix(".onnx")
        if args.preset == "scratch" and args.init is not None:
            parser.error("--preset scratch starts from fresh weights and cannot use --init")
    if min(args.iterations, args.matches, args.pairs, args.pairs_per_job, args.workers, args.timeout) <= 0:
        parser.error("Rounds, matches, pairs, workers and timeout must be positive")
    for model_path in (args.init, args.resume, args.archive, args.eval_only, *(args.demo or [])):
        if model_path is not None and not model_path.is_file():
            parser.error(f"Input file not found: {model_path}")
    if args.archive:
        args.archive = args.archive.resolve()
    torch.set_num_threads(2)
    torch.manual_seed(args.seed)
    args.run.mkdir(parents=True, exist_ok=True)
    out = args.run
    if not args.eval_only:
        record_run(args, "train.py", inputs={
            key: file_reference(value)
            for key, value in {"init": args.init, "resume": args.resume, "archive": args.archive}.items()
            if value is not None
        } | {"demonstrations": [file_reference(path) for path in args.demo or []]},
            settings={"optimizer": "Adam", "learning_rate": LEARNING_RATE, "rollout_groups": 4,
                      "imitation_epochs": IMITATION_EPOCHS, "selection_seed": SELECTION_SEED,
                      "selection_pairs": SELECTION_PAIRS})
    args.board = Progress()
    if args.prepare_game:
        if not (args.game / "training" / "Rollouts.tscn").is_file():
            parser.error(f"Tank Trouble training scene missing in {args.game}. Set --game or GAME.")
        editor = shutil.which(args.godot)
        if not editor:
            parser.error(f"Godot .NET editor not found: {args.godot}. Set --godot or GODOT.")
        args.godot = str(Path(editor).absolute())
        if not shutil.which("dotnet"):
            parser.error("Install the .NET 11 SDK and add dotnet to PATH.")
        args.board.open("准备游戏环境", [("game", "游戏", "编译游戏", 2)])
        try:
            prepare(args, ["dotnet", "build", "TankGame.csproj"], out/"prepare-build.log")
            args.board.set("game", 1, "导入 Godot 资源")
            prepare(args, [args.godot, "--headless", "--editor", "--import"], out/"prepare-import.log")
            args.board.set("game", 2, "完成")
        finally:
            args.board.close()
    if args.eval_only:
        evaluate(args,args.eval_only.resolve(),7_000_000,args.pairs,out/"diagnostic",args.players,title="测试现有模型")
        return
    model=Driver()
    optimizer=torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    if args.resume:
        state=torch.load(args.resume,weights_only=True)
        model.load_state_dict(state["model"]); optimizer.load_state_dict(state["optimizer"])
        torch.set_rng_state(state["rng"])
        start=state["iteration"]+1; best=state["best"]
        history=[out / p for p in state["history"]]
        selected=out / state["selected"] if state.get("selected") else out / "best.onnx"
    else:
        start=1
        warm=out/"warm.onnx"
        if args.init:
            try:
                model.load_state_dict(torch.load(args.init, weights_only=True))
            except RuntimeError as error:
                parser.error(f"Checkpoint is incompatible with Driver: {error}")
            export(model,warm,torch.zeros(699))
        else:
            demos=load_samples(args.demo) if args.demo else collect(args,out/"demo","demo",None,100,args.matches)
            imitate(model, demos, IMITATION_EPOCHS[0], args.board)
            export(model,warm,demos[0][0])
            corrections=collect(args,out/"dagger","dagger",warm,args.seed+20_000,args.matches)
            combined=tuple(torch.cat([a,b]) for a,b in zip(demos,corrections))
            imitate(model, combined, IMITATION_EPOCHS[1], args.board)
            export(model,warm,combined[0][0])
        torch.save(model.state_dict(),out/"warm.pt")
        torch.save(model.state_dict(),out/"best.pt")
        history = [warm]
        best = evaluate(args, warm, SELECTION_SEED, SELECTION_PAIRS, out / "selection-warm",
                        title="起始模型测试", opponent=args.archive)
        selected=warm
    for iteration in range(start,args.iterations+1):
        started = monotonic()
        print(f"\n── 第 {iteration}/{args.iterations} 轮训练 ──", flush=True)
        folder=out/f"iter-{iteration:03d}"
        past = history[:-1] or history
        opponent = args.archive if args.archive and iteration % 2 else past[-1]
        data = collect(args, folder, "ppo", history[-1], args.seed + iteration * 40_000,
                       args.matches, opponent, title="采集训练对局")
        record_ppo(folder, ppo(model, optimizer, data, args.board), args.matches)
        candidate=folder/"driver.onnx"; export(model,candidate,data[0][0])
        history.append(candidate)
        score = evaluate(args, candidate, SELECTION_SEED, SELECTION_PAIRS, folder / "selection",
                         opponent=args.archive)
        if score>=best:
            best=score; selected=candidate
            torch.save(model.state_dict(),out/"best.pt")
        print(f"  当前最佳 {selected.relative_to(out)}，本轮耗时 {monotonic() - started:.1f} 秒", flush=True)
        torch.save(dict(model=model.state_dict(),optimizer=optimizer.state_dict(),iteration=iteration,
                        best=best,selected=str(selected.relative_to(out)),
                        history=[str(p.relative_to(out)) for p in history],rng=torch.get_rng_state()),folder/"resume.pt")
    if selected.parent == out and selected.name == "warm.onnx":
        weights = out / "warm.pt"
    elif (checkpoint := selected.with_name("resume.pt")).is_file():
        weights = selected.with_suffix(".pt")
        torch.save(torch.load(checkpoint, weights_only=True)["model"], weights)
    else:
        weights = out / "best.pt"
    save_selected(out, selected, weights, "Driver", (path.parent for path in history[1:]))


def prepare(args, command, log_path):
    try:
        run_process(command, log_path, args.timeout, cwd=args.game)
    except subprocess.CalledProcessError as error:
        args.board.set("game", args.board.current("game"), "失败")
        tail = Path(log_path).read_text(errors="replace")[-2000:]
        raise subprocess.CalledProcessError(error.returncode, command, output=tail) from None


if __name__ == "__main__":
    if "--curriculum" in sys.argv[1:]:
        from tankdriver.tasks.curriculum import main as run_curriculum
        launcher_flags = {"--curriculum", "--choose", "--prepare-game"}
        run_curriculum([arg for arg in sys.argv[1:] if arg not in launcher_flags])
    else:
        main()

