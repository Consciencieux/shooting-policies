"""Train a single policy from live Godot matches, then verify its deployment graph."""

from concurrent.futures import ThreadPoolExecutor
from time import monotonic
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from typing import NotRequired, TypedDict

import torch

from curriculum import (
    COMBAT,
    DODGE,
    ITEMS,
    Scenario,
    burst_comparisons,
    execute,
    history_opponents,
    prepare_game,
    sample,
    save_candidate,
)
from learning import imitate, mix, ppo
from self_return import ReturnDriver
from tactics import TacticalDriver


class Score(TypedDict):
    wins: int
    losses: int
    draws: int
    win_rate: float


class ModelResult(TypedDict):
    classic: Score
    items: Score
    path: str
    sha256: str
    seconds: NotRequired[float]


class Comparison(TypedDict):
    models: dict[str, ModelResult]
    delta_pp: dict[str, float]
    seconds: float


def progress(message):
    print(message, file=sys.stderr, flush=True)


def update(args, folder, model, optimizer, data):
    metrics = ppo(model, optimizer, data, args.target_kl)
    (folder / "ppo.json").write_text(json.dumps(metrics, indent=2))
    progress(
        f"  {folder.name}  {len(data[0])} 次决策，更新 {len(metrics)} 轮，"
        f"KL {metrics[-1]['kl']:.5f}，熵 {metrics[-1]['entropy']:.3f}"
    )


def train(args):
    out, seed = args.run, args.seed
    model = TacticalDriver()
    progress("1/4  常规示范、纠偏和两轮 PPO")
    demos = sample(args, out / "combat-demo", COMBAT, "demo", seed, args.combat)
    imitate(model, demos, 1 if args.quick else 24)
    warm = save_candidate(model, out / "combat-demo", demos[0][0])
    corrections = sample(
        args,
        out / "combat-corrections",
        COMBAT,
        "dagger",
        seed + 20_000,
        args.combat,
        warm,
    )
    combat = mix(demos, corrections)
    imitate(model, combat, 1 if args.quick else 16)
    anchor = tuple(x[::2].clone() for x in combat)
    del demos, corrections, combat

    driver = ReturnDriver(model)
    history = [save_candidate(driver, out / "combat-corrections", anchor[0][0])]
    optimizer = torch.optim.Adam(model.parameters(), lr=0.00014)
    for i in range(2):
        folder = out / f"combat-ppo-{i+1}"
        data = sample(
            args,
            folder,
            COMBAT[:4] + history_opponents(history) + (DODGE,),
            "ppo",
            seed + 40_000 + i * 10_000,
            args.combat,
            history[-1],
        )
        update(args, folder, driver, optimizer, data)
        history.append(save_candidate(driver, folder, data[0][0]))

    progress("2/4  道具示范、散射对照和 PPO")
    demo = sample(args, out / "item-demo", ITEMS, "demo", seed + 150_000, args.items)
    labels = sample(
        args,
        out / "item-corrections",
        ITEMS,
        "dagger",
        seed + 170_000,
        args.items,
        history[-1],
    )
    burst = burst_comparisons(args, out / "burst-comparisons")
    powers = mix(demo, labels, anchor, *([burst] * 4 if burst else []))
    imitate(model, powers, 1 if args.quick else 14)
    history.append(save_candidate(driver, out / "item-imitate", powers[0][0]))
    del powers, demo, labels, anchor, burst
    data = sample(
        args,
        out / "item-ppo-1",
        ITEMS + COMBAT[:3] + history_opponents(history) + (DODGE,),
        "ppo",
        seed + 190_000,
        args.items,
        history[-1],
    )
    update(
        args,
        out / "item-ppo-1",
        driver,
        torch.optim.Adam(model.parameters(), lr=0.00010),
        data,
    )
    save_candidate(driver, out / "item-ppo-1", data[0][0])

    progress("3/4  守点续训")
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.000065)
    scenarios = tuple(
        Scenario(f"{mode}-{i}", "guard", items, seconds=40)
        for i in range(2)
        for mode, items in (("classic", False), ("items", True))
    ) + (DODGE,)
    for i in range(2):
        folder = out / f"guard-{i+1}"
        sampler = save_candidate(driver, folder / "sampler", data[0][0])
        data = sample(
            args,
            folder,
            scenarios,
            "ppo",
            seed + 400_000 + i * 20_000,
            args.guard,
            sampler,
        )
        update(args, folder, driver, optimizer, data)
        torch.save(model.state_dict(), folder / "neural.pt")

    progress("4/4  导出完整评分模型")
    return save_candidate(driver, out, data[0][0])


def evaluate(args, model, folder):
    folder.mkdir(parents=True)

    def batch(key):
        items, start = key
        count = min(args.pairs - start, 4) * 2
        dest = folder / f"{'items' if items else 'classic'}-{start:04d}"
        seed = args.seed + 500_000 + start
        job = dict(
            Mode="eval",
            Output=str(dest),
            Model=str(model),
            Opponent=str(args.opponent or ""),
            Seed=seed,
            Matches=count,
            Size=-1,
            Players=2,
            Goal=5,
            Difficulty=2,
            Items=items,
            Swap=False,
            Pair=True,
            MaxRounds=40,
            HideItems=False,
        )
        return execute(args, dest, job)

    summary: dict[str, Score] = {}
    with ThreadPoolExecutor(args.workers) as pool:
        for items in (False, True):
            jobs = [(items, start) for start in range(0, args.pairs, 4)]
            rows = []
            mode = "道具" if items else "经典"
            for group in pool.map(batch, jobs):
                rows.extend(group)
                progress(f"  {mode}  {len(rows)}/{2*args.pairs} 场")
            scores = [r["result"] for r in rows]
            summary["items" if items else "classic"] = Score(
                wins=scores.count(1),
                losses=scores.count(-1),
                draws=scores.count(0),
                win_rate=scores.count(1) / len(rows),
            )
    return summary


def revision(path):
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=path, stderr=subprocess.DEVNULL, text=True
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def run(args) -> ModelResult | Comparison:
    start = monotonic()
    args.run.mkdir(parents=True)
    root = Path(__file__).resolve().parent
    config = dict(
        vars(args),
        trainer_commit=revision(root),
        game_commit=revision(args.game),
        torch_version=torch.__version__,
        python=sys.version,
    )
    (args.run / "config.json").write_text(json.dumps(config, default=str, indent=2))
    torch.set_num_threads(2)
    torch.manual_seed(args.seed)
    with tempfile.TemporaryDirectory(prefix="shooting-policies-") as tmp:
        args.staged = Path(tmp) / "game"
        progress("正在构建游戏副本并导入资源")
        prepare_game(
            args.godot, args.game, args.staged, args.run, training=args.task == "train"
        )
        candidates = args.models or [train(args)]
        results: dict[str, ModelResult] = {}
        for label, model in zip(("待测", "参照"), candidates):
            progress(f"评估 {model.name}，对手为 {args.opponent or '困难电脑'}")
            folder = args.run / "evaluation"
            if len(candidates) > 1:
                folder /= "candidate" if label == "待测" else "baseline"
            scores = evaluate(args, model, folder)
            results[label] = ModelResult(
                classic=scores["classic"],
                items=scores["items"],
                path=str(model),
                sha256=hashlib.sha256(model.read_bytes()).hexdigest(),
            )
    candidate = results["待测"]
    seconds = round(monotonic() - start, 2)
    result: ModelResult | Comparison
    if len(candidates) > 1:
        delta = {
            mode: 100 * (candidate[mode]["win_rate"] - results["参照"][mode]["win_rate"])
            for mode in ("classic", "items")
        }
        result = Comparison(models=results, delta_pp=delta, seconds=seconds)
    else:
        candidate["seconds"] = seconds
        result = candidate
    (args.run / "summary.json").write_text(json.dumps(result, indent=2))
    return result
