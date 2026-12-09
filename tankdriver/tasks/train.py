"""Train one Driver policy from demonstrations and balanced PPO rollouts."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import math
import os
from pathlib import Path
import shutil
import sys
import tempfile
from time import monotonic

import numpy as np
import torch
import torch.nn.functional as F

from tankdriver.arena import Scenario, evaluate, evaluate_builtin, prepare_game, rollout
from tankdriver.experiment import (
    DEFAULT_WORKERS, PPO, add_budget, file_reference, record_ppo, record_run,
    save_selected, set_budget,
)
from tankdriver.paths import ROOT
from tankdriver.policy import Driver, RECORD, export
from tankdriver.progress import Progress, Tally


LEARNING_RATE = .00018
IMITATION_EPOCHS = (16, 12)
SELECTION_SEED = 4_000_000
SELECTION_PAIRS = 8
MAX_HISTORY = 8
SAMPLING_QUOTAS = {
    "history": .40,
    "offensive": .20,
    "fixed": .20,
    "dodge": .20,
}
FIXED_OPPONENTS = ("guard", "ambush")
MODES = (("classic", False), ("items", True))


def default_game():
    if os.getenv("GAME"):
        return Path(os.environ["GAME"])
    sibling = ROOT.parent / "Tank-Trouble"
    if (sibling / "TankGame.csproj").is_file():
        return sibling
    return ROOT.parent.parent / "Development" / "Tank-Trouble"


def default_godot():
    if os.getenv("GODOT"):
        return os.environ["GODOT"]
    if sys.platform == "darwin" and not shutil.which("godot"):
        bundle = Path("/Applications/Godot_mono.app/Contents/MacOS/Godot")
        if bundle.is_file():
            return str(bundle)
    return "godot"


def load_samples(paths):
    records = np.concatenate([np.fromfile(path, dtype=RECORD) for path in paths])
    if not len(records):
        raise RuntimeError("Training received no decisions")
    names = RECORD.names
    if names is None:
        raise RuntimeError("Training record layout is missing field names")
    return tuple(torch.from_numpy(records[name].copy()) for name in names)


def concatenate(*datasets):
    return tuple(torch.cat(parts) for parts in zip(*datasets))


def distribute_pairs(scenarios, pair_count, offset=0):
    if pair_count <= 0:
        return []
    counts = [0] * len(scenarios)
    for pair in range(pair_count):
        counts[(pair + offset) % len(scenarios)] += 1
    return [(scenario, count * 2) for scenario, count in zip(scenarios, counts) if count]


def opponent_scenarios(opponent, prefix):
    return [
        Scenario(f"{prefix}-{label}", "policy", items, opponent=opponent)
        for label, items in MODES
    ]


def offensive_scenarios():
    return (
        Scenario("hard-classic", "hard", False),
        Scenario("coach-classic", "coach", False),
        Scenario("hard-items", "hard", True),
        Scenario("coach-items", "coach", True),
    )


def fixed_scenarios():
    return tuple(
        Scenario(f"{rival}-{label}", rival, items)
        for rival in FIXED_OPPONENTS
        for label, items in MODES
    )


def dodge_scenario():
    return (Scenario("dodge-mixed", "idle", drill="dodge", seconds=2),)


def unique_opponents(history, archive=None):
    paths = []
    seen = set()
    for path in [*history, *([archive] if archive else [])]:
        key = Path(path).resolve()
        if key not in seen:
            seen.add(key)
            paths.append(key)
    return paths


def history_assignments(history, archive, pair_count, offset=0):
    opponents = unique_opponents(history, archive)
    if not opponents:
        raise RuntimeError("The history opponent pool is empty")
    assignments = {}
    for pair in range(pair_count):
        path = opponents[(pair + offset) % len(opponents)]
        items = bool(pair % 2)
        key = (path, items)
        assignments[key] = assignments.get(key, 0) + 1
    rows = []
    for index, ((path, items), count) in enumerate(assignments.items()):
        label = "items" if items else "classic"
        scenario = Scenario(f"history-{index}-{label}", "policy", items, opponent=path)
        rows.append((scenario, count * 2))
    return rows


def training_assignments(category, history, archive, matches, offset):
    pairs = matches // 2
    if category == "history":
        return history_assignments(history, archive, pairs, offset)
    if category == "offensive":
        scenarios = offensive_scenarios()
    elif category == "fixed":
        scenarios = fixed_scenarios()
    elif category == "dodge":
        scenarios = dodge_scenario()
    else:
        raise ValueError(f"Unknown training category: {category}")
    return distribute_pairs(scenarios, pairs, offset)


def collect_category(args, folder, category, assignments, mode, model, seed):
    jobs = [(scenario, count, index) for index, (scenario, count) in enumerate(assignments)]
    if not jobs:
        raise RuntimeError(f"No rollout jobs for {category}")
    board = args.board
    labels = {
        "history": "历史模型",
        "offensive": "主动进攻",
        "fixed": "固定点位",
        "dodge": "混合躲弹",
        "demonstration": "示范对局",
        "dagger": "DAgger 纠偏",
    }
    title = f"{labels.get(category, category)} · {mode}"
    if board:
        board.open(title, [
            (f"job-{index}", scenario.name, scenario.rival, count)
            for scenario, count, index in jobs
        ])

    def task(entry):
        scenario, count, index = entry
        dest = folder / scenario.name
        on_progress = Tally(board, f"job-{index}", scenario.name) if board else None
        rows = rollout(
            args, dest, scenario, mode, seed + index * 10_000, count, model,
            goal=1, pairs=True, on_progress=on_progress,
            on_retry=board.log if board else None,
        )
        return dest.with_suffix(".bin"), rows

    try:
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            outputs = list(pool.map(task, jobs))
    finally:
        if board:
            board.close()
    datasets = load_samples([path for path, _ in outputs])
    return datasets, [row for _, rows in outputs for row in rows]


def cold_start_assignments(matches):
    pairs = matches // 2
    assignments = []
    assignments.extend(distribute_pairs(offensive_scenarios(), pairs))
    assignments.extend(distribute_pairs(fixed_scenarios(), pairs))
    assignments.extend(distribute_pairs(dodge_scenario(), pairs))
    return assignments


def collect_demonstrations(args, folder, seed):
    data, _ = collect_category(
        args, folder, "demonstration", cold_start_assignments(args.matches),
        "demo", None, seed,
    )
    return data


def collect_training(args, folder, model, history, iteration, mode="ppo"):
    datasets = {}
    for index, category in enumerate(SAMPLING_QUOTAS):
        assignments = training_assignments(
            category, history, args.archive, args.matches,
            offset=iteration + index,
        )
        datasets[category], _ = collect_category(
            args, folder / category, category, assignments, mode, model,
            args.seed + iteration * 40_000 + index * 3_000,
        )
    return datasets


def batches(count, size=256):
    return torch.randperm(count).split(size)


def imitate(model, data, epochs, board=None):
    x, action, _, _ = data
    if not len(x) or epochs < 1:
        raise RuntimeError("Imitation received no decisions")
    optimizer = torch.optim.Adam(model.parameters(), lr=.002)
    steps = math.ceil(len(x) / PPO.batch_size)
    if board:
        board.open("Guide 模仿预训练", [("fit", "训练批次", f"{len(x)} 个决策帧", epochs * steps)])
    final_loss = 0.
    try:
        for epoch in range(epochs):
            epoch_loss = 0.
            for step, indices in enumerate(batches(len(x)), 1):
                loss = F.cross_entropy(model.logits(model.features(x[indices])), action[indices].long(), label_smoothing=0.05)
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                epoch_loss += float(loss.detach())
                if board:
                    board.set("fit", epoch * steps + step, f"第 {epoch + 1}/{epochs} 轮")
            final_loss = epoch_loss / steps
    finally:
        if board:
            board.close()
    print(f"模仿预训练完成，共 {len(x)} 步，末轮平均损失 {final_loss:.4f}", flush=True)


def discounted_returns(reward, end):
    rewards = reward.detach().cpu().numpy().astype(np.float32, copy=False)
    terminals = end.detach().cpu().numpy()
    returns = np.empty_like(rewards)
    next_return = 0.0
    for index in reversed(range(len(rewards))):
        next_return = float(rewards[index]) + PPO.discount * next_return * (1.0 - float(terminals[index]))
        returns[index] = next_return
    return torch.from_numpy(returns)


def warmup_critic(model, datasets, epochs=3):
    feature_groups, return_groups = [], []
    with torch.no_grad():
        for x, _, reward, end in datasets.values():
            returns = discounted_returns(reward, end)
            features = torch.cat([model.features(part) for part in x.split(512)])
            feature_groups.append(features)
            return_groups.append(returns)
    features = torch.cat(feature_groups)
    returns = torch.cat(return_groups)
    optimizer = torch.optim.Adam(model.critic.parameters(), lr=0.001)
    for epoch in range(epochs):
        epoch_loss = 0.0
        count = 0
        for indices in batches(len(features)):
            loss = F.mse_loss(model.value(features[indices]).ravel(), returns[indices])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            epoch_loss += float(loss.detach())
            count += 1
        print(
            f"Critic 预热 {epoch + 1}/{epochs}，平均损失 {epoch_loss / max(1, count):.4f}",
            flush=True,
        )


def prepare_advantages(model, data):
    x, action, reward, end = data
    if not len(x):
        raise RuntimeError("PPO category contains no decision frames")
    with torch.no_grad():
        features = torch.cat([model.features(part) for part in x.split(512)])
        value = model.value(features).squeeze(-1)
        old = model.logits(features).log_softmax(-1).gather(1, action.long()[:, None]).ravel()
        advantages = np.zeros(len(x), np.float32)
        values = value.numpy()
        terminal = end.numpy()
        rewards = reward.numpy()
        accumulator = next_value = 0.
        for index in reversed(range(len(x))):
            live = 1 - terminal[index]
            delta = rewards[index] + PPO.discount * next_value * live - values[index]
            accumulator = delta + PPO.discount * PPO.gae_lambda * accumulator * live
            advantages[index] = accumulator
            next_value = values[index]
        advantage = torch.from_numpy(advantages)
        returns = advantage + value
    return {"x": x, "action": action.long(), "old": old, "advantage": advantage, "returns": returns}


def quota_counts(batch):
    counts = [int(PPO.batch_size * SAMPLING_QUOTAS[name]) for name in SAMPLING_QUOTAS]
    remainder = PPO.batch_size - sum(counts)
    order = [0, 1, 2, 3, 0]
    for extra in range(remainder):
        counts[order[(batch + extra) % len(order)]] += 1
    return counts


def ppo(model, optimizer, datasets, board=None, entropy_weight=PPO.entropy_weight):
    started = monotonic()
    names = list(SAMPLING_QUOTAS)
    groups = [prepare_advantages(model, datasets[name]) for name in names]
    total_frames = sum(len(group["x"]) for group in groups)
    for group in groups:
        advantage = group["advantage"]
        group["advantage"] = (advantage - advantage.mean()) / (advantage.std() + 1e-6)

    minimum_steps = math.ceil(total_frames / PPO.batch_size)
    steps = max(5, math.ceil(minimum_steps / 5) * 5)
    planned_updates = PPO.epochs * steps
    if board:
        board.open("策略更新 (PPO)", [("ppo", "训练批次", "按决策帧配比采样", planned_updates)])
    total_loss = 0.0
    actual_updates = 0
    used = [0, 0, 0, 0]
    try:
        for epoch in range(PPO.epochs):
            epoch_counts = [quota_counts(step) for step in range(steps)]
            index_pools = []
            for group_index, group in enumerate(groups):
                demand = sum(counts[group_index] for counts in epoch_counts)
                remaining = demand
                chunks = []
                while remaining:
                    permutation = torch.randperm(len(group["x"]))
                    take = min(remaining, len(permutation))
                    chunks.append(permutation[:take])
                    remaining -= take
                index_pools.append(torch.cat(chunks))

            offsets = [0] * len(groups)
            epoch_kls = []
            for step, counts in enumerate(epoch_counts):
                x_parts, action_parts, old_parts, advantage_parts, return_parts = [], [], [], [], []
                for group_index, (group, count) in enumerate(zip(groups, counts)):
                    offset = offsets[group_index]
                    indices = index_pools[group_index][offset:offset + count]
                    offsets[group_index] += count
                    x_parts.append(group["x"][indices])
                    action_parts.append(group["action"][indices])
                    old_parts.append(group["old"][indices])
                    advantage_parts.append(group["advantage"][indices])
                    return_parts.append(group["returns"][indices])
                order = torch.randperm(PPO.batch_size)
                x = torch.cat(x_parts)[order]
                action = torch.cat(action_parts)[order]
                old = torch.cat(old_parts)[order]
                advantage = torch.cat(advantage_parts)[order]
                returns = torch.cat(return_parts)[order]

                features = model.features(x)
                distribution = torch.distributions.Categorical(logits=model.logits(features))
                log_prob = distribution.log_prob(action)
                approx_kl = (old - log_prob).detach().mean()
                ratio = (log_prob - old).exp()
                policy_loss = -torch.minimum(
                    ratio * advantage,
                    ratio.clamp(1 - PPO.clip, 1 + PPO.clip) * advantage,
                ).mean()
                value_loss = F.mse_loss(model.value(features.detach()).ravel(), returns)
                loss = policy_loss + PPO.value_weight * value_loss - entropy_weight * distribution.entropy().mean()
                if not torch.isfinite(loss):
                    raise FloatingPointError("PPO produced a non-finite loss")
                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), PPO.max_gradient)
                optimizer.step()
                actual_updates += 1
                used = [a + b for a, b in zip(used, counts)]
                total_loss += float(loss.detach())
                epoch_kls.append(float(approx_kl))
                if board:
                    board.set("ppo", epoch * steps + step + 1, f"第 {epoch + 1}/{PPO.epochs} 轮")

            mean_kl = sum(epoch_kls) / len(epoch_kls)
            if mean_kl > 0.03:
                print(
                    f"PPO KL 早停：第 {epoch + 1}/{PPO.epochs} 轮平均 approx_kl={mean_kl:.5f} > 0.03",
                    flush=True,
                )
                break
    finally:
        if board:
            board.close()
    sampled = dict(zip(names, used))
    print(
        f"策略更新完成，共 {actual_updates} 批次，平均损失 {total_loss / actual_updates:.4f}，"
        f"entropy_weight {entropy_weight:.4f}，决策帧配额 {sampled}，耗时 {monotonic() - started:.1f} 秒",
        flush=True,
    )
    return {
        "sampled_decisions": total_frames,
        "optimizer_updates": actual_updates,
        "update_decisions": actual_updates * PPO.batch_size,
        "sampled_by_category": {name: len(datasets[name][0]) for name in names},
        "update_by_category": sampled,
    }


def dodge_rate(report):
    row = report["dodge-mixed"]
    return row["drillPassed"] / max(1, row["drillRounds"])


def guard_majority(report):
    return all(
        report[f"{rival}-{mode}"]["wins"] * 2 > report[f"{rival}-{mode}"]["matches"]
        for rival in FIXED_OPPONENTS
        for mode, _ in MODES
    )


def ranking(report, starting_dodge):
    fixed_ok = guard_majority(report)
    dodge_ok = dodge_rate(report) >= starting_dodge
    history_rows = [row for name, row in report.items() if name.startswith("history-")]
    history_wins = sum(row["wins"] for row in history_rows)
    history_matches = sum(row["matches"] for row in history_rows)
    history_rate = history_wins / max(1, history_matches)
    rule_wins = sum(
        row["wins"] for name, row in report.items()
        if not name.startswith("history-") and name != "dodge-mixed"
    )
    return (fixed_ok and dodge_ok, history_rate, report["dodge-mixed"]["drillPassed"], rule_wins)


def selection_scenarios(history, archive):
    rivals = unique_opponents(history, archive)
    history = tuple(
        scenario
        for index, path in enumerate(rivals)
        for scenario in opponent_scenarios(path, f"history-{index}")
    )
    return history + offensive_scenarios() + fixed_scenarios() + dodge_scenario()


def evaluate_selection(args, model, folder, history, archive, title):
    report = evaluate(
        args, folder, model,
        selection_scenarios(history, archive),
        SELECTION_PAIRS, SELECTION_SEED, goal=5, title=title,
    )
    return report


def report_rank(title, report, rank, selected, elapsed):
    gate = "通过" if rank[0] else "未通过"
    print(
        f"{title}  固定点位与躲弹门禁 {gate}，history 胜率 {rank[1]:.1%}，"
        f"混合躲弹 {report['dodge-mixed']['drillPassed']}/{report['dodge-mixed']['drillRounds']}，"
        f"规则对手胜场 {rank[3]}，当前最佳 {selected}，本轮耗时 {elapsed:.1f} 秒",
        flush=True,
    )


def save_checkpoint(path, model, optimizer, iteration, best_rank, selected, history,
                    baseline_report, rng):
    torch.save({
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "iteration": iteration,
        "best_rank": list(best_rank),
        "selected": str(selected.relative_to(path.parents[3])),
        "history": [str(item.relative_to(path.parents[3])) for item in history],
        "baseline_report": baseline_report,
        "rng": rng,
    }, path)


def train(args, parser):
    work = args.run / "candidate" / "work"
    work.mkdir(parents=True, exist_ok=True)
    record_run(args, "tankdriver.tasks.train", inputs={
        key: file_reference(value)
        for key, value in {
            "init": args.init, "resume": args.resume, "archive": args.archive,
        }.items() if value is not None
    } | {"demonstrations": [file_reference(path) for path in args.demo or []]},
        settings={
            "optimizer": "Adam",
            "learning_rate": LEARNING_RATE,
            "imitation_epochs": IMITATION_EPOCHS,
            "selection_seed": SELECTION_SEED,
            "selection_pairs": SELECTION_PAIRS,
            "sampling_quotas": SAMPLING_QUOTAS,
            "history_pool_size": MAX_HISTORY,
            "reward": {
                "win": 1.0, "loss": -1.0, "dodge_pass": 1.0, "dodge_hit": -1.0,
                "ppo_draw": -0.20, "full_capacity_fire": -0.03,
                "full_capacity_fire_game_cap": -0.15, "lethal_self_hit": -0.10,
            },
        })

    model = Driver()
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    warm = work / "warm.onnx"
    warm_weights = work / "warm.pt"
    start = 1

    if args.resume:
        state = torch.load(args.resume, weights_only=True)
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        torch.set_rng_state(state["rng"])
        start = state["iteration"] + 1
        best_rank = tuple(state["best_rank"])
        selected = args.run / state["selected"]
        history = [args.run / path for path in state["history"]]
        baseline_report = state["baseline_report"]
        starting_dodge = dodge_rate(baseline_report)
    else:
        if args.init:
            try:
                model.load_state_dict(torch.load(args.init, weights_only=True))
            except RuntimeError as error:
                parser.error(f"Checkpoint is incompatible with Driver: {error}")
        else:
            demonstrations = load_samples(args.demo) if args.demo else collect_demonstrations(
                args, work / "demonstrations", args.seed + 100,
            )
            imitate(model, demonstrations, IMITATION_EPOCHS[0], args.board)
            export(model, warm, demonstrations[0][0])
            corrections = collect_training(
                args, work / "dagger", warm, [warm], 0, mode="dagger",
            )
            combined = concatenate(demonstrations, *corrections.values())
            imitate(model, combined, IMITATION_EPOCHS[1], args.board)
            export(model, warm, demonstrations[0][0])

        if args.init:
            export(model, warm, torch.zeros(699))
        torch.save(model.state_dict(), warm_weights)
        history = [warm]
        baseline_report = evaluate_selection(
            args, warm, work / "selection-start", [warm], args.archive, "start",
        )
        starting_dodge = dodge_rate(baseline_report)
        best_rank = ranking(baseline_report, starting_dodge)
        selected = warm
        report_rank("start", baseline_report, best_rank, selected.relative_to(args.run), 0.)

    for iteration in range(start, args.iterations + 1):
        started = monotonic()
        print(f"\n── 第 {iteration}/{args.iterations} 轮训练 ──", flush=True)
        folder = work / f"iter-{iteration:03d}"
        folder.mkdir(parents=True, exist_ok=True)
        rollout_policy = folder / "policy.onnx"
        export(model, rollout_policy, torch.zeros(699))
        datasets = collect_training(args, folder / "rollouts", rollout_policy, history, iteration)
        if iteration == 1 and not args.resume:
            warmup_critic(model, datasets)
        if args.iterations <= 1:
            entropy_weight = PPO.entropy_weight
        else:
            progress = (iteration - 1) / (args.iterations - 1)
            entropy_weight = PPO.entropy_weight + (0.001 - PPO.entropy_weight) * progress
        metrics = ppo(model, optimizer, datasets, args.board, entropy_weight=entropy_weight)
        record_ppo(folder, metrics, args.matches)

        candidate = folder / "driver.onnx"
        candidate_weights = folder / "driver.pt"
        export(model, candidate, datasets["history"][0][0])
        torch.save(model.state_dict(), candidate_weights)
        report = evaluate_selection(
            args, candidate, folder / "selection", history, args.archive,
            f"iter-{iteration:03d}",
        )
        rank = ranking(report, starting_dodge)
        if rank > best_rank:
            selected = candidate
            best_rank = rank
            history.append(candidate)
            history = history[-MAX_HISTORY:]
        report_rank(
            f"iter-{iteration:03d}", report, rank, selected.relative_to(args.run),
            monotonic() - started,
        )
        save_checkpoint(
            folder / "resume.pt", model, optimizer, iteration, best_rank, selected,
            history, baseline_report, torch.get_rng_state(),
        )

    selected_weights = selected.with_suffix(".pt")
    save_selected(
        args.run, selected, selected_weights, "Driver",
        (work / f"iter-{iteration:03d}" for iteration in range(1, args.iterations + 1)),
        training_baseline={"dodge": {
            "drillPassed": baseline_report["dodge-mixed"]["drillPassed"],
            "drillRounds": baseline_report["dodge-mixed"]["drillRounds"],
            "survival_rate": starting_dodge,
        }},
    )


def main():
    parser = argparse.ArgumentParser(prog="train")
    parser.add_argument("--game", type=Path, default=default_game())
    parser.add_argument("--godot", default=default_godot())
    parser.add_argument("--run", type=Path)
    parser.add_argument("--demo", nargs="+", type=Path)
    add_budget(parser, default=None)
    parser.add_argument("--iterations", type=int)
    parser.add_argument("--archive", type=Path, help="Fixed ONNX opponent always retained in the training pool")
    parser.add_argument("--baseline", type=Path, help="Champion ONNX used by --benchmark")
    parser.add_argument("--workers", type=int, default=DEFAULT_WORKERS)
    parser.add_argument("--timeout", type=int, default=1800)
    parser.add_argument("--seed", type=int, default=731)
    evaluation = parser.add_mutually_exclusive_group()
    evaluation.add_argument("--benchmark", type=Path)
    evaluation.add_argument("--eval-only", type=Path)
    parser.add_argument("--hide-items", action="store_true")
    parser.add_argument("--players", choices=(2, 3, 4), type=int, default=2)
    parser.add_argument("--pairs", type=int, default=32)
    parser.add_argument("--pairs-per-job", type=int, default=4)
    parser.add_argument("--choose", action="store_true")
    initial = parser.add_mutually_exclusive_group()
    initial.add_argument("--resume", type=Path)
    initial.add_argument("--init", type=Path)
    args = parser.parse_args()

    if args.run is None:
        args.run = args.resume.resolve().parents[3] if args.resume else Path("runs/pilot")
    args.run = args.run.resolve()
    args.game = args.game.resolve()
    args.run.mkdir(parents=True, exist_ok=True)

    if args.baseline and not args.benchmark:
        parser.error("--baseline requires --benchmark")
    if args.hide_items and not args.eval_only:
        parser.error("--hide-items requires --eval-only")
    if args.benchmark:
        for path in (args.benchmark, args.baseline):
            if path is not None and not path.is_file():
                parser.error(f"Model file not found: {path}")
        if min(args.workers, args.timeout) <= 0:
            parser.error("--workers and --timeout must be positive")
        if not (args.game / "TankGame.csproj").is_file():
            parser.error(f"Tank Trouble source not found in {args.game}. Set --game.")
        args.godot = shutil.which(args.godot) or args.godot
        args.board = Progress()
        from tankdriver.tasks.benchmark import run_benchmark
        raise SystemExit(0 if run_benchmark(args, args.benchmark, args.baseline) else 1)

    if args.resume:
        metadata_path = args.run / "metadata.json"
        if not metadata_path.is_file():
            parser.error(f"Resume metadata not found: {metadata_path}")
        previous = json.loads(metadata_path.read_text(encoding="utf-8"))["arguments"]
        args.preset = args.preset or previous["preset"]
        args.matches = args.matches if args.matches is not None else previous["matches"]
        args.iterations = args.iterations if args.iterations is not None else previous["iterations"]
        args.archive = args.archive or (Path(previous["archive"]) if previous.get("archive") else None)
    elif args.preset is None:
        args.preset = "standard" if args.init else "scratch"

    explicit_standard = args.preset == "standard" and not (args.init or args.resume or args.eval_only)
    if explicit_standard:
        parser.error("--preset standard requires --init with a trained Driver checkpoint")
    if args.preset == "scratch" and args.init:
        parser.error("--preset scratch starts from fresh weights and cannot use --init")
    if args.preset not in ("quick", "standard", "scratch"):
        parser.error("--preset must be quick, standard, or scratch")
    if args.resume is None and args.preset == "standard" and args.init is None:
        parser.error("--preset standard requires --init with a trained Driver checkpoint")

    if args.iterations is None:
        set_budget(args, "iterations")
    else:
        if args.matches is None:
            from tankdriver.experiment import PRESETS
            args.matches = PRESETS[args.preset].matches
    if min(args.iterations, args.matches, args.workers, args.timeout) <= 0 or args.matches % 2:
        parser.error("Iterations, workers and timeout must be positive; matches must be an even number")
    if min(args.pairs, args.pairs_per_job) <= 0:
        parser.error("Pairs and pairs-per-job must be positive")
    for path in (args.init, args.resume, args.archive, *(args.demo or []), args.eval_only):
        if path is not None and not path.is_file():
            parser.error(f"Input file not found: {path}")
    if args.archive:
        args.archive = args.archive.resolve()

    if not (args.resume or args.eval_only or args.init or args.demo):
        from tankdriver.panel import choose
        if args.choose:
            if choose(args) is None:
                print("已取消。")
                return
            if args.iterations is None:
                set_budget(args, "iterations")

    editor = shutil.which(args.godot)
    if not editor:
        parser.error(f"Godot .NET editor not found: {args.godot}. Set --godot or GODOT.")
    args.godot = str(Path(editor).absolute())
    if not shutil.which("dotnet"):
        parser.error("Install the .NET 11 SDK and add dotnet to PATH.")
    if not (args.game / "TankGame.csproj").is_file():
        parser.error(f"Tank Trouble source not found in {args.game}. Set --game.")

    args.board = Progress()
    torch.set_num_threads(2)
    torch.manual_seed(args.seed)

    if args.eval_only:
        with tempfile.TemporaryDirectory(prefix="tank-diagnostic-") as temporary:
            args.staged = Path(temporary) / "game"
            prepare_game(args.godot, args.game, args.staged, args.run / "diagnostic")
            evaluate_builtin(args, args.eval_only.resolve(), args.pairs, args.run / "diagnostic", args.players)
        return

    with tempfile.TemporaryDirectory(prefix="tank-train-") as temporary:
        args.staged = Path(temporary) / "game"
        args.board.open("准备游戏环境", [
            ("copy", "游戏副本", "复制源码", 1),
            ("build", "游戏副本", "编译 .NET 11", 1),
            ("import", "Godot", "导入资源", 1),
        ])
        try:
            prepare_game(
                args.godot, args.game, args.staged, args.run / "candidate" / "work",
                on_step=lambda step: args.board.set(step, 1, "完成"),
            )
        finally:
            args.board.close()
        train(args, parser)


if __name__ == "__main__":
    main()
