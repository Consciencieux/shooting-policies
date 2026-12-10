"""PPO and demonstration training algorithms."""
import math
from time import monotonic

import numpy as np
import torch
import torch.nn.functional as F

from tankdriver.experiment import PPO


LEARNING_RATE = .00018

IMITATION_EPOCHS = (16, 12)

SAMPLING_QUOTAS = {
    "history": .30,
    "offensive": .20,
    "fixed": .20,
    "dodge": .30,
}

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

def prepare_advantages(model, data, use_critic=True):
    x, action, reward, end = data
    if not len(x):
        raise RuntimeError("PPO category contains no decision frames")
    with torch.no_grad():
        features = torch.cat([model.features(part) for part in x.split(512)])
        old = model.logits(features).log_softmax(-1).gather(1, action.long()[:, None]).ravel()
        if use_critic:
            value = model.value(features).squeeze(-1)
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
        else:
            returns = discounted_returns(reward, end)
            advantage = returns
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
    groups = [prepare_advantages(model, datasets[name], use_critic=(name != "dodge")) for name in names]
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
    total_entropy = 0.0
    actual_updates = 0
    kl_early_stop = False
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
                entropy = distribution.entropy().mean()
                approx_kl = (old - log_prob).detach().mean()
                ratio = (log_prob - old).exp()
                policy_loss = -torch.minimum(
                    ratio * advantage,
                    ratio.clamp(1 - PPO.clip, 1 + PPO.clip) * advantage,
                ).mean()
                value_loss = F.mse_loss(model.value(features.detach()).ravel(), returns)
                loss = policy_loss + PPO.value_weight * value_loss - entropy_weight * entropy
                if not torch.isfinite(loss):
                    raise FloatingPointError("PPO produced a non-finite loss")
                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), PPO.max_gradient)
                optimizer.step()
                actual_updates += 1
                used = [a + b for a, b in zip(used, counts)]
                total_loss += float(loss.detach())
                total_entropy += float(entropy.detach())
                epoch_kls.append(float(approx_kl))
                if board:
                    board.set("ppo", epoch * steps + step + 1, f"第 {epoch + 1}/{PPO.epochs} 轮")

            mean_kl = sum(epoch_kls) / len(epoch_kls)
            if mean_kl > 0.03:
                kl_early_stop = True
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
        f"mean_entropy {total_entropy / actual_updates:.4f}，KL早停 {'是' if kl_early_stop else '否'}，"
        f"entropy_weight {entropy_weight:.4f}，决策帧配额 {sampled}，耗时 {monotonic() - started:.1f} 秒",
        flush=True,
    )
    return {
        "sampled_decisions": total_frames,
        "optimizer_updates": actual_updates,
        "update_decisions": actual_updates * PPO.batch_size,
        "mean_entropy": total_entropy / actual_updates,
        "kl_early_stop": kl_early_stop,
        "sampled_by_category": {name: len(datasets[name][0]) for name in names},
        "update_by_category": sampled,
    }
