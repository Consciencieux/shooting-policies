"""Single-stream PPO training algorithm."""
import math
from time import monotonic

import numpy as np
import torch
import torch.nn.functional as F

from tankdriver.experiment import PPO


LEARNING_RATE = 1.8e-4
CRITIC_WARMUP_RATE = 1e-3
CRITIC_WARMUP_EPOCHS = 3
# Must stay equal to MatchRollouts.SamplingTemperature. Both log-probability sites below use it, so
# the PPO ratio describes the distribution that actually sampled the rollout. Export still writes
# raw logits; greedy play only ranks them, so this scale does not change evaluation.
SAMPLING_TEMPERATURE = 0.35


def discounted_returns(reward, end):
    rewards = reward.detach().cpu().numpy().astype(np.float32, copy=False)
    terminals = end.detach().cpu().numpy()
    returns = np.empty_like(rewards)
    next_return = 0.0
    for index in reversed(range(len(rewards))):
        next_return = float(rewards[index]) + PPO.discount * next_return * (1.0 - float(terminals[index]))
        returns[index] = next_return
    return torch.from_numpy(returns)


def warmup_critic(model, data, epochs=CRITIC_WARMUP_EPOCHS):
    """Fit the value head on the first rollout before any policy update.

    Features come from the frozen trunk and only the critic parameters are optimized, so the
    actor starts from the imitation weights. Without this the first PPO pass assigns advantages
    from an untrained critic.
    """
    x, _, reward, end = data
    if not len(x):
        raise RuntimeError("Critic warmup received no decision frames")
    with torch.no_grad():
        features = torch.cat([model.features(part) for part in x.split(512)])
        returns = discounted_returns(reward, end)
    optimizer = torch.optim.Adam(model.critic.parameters(), lr=CRITIC_WARMUP_RATE)
    steps = max(1, math.ceil(len(features) / PPO.batch_size))
    for epoch in range(epochs):
        total = 0.0
        for indices in torch.randperm(len(features)).split(PPO.batch_size):
            loss = F.mse_loss(model.value(features[indices]).ravel(), returns[indices])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total += float(loss.detach())
        print(
            f"Critic 预热 {epoch + 1}/{epochs}，平均损失 {total / steps:.4f}",
            flush=True,
        )


def prepare_advantages(model, data):
    x, action, reward, end = data
    if not len(x):
        raise RuntimeError("PPO rollout contains no decision frames")
    with torch.no_grad():
        features = torch.cat([model.features(part) for part in x.split(512)])
        value = model.value(features).squeeze(-1)
        old = (model.logits(features) / SAMPLING_TEMPERATURE).log_softmax(-1).gather(
            1, action.long()[:, None],
        ).ravel()
        advantages = np.zeros(len(x), np.float32)
        values = value.numpy()
        terminal = end.numpy()
        rewards = reward.numpy()
        accumulator = next_value = 0.0
        for index in reversed(range(len(x))):
            live = 1.0 - terminal[index]
            delta = rewards[index] + PPO.discount * next_value * live - values[index]
            accumulator = delta + PPO.discount * PPO.gae_lambda * accumulator * live
            advantages[index] = accumulator
            next_value = values[index]
        advantage = torch.from_numpy(advantages)
        returns = advantage + value
    advantage = (advantage - advantage.mean()) / (advantage.std() + 1e-6)
    return {"x": x, "action": action.long(), "old": old, "advantage": advantage, "returns": returns}


def ppo(model, optimizer, data, board=None, entropy_weight=PPO.entropy_start):
    started = monotonic()
    group = prepare_advantages(model, data)
    total_frames = len(group["x"])
    steps = max(4, math.ceil(total_frames / PPO.batch_size))
    planned_updates = PPO.epochs * steps
    if board:
        board.open("策略更新 (PPO)", [("ppo", "训练批次", f"{total_frames} 个决策帧", planned_updates)])

    total_loss = 0.0
    total_entropy = 0.0
    actual_updates = 0
    kl_early_stop = False
    try:
        for epoch in range(PPO.epochs):
            perm = torch.randperm(total_frames)
            epoch_kls = []
            for step in range(steps):
                start = (step * PPO.batch_size) % total_frames
                indices = perm[start:start + PPO.batch_size]
                if len(indices) < PPO.batch_size and total_frames >= PPO.batch_size:
                    extra = perm[:PPO.batch_size - len(indices)]
                    indices = torch.cat((indices, extra))

                x = group["x"][indices]
                action = group["action"][indices]
                old = group["old"][indices]
                advantage = group["advantage"][indices]
                returns = group["returns"][indices]

                features = model.features(x)
                distribution = torch.distributions.Categorical(
                    logits=model.logits(features) / SAMPLING_TEMPERATURE,
                )
                log_prob = distribution.log_prob(action)
                entropy = distribution.entropy().mean()
                approx_kl = (old - log_prob).detach().mean()
                ratio = (log_prob - old).exp()
                policy_loss = -torch.minimum(
                    ratio * advantage,
                    ratio.clamp(1.0 - PPO.clip, 1.0 + PPO.clip) * advantage,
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
                total_loss += float(loss.detach())
                total_entropy += float(entropy.detach())
                epoch_kls.append(float(approx_kl))
                if board:
                    board.set("ppo", epoch * steps + step + 1, f"第 {epoch + 1}/{PPO.epochs} 轮")

            mean_kl = sum(epoch_kls) / max(1, len(epoch_kls))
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

    elapsed = monotonic() - started
    print(
        f"策略更新完成，共 {actual_updates} 批次，平均损失 {total_loss / max(1, actual_updates):.4f}，"
        f"mean_entropy {total_entropy / max(1, actual_updates):.4f}，KL早停 {'是' if kl_early_stop else '否'}，"
        f"entropy_weight {entropy_weight:.4f}，耗时 {elapsed:.1f} 秒",
        flush=True,
    )
    return {
        "sampled_decisions": total_frames,
        "optimizer_updates": actual_updates,
        "update_decisions": actual_updates * PPO.batch_size,
        "mean_entropy": total_entropy / max(1, actual_updates),
        "kl_early_stop": kl_early_stop,
        "duration_sec": round(elapsed, 2),
    }
