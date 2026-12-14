import sys

import numpy as np
import torch
import torch.nn.functional as F


def mix(*sets):
    return tuple(torch.cat(parts) for parts in zip(*sets))


def imitate(model, data, epochs):
    board, action, _, _ = data
    if len(board) == 0:
        raise ValueError("模仿训练缺少样本")
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.0012)
    weights = torch.tensor([1.55 if i < 6 else 1.0 for i in range(18)])
    weights[1::2] *= 2.25
    for epoch in range(epochs):
        model.train()
        loss = None
        for index in torch.randperm(len(board)).split(512):
            output = model(board[index])
            loss = F.cross_entropy(output, action[index].long(), weight=weights)
            if not torch.isfinite(loss):
                raise FloatingPointError("模仿损失非有限，已停止更新")
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        if loss is not None and ((epoch + 1) % 4 == 0 or epoch + 1 == epochs):
            print(
                f"  模仿第 {epoch+1}/{epochs} 轮，{len(board)} 条样本，损失 {loss.item():.3f}",
                file=sys.stderr,
                flush=True,
            )


def ppo(driver, optimizer, data, target_kl=None):
    model = driver.model
    driver.train()
    x, a, reward, end = data
    with torch.no_grad():
        # Geometry is independent of trainable weights. Reuse it across PPO epochs.
        scores = torch.cat([driver.adjustment(part) for part in x.split(128)])
        features = torch.cat([model.features(part) for part in x.split(512)])
        value = model.value(features).squeeze(-1)
        old = (
            (model.logits(features) + scores)
            .log_softmax(-1)
            .gather(1, a.long()[:, None])
            .ravel()
        )
        advantages = np.zeros(len(x), np.float32)
        values, terminal, r = value.numpy(), end.numpy(), reward.numpy()
        acc = next_v = 0.0
        for i in reversed(range(len(x))):
            live = 1 - terminal[i]
            acc = r[i] + 0.995 * next_v * live - values[i] + 0.995 * 0.95 * acc * live
            advantages[i], next_v = acc, values[i]
        adv = torch.from_numpy(advantages)
        returns = adv + value
        adv = (adv - adv.mean()) / (adv.std(unbiased=len(adv) > 1) + 1e-6)
    metrics = []
    for _ in range(3):
        kl_sum = entropy_sum = clipped = 0.0
        for ix in torch.randperm(len(x)).split(256):
            h = model.features(x[ix])
            dist = torch.distributions.Categorical(logits=model.logits(h) + scores[ix])
            log_ratio = dist.log_prob(a[ix]) - old[ix]
            ratio = log_ratio.exp()
            entropy = dist.entropy()
            with torch.no_grad():
                kl_sum += (ratio - 1 - log_ratio).sum().item()
                entropy_sum += entropy.sum().item()
                clipped += ((ratio - 1).abs() > 0.2).sum().item()
            policy = -torch.minimum(
                ratio * adv[ix], ratio.clamp(0.8, 1.2) * adv[ix]
            ).mean()
            loss = (
                policy
                + 0.5 * F.mse_loss(model.value(h).ravel(), returns[ix])
                - 0.004 * entropy.mean()
            )
            if not torch.isfinite(loss):
                raise FloatingPointError("PPO 损失非有限，已停止更新")
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                model.parameters(), 0.5, error_if_nonfinite=True
            )
            optimizer.step()

        metrics.append(
            dict(
                decisions=len(x),
                kl=kl_sum / len(x),
                entropy=entropy_sum / len(x),
                clip_fraction=clipped / len(x),
            )
        )
        if target_kl is not None and metrics[-1]["kl"] > target_kl:
            break
    return metrics
