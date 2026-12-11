"""Warm-start the Driver on scripted demonstration decisions."""
from time import monotonic

import torch
import torch.nn.functional as F

IMITATION_EPOCHS = (16, 12)
IMITATION_RATE = 2e-3
IMITATION_BATCH = 256
LABEL_SMOOTHING = 0.15


def mean_entropy(model, x, batch=2048):
    """Average Shannon entropy (nats) of the 18-action distribution over the given boards."""
    total, count = 0.0, 0
    with torch.no_grad():
        for start in range(0, len(x), batch):
            chunk = x[start:start + batch]
            probabilities = torch.softmax(model(chunk), dim=-1)
            heads = -(probabilities * probabilities.clamp_min(1e-8).log()).sum(dim=-1)
            total += float(heads.sum())
            count += len(chunk)
    return total / max(1, count)


def imitate(model, data, epochs, board=None):
    """Fit drive/turn/press heads to the recorded action labels."""
    x, action = data[0], data[1]
    if not len(x):
        raise RuntimeError("Imitation received no decisions")
    started = monotonic()
    optimizer = torch.optim.Adam(model.parameters(), lr=IMITATION_RATE)
    labels = action.long()
    targets = (labels // 6, labels // 2 % 3, labels % 2)
    steps = max(1, -(-len(x) // IMITATION_BATCH))
    if board:
        board.open("模仿热身", [("fit", "训练批次", f"共 {epochs} 轮", epochs * steps)])
    last_loss = 0.0
    try:
        for epoch in range(epochs):
            total = 0.0
            for step, indices in enumerate(torch.randperm(len(x)).split(IMITATION_BATCH), 1):
                heads = model.heads(model.features(x[indices]))
                loss = sum(
                    F.cross_entropy(head, target[indices], label_smoothing=LABEL_SMOOTHING)
                    for head, target in zip(heads, targets)
                )
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                total += float(loss.detach())
                if board:
                    board.set("fit", epoch * steps + step, f"第 {epoch + 1}/{epochs} 轮")
            last_loss = total / steps
    finally:
        if board:
            board.close()
    entropy = mean_entropy(model, x)
    print(
        f"模仿热身完成，共 {len(x)} 步，{epochs} 轮，末轮平均损失 {last_loss:.4f}，"
        f"18 动作平均熵 {entropy:.4f}，耗时 {monotonic() - started:.1f} 秒",
        flush=True,
    )
