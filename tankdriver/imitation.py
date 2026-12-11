"""Warm-start the Driver on scripted demonstration decisions."""
from time import monotonic

import torch
import torch.nn.functional as F

IMITATION_EPOCHS = (16, 12)
IMITATION_RATE = 2e-3
IMITATION_BATCH = 256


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
                    F.cross_entropy(head, target[indices])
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
    print(
        f"模仿热身完成，共 {len(x)} 步，{epochs} 轮，末轮平均损失 {last_loss:.4f}，"
        f"耗时 {monotonic() - started:.1f} 秒",
        flush=True,
    )
