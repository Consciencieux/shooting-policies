import numpy as np
import torch
import torch.nn.functional as F


def mix(*sets):
    return tuple(torch.cat(parts) for parts in zip(*sets))


def imitate(model, data, epochs):
    board, action, _, _ = data
    optimizer = torch.optim.AdamW(model.parameters(), lr=.0012)
    weights = torch.tensor([1.55 if i < 6 else 1. for i in range(18)])
    weights[1::2] *= 2.25
    for epoch in range(epochs):
        model.train()
        for index in torch.randperm(len(board)).split(512):
            output = model(board[index])
            loss = F.cross_entropy(output, action[index].long(), weight=weights)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        if (epoch+1) % 4 == 0 or epoch+1 == epochs:
            print(f"  imitation {epoch+1}/{epochs}: {len(board)} actions, loss={loss.item():.3f}", flush=True)


def ppo(model, optimizer, data):
    model.train()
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
        for ix in torch.randperm(len(x)).split(256):
            h = model.features(x[ix])
            dist = torch.distributions.Categorical(logits=model.logits(h))
            ratio = (dist.log_prob(a[ix])-old[ix]).exp()
            policy = -torch.minimum(ratio*adv[ix], ratio.clamp(.8,1.2)*adv[ix]).mean()
            loss = policy + .5*F.mse_loss(model.value(h).ravel(), returns[ix]) - .004*dist.entropy().mean()
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), .5)
            optimizer.step()
