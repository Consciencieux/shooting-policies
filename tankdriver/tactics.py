"""Neural policy with geometry computed from the existing game observation."""
import torch
from torch import nn


class TacticalDriver(nn.Module):
    local_x: torch.Tensor
    local_y: torch.Tensor
    summary_scale: torch.Tensor

    def __init__(self):
        super().__init__()
        grid = torch.arange(-2, 3)
        y, x = torch.meshgrid(grid, grid, indexing="ij")
        self.register_buffer("local_x", x.reshape(-1))
        self.register_buffer("local_y", y.reshape(-1))
        self.register_buffer("summary_scale", torch.tensor([
            1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 4, 3, 1, 1, 4, 1, 1, 1, 4,
            5, 1, 1, 4, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 1, 1, 1, 1, 1,
        ], dtype=torch.float32))
        self.maze = nn.Sequential(nn.Linear(125, 64), nn.SiLU(), nn.Linear(64, 40))
        self.shots = nn.Sequential(nn.Linear(9, 36), nn.SiLU(), nn.Linear(36, 20))
        self.trunk = nn.Sequential(nn.Linear(40 + 40 + 100 + 30 + 14 + 10, 192),
                                   nn.LayerNorm(192), nn.SiLU(), nn.Linear(192, 160),
                                   nn.LayerNorm(160), nn.SiLU())
        self.actor = nn.Linear(160, 18)
        self.value = nn.Linear(160, 1)

    def features(self, board):
        raw_summary = board[:, :40]
        nearby_laser = raw_summary[:, 29:30]
        # A cosmetic laser never competes with a useful navigation goal.
        summary = torch.cat((raw_summary[:, :18], raw_summary[:, 18:30] * (1 - nearby_laser),
                             raw_summary[:, 30:]), dim=1) * self.summary_scale
        entities = board[:, 40:70]
        items = board[:, 190:204].reshape(-1, 2, 7)
        protect_effect = raw_summary[:, 5:7].sum(dim=1, keepdim=True)
        items = items * (1 - items[:, :, 5:6] * (1 - protect_effect.unsqueeze(1)))

        x = torch.floor(board[:, 37:38] * 11).long() + self.local_x
        y = torch.floor(board[:, 38:39] * 9).long() + self.local_y
        valid = (x >= 0) & (x < 11) & (y >= 0) & (y < 9)
        cell = (y.clamp(0, 8) * 11 + x.clamp(0, 10)).unsqueeze(1).expand(-1, 5, -1)
        maze = board[:, 204:].reshape(-1, 5, 99).gather(2, cell)
        maze = self.maze((maze * valid.unsqueeze(1)).flatten(1))

        balls = board[:, 70:190].reshape(-1, 20, 6)
        pos = balls[:, :, :2] * 12
        vx, vy = balls[:, :, 2:3], balls[:, :, 3:4]
        px, py = pos[:, :, :1], pos[:, :, 1:2]
        time = -(px * vx + py * vy) * (96 / 330)
        miss = px * vy - py * vx
        radius = (pos.square().sum(2, keepdim=True) + .0001).sqrt()
        rank = radius + 3 * (time < -.03) + 40 * (1 - balls[:, :, 5:6])
        closest = rank.squeeze(2).topk(4, dim=1, largest=False).indices
        raw = torch.cat((pos, balls[:, :, 2:], time.clamp(-2, 2), miss.clamp(-4, 4), radius), dim=2)
        present = balls[:, :, 5:6]
        encoded = self.shots(raw) * present
        threats = encoded.gather(1, closest.unsqueeze(2).expand(-1, -1, 20)).flatten(1)
        pooled = encoded.sum(1) / present.sum(1).clamp_min(1)

        narrow_angles = torch.stack((1 - board[:, 10], board[:, 11], 1 - board[:, 14], board[:, 15],
                                     1 - board[:, 18] * (1 - nearby_laser[:, 0]),
                                     board[:, 19] * (1 - nearby_laser[:, 0])), dim=1)
        narrow_angles = (12 * narrow_angles).clamp(-2, 2)
        enemy = entities[:, :4]
        tactical = torch.cat((narrow_angles,
                              enemy[:, :2] * 12,
                              (enemy[:, 0:1] * enemy[:, 2:3] + enemy[:, 1:2] * enemy[:, 3:4]) * 12,
                              (enemy[:, 0:1] * enemy[:, 3:4] - enemy[:, 1:2] * enemy[:, 2:3]) * 12), dim=1)
        return self.trunk(torch.cat((summary, maze, threats, pooled, entities, items.flatten(1), tactical), dim=1))

    def logits(self, features):
        return self.actor(features)

    def forward(self, board):
        return self.logits(self.features(board))


class CombinedDriver(nn.Module):
    def __init__(self, combat, items):
        super().__init__()
        self.combat = combat
        self.items = items

    def forward(self, board):
        nearby = (board[:, 20:21] < .18) & (board[:, 26:29].sum(1, keepdim=True) > 0)
        holding = board[:, 5:8].sum(1, keepdim=True) > 0
        return torch.where(nearby | holding, self.items(board), self.combat(board))

