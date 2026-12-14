"""Predict where incoming and returning shells and candidate driving actions can meet."""

import math

import torch

from bank_shots import BankShots


class ReturnDriver(BankShots):
    times: torch.Tensor
    gear: torch.Tensor
    turn: torch.Tensor

    trajectory_segments = 4
    near_self_limit = 430

    def __init__(self, model, strength=1.7, dodge_strength=9.0):
        super().__init__(model, strength)
        self.dodge_strength = dodge_strength
        # Freeze C0 float32 trig constants across CPU math libraries.
        self.sin_offsets = torch.tensor(
            [
                [
                    -0.052335959,
                    0.0,
                    0.052335959,
                    -0.20791170,
                    0.20791170,
                    -0.40673664,
                    0.40673664,
                    -0.58778524,
                    0.58778524,
                    -0.74314487,
                    0.74314487,
                ]
            ]
        )
        self.cos_offsets = torch.tensor(
            [
                [
                    0.99862957,
                    1.0,
                    0.99862957,
                    0.97814763,
                    0.97814763,
                    0.91354549,
                    0.91354549,
                    0.80901694,
                    0.80901694,
                    0.66913056,
                    0.66913056,
                ]
            ]
        )
        self.register_buffer(
            "times",
            torch.arange(1, 25, dtype=torch.float32).reshape(1, 1, -1) * 0.05,
            persistent=False,
        )
        self.register_buffer(
            "gear",
            torch.tensor([-1.0, 0.0, 1.0]).repeat_interleave(3).reshape(1, 9, 1),
            persistent=False,
        )
        self.register_buffer(
            "turn",
            torch.tensor([-1.0, 0.0, 1.0]).repeat(3).reshape(1, 9, 1),
            persistent=False,
        )

    def flights(self, board, start_x, start_y, heading, vertical, horizontal):
        balls = board[:, 70:190].reshape(-1, 20, 6)
        # Keep every occupied slot, including simultaneous incoming and returning shots.
        active = balls[:, :, 5] > 0.5
        local_x, local_y = balls[:, :, 0] * 1152, balls[:, :, 1] * 1152
        cos, sin = heading.cos(), heading.sin()
        x = start_x + local_x * cos - local_y * sin
        y = start_y + local_x * sin + local_y * cos
        dx = balls[:, :, 2] * cos - balls[:, :, 3] * sin
        dy = balls[:, :, 2] * sin + balls[:, :, 3] * cos
        flown = torch.zeros_like(x)
        elapsed = self.times * 330
        px = torch.zeros_like(x.unsqueeze(2) + self.times)
        py = torch.zeros_like(px)
        predicted = torch.zeros_like(px, dtype=torch.bool)
        for _ in range(4):
            distance, vertical_hit = self.wall_distance(
                x, y, dx, dy, vertical, horizontal
            )
            travel = elapsed - flown.unsqueeze(2)
            segment = (
                (travel >= 0) & (travel < distance.unsqueeze(2)) & active.unsqueeze(2)
            )
            px = torch.where(segment, x.unsqueeze(2) + dx.unsqueeze(2) * travel, px)
            py = torch.where(segment, y.unsqueeze(2) + dy.unsqueeze(2) * travel, py)
            predicted = predicted | segment
            distance = distance.clamp_max(800)
            x = x + dx * (distance - 0.07)
            y = y + dy * (distance - 0.07)
            flown = flown + distance
            dx = torch.where(vertical_hit, -dx, dx)
            dy = torch.where(vertical_hit, dy, -dy)
        return px, py, predicted

    def hull_paths(self, board, start_x, start_y, heading, vertical, horizontal):
        steer = heading.unsqueeze(2) + self.turn * math.pi * self.times.clamp_max(0.25)
        top = torch.where(self.gear > 0, 145.0, 110.0) * (
            1 + 0.8 * board[:, 6:7].unsqueeze(2)
        )
        desired = self.gear * top
        speed = board[:, 0:1].unsqueeze(2) * 145
        accel = torch.where(self.gear == 0, 1100.0, 900.0)
        limit = accel * self.times
        speed = speed + torch.maximum(torch.minimum(desired - speed, limit), -limit)
        ox = (steer.cos() * speed * 0.05).cumsum(2)
        oy = (steer.sin() * speed * 0.05).cumsum(2)

        # Clamp predictions at nearby walls. The real tank still follows Godot's collision rules.
        end_x, end_y = ox[:, :, -1], oy[:, :, -1]
        distance = (end_x.square() + end_y.square() + 0.001).sqrt()
        wall, _ = self.wall_distance(
            start_x.expand_as(end_x),
            start_y.expand_as(end_y),
            end_x / distance,
            end_y / distance,
            vertical,
            horizontal,
            26.0,
        )
        travelled = (ox.square() + oy.square() + 0.001).sqrt()
        fraction = ((wall.unsqueeze(2) - 1).clamp_min(0) / travelled).clamp_max(1)
        return (
            start_x.unsqueeze(2) + ox * fraction,
            start_y.unsqueeze(2) + oy * fraction,
        )

    def adjustment(self, board):
        ballistic = super().adjustment(board)
        start_x = board[:, 37:38] * 1056
        start_y = board[:, 38:39] * 864
        heading = board[:, 39:40] * (2 * math.pi)
        vertical, horizontal = self.maze_walls(board)
        bx, by, active = self.flights(
            board, start_x, start_y, heading, vertical, horizontal
        )
        tx, ty = self.hull_paths(board, start_x, start_y, heading, vertical, horizontal)
        distance = (
            (tx.unsqueeze(2) - bx.unsqueeze(1)).square()
            + (ty.unsqueeze(2) - by.unsqueeze(1)).square()
            + 0.001
        ).sqrt()
        # Prefer clearance, then time to contact when no trajectory is safe.
        urgency = 1 - 0.40 * self.times.unsqueeze(1)
        severity = ((36 - distance) / 12).clamp(0, 1.5) * urgency
        severity = severity * active.unsqueeze(1)
        worst = severity.amax(dim=(2, 3))
        penalty = (worst - worst.amin(dim=1, keepdim=True)) * self.dodge_strength
        movement = penalty.unsqueeze(2).expand(-1, -1, 2).reshape(-1, 18)
        return ballistic - movement
