"""Policy and critic for Tank Trouble's fixed-size board contract."""
from typing import cast
from math import pi, tau

import numpy as np
import torch
from torch import nn

WIDTH, ACTIONS = 699, 18
CONTRACT = "tank-trouble.board699.actions18"
RECORD = np.dtype([("board", "<f4", WIDTH), ("action", "<i4"), ("reward", "<f4"), ("end", "<i4")])


class Forecast(nn.Module):
    CELL = 96.0
    HORIZON = 1.2
    SHOT_SPEED = 330.0
    SHOT_CLEARANCE = 8.0

    def __init__(self):
        super().__init__()
        vy, vx = torch.meshgrid(
            torch.arange(9, dtype=torch.float32),
            torch.arange(12, dtype=torch.float32),
            indexing="ij",
        )
        hy, hx = torch.meshgrid(
            torch.arange(10, dtype=torch.float32),
            torch.arange(11, dtype=torch.float32),
            indexing="ij",
        )
        self.register_buffer("vx", vx * self.CELL, persistent=False)
        self.register_buffer("vy", vy * self.CELL, persistent=False)
        self.register_buffer("hx", hx * self.CELL, persistent=False)
        self.register_buffer("hy", hy * self.CELL, persistent=False)
        self.register_buffer("times", torch.arange(1, 17, dtype=torch.float32) * 0.075, persistent=False)
        self.register_buffer(
            "drive",
            torch.tensor([-1.0, 0.0, 1.0]).repeat_interleave(3)[None, :, None],
            persistent=False,
        )
        self.register_buffer(
            "turn",
            torch.tensor([-1.0, 0.0, 1.0]).repeat(3)[None, :, None],
            persistent=False,
        )
        self.register_buffer("spread", torch.tensor([0.0, -0.5, 0.5])[None, None, :], persistent=False)

    @staticmethod
    def walls(board):
        grid = board[:, 204:].reshape(-1, 5, 9, 11) > 0.5
        east, south, west, north = grid[:, 1], grid[:, 2], grid[:, 3], grid[:, 4]
        vertical = torch.cat(
            (
                torch.ones_like(east[:, :, :1]),
                ~(east[:, :, :-1] & west[:, :, 1:]),
                torch.ones_like(east[:, :, :1]),
            ),
            dim=2,
        )
        horizontal = torch.cat(
            (
                torch.ones_like(south[:, :1, :]),
                ~(south[:, :-1, :] & north[:, 1:, :]),
                torch.ones_like(south[:, :1, :]),
            ),
            dim=1,
        )
        return vertical, horizontal

    def wall_hit(self, x, y, dx, dy, walls, clearance):
        vertical, horizontal = walls
        xq, yq = x[..., None, None], y[..., None, None]
        dxq, dyq = dx[..., None, None], dy[..., None, None]
        length = torch.sqrt(dxq.square() + dyq.square())
        safe_dx = torch.where(dxq.abs() > 1e-8, dxq, torch.ones_like(dxq))
        safe_dy = torch.where(dyq.abs() > 1e-8, dyq, torch.ones_like(dyq))

        vx = self.vx.to(dtype=x.dtype).view(1, 1, 9, 12)
        vy = self.vy.to(dtype=x.dtype).view(1, 1, 9, 12)
        tx = (vx - torch.sign(dxq) * clearance - xq) / safe_dx
        vertical_y = yq + dyq * tx
        valid_vertical = (
            vertical[:, None, :, :]
            & (tx > 0.001)
            & (vertical_y >= vy - clearance)
            & (vertical_y <= vy + self.CELL + clearance)
            & (dxq.abs() > 1e-8)
        )
        vertical_distance = torch.where(
            valid_vertical,
            tx * length,
            torch.full_like(tx, float("inf")),
        ).flatten(2).amin(dim=-1)

        hx = self.hx.to(dtype=x.dtype).view(1, 1, 10, 11)
        hy = self.hy.to(dtype=x.dtype).view(1, 1, 10, 11)
        ty = (hy - torch.sign(dyq) * clearance - yq) / safe_dy
        horizontal_x = xq + dxq * ty
        valid_horizontal = (
            horizontal[:, None, :, :]
            & (ty > 0.001)
            & (horizontal_x >= hx - clearance)
            & (horizontal_x <= hx + self.CELL + clearance)
            & (dyq.abs() > 1e-8)
        )
        horizontal_distance = torch.where(
            valid_horizontal,
            ty * length,
            torch.full_like(ty, float("inf")),
        ).flatten(2).amin(dim=-1)

        distance = torch.minimum(vertical_distance, horizontal_distance)
        hit_vertical = torch.isfinite(vertical_distance) & (vertical_distance <= horizontal_distance)
        return distance, hit_vertical

    def paths(self, x, y, dx, dy, present, walls):
        samples = self.times.to(device=x.device, dtype=x.dtype).view(1, 1, 16) * self.SHOT_SPEED
        origin_x, origin_y = x, y
        travelled = torch.zeros_like(x)
        visible = torch.zeros_like(samples + x.unsqueeze(-1), dtype=torch.bool)
        px = torch.zeros_like(samples + x.unsqueeze(-1))
        py = torch.zeros_like(px)
        present = present.bool()

        for bounce in range(5):
            wall_distance, vertical_hit = self.wall_hit(
                origin_x, origin_y, dx, dy, walls, self.SHOT_CLEARANCE
            )
            segment_end = travelled + wall_distance
            in_segment = (
                present.unsqueeze(-1)
                & (samples >= travelled.unsqueeze(-1) - 1e-5)
                & (samples <= segment_end.unsqueeze(-1) + 1e-5)
            )
            segment_distance = (samples - travelled.unsqueeze(-1)).clamp_min(0)
            px = torch.where(
                in_segment & ~visible,
                origin_x.unsqueeze(-1) + dx.unsqueeze(-1) * segment_distance,
                px,
            )
            py = torch.where(
                in_segment & ~visible,
                origin_y.unsqueeze(-1) + dy.unsqueeze(-1) * segment_distance,
                py,
            )
            visible = visible | in_segment

            if bounce < 4:
                has_wall = present & torch.isfinite(wall_distance)
                advance = torch.where(has_wall, wall_distance, torch.zeros_like(wall_distance))
                origin_x = origin_x + dx * advance
                origin_y = origin_y + dy * advance
                dx = torch.where(has_wall & vertical_hit, -dx, dx)
                dy = torch.where(has_wall & ~vertical_hit, -dy, dy)
                travelled = travelled + advance
                present = has_wall

        return px, py, visible

    def motion(self, board, x, y, facing, walls):
        drive = self.drive[..., 0]
        turn = self.turn[..., 0]
        angle = facing[:, None].expand(-1, 9)
        position_x = x[:, None].expand(-1, 9)
        position_y = y[:, None].expand(-1, 9)
        speed = board[:, 0:1].expand(-1, 9) * 145.0
        boost = 1.0 + 0.8 * (board[:, 6:7] > 0.5).to(board.dtype)
        target_speed = torch.where(
            drive > 0,
            145.0 * boost,
            torch.where(drive < 0, -110.0 * boost, torch.zeros_like(speed)),
        )
        rate = torch.where(drive == 0, 1100.0, 900.0)
        path_x, path_y, path_facing = [], [], []

        dt = 0.075
        for step in range(1, 17):
            turn_dt = max(0.0, min(0.25, step * dt) - (step - 1) * dt)
            angle = angle + turn * pi * turn_dt
            speed = speed + (target_speed - speed).clamp(-rate * dt, rate * dt)
            dx = torch.cos(angle) * speed * dt
            dy = torch.sin(angle) * speed * dt
            wall, _ = self.wall_hit(position_x, position_y, dx, dy, walls, 26.0)
            travelled = torch.sqrt(dx.square() + dy.square()).clamp_min(1e-6)
            fraction = ((wall - 1.0).clamp_min(0.0) / travelled).clamp_max(1.0)
            position_x = position_x + dx * fraction
            position_y = position_y + dy * fraction
            path_x.append(position_x)
            path_y.append(position_y)
            path_facing.append(angle)

        return (
            torch.stack(path_x, dim=-1),
            torch.stack(path_y, dim=-1),
            torch.stack(path_facing, dim=-1),
        )

    def first_hit(self, collision, shield):
        collision = torch.where(
            torch.isfinite(collision),
            collision,
            torch.full_like(collision, self.HORIZON),
        ).clamp(min=0.0, max=self.HORIZON)
        collision = torch.cat(
            (collision, torch.full_like(collision[..., :1], self.HORIZON)),
            dim=-1,
        )
        first_two = torch.topk(collision, k=2, dim=-1, largest=False).values
        first, second = first_two[..., 0], first_two[..., 1]
        if shield.ndim == 1:
            shield = shield.unsqueeze(-1)
        skip_first = (shield > 0) & (first <= shield)
        return torch.where(skip_first, second, first)

    @staticmethod
    def _world_points(relative, x, y, facing):
        local_x = relative[..., 0] * (12.0 * 96.0)
        local_y = relative[..., 1] * (12.0 * 96.0)
        cosine, sine = torch.cos(facing).unsqueeze(-1), torch.sin(facing).unsqueeze(-1)
        return (
            x.unsqueeze(-1) + cosine * local_x - sine * local_y,
            y.unsqueeze(-1) + sine * local_x + cosine * local_y,
        )

    def forward(self, board):
        batch = board.shape[0]
        walls = self.walls(board)
        x = board[:, 37] * (11.0 * self.CELL)
        y = board[:, 38] * (9.0 * self.CELL)
        facing = board[:, 39] * tau
        tank_x, tank_y, tank_facing = self.motion(board, x, y, facing, walls)

        shells = board[:, 70:190].reshape(batch, 20, 6)
        shell_x, shell_y = self._world_points(shells[..., :2], x, y, facing)
        cosine, sine = torch.cos(facing).unsqueeze(-1), torch.sin(facing).unsqueeze(-1)
        shell_dx = cosine * shells[..., 2] - sine * shells[..., 3]
        shell_dy = sine * shells[..., 2] + cosine * shells[..., 3]
        shell_x, shell_y, shell_visible = self.paths(
            shell_x, shell_y, shell_dx, shell_dy, shells[..., 5] > 0.5, walls
        )

        times = self.times.to(device=board.device, dtype=board.dtype).view(1, 1, 1, 16)
        incoming_distance = (
            (tank_x[:, :, None, :] - shell_x[:, None, :, :]).square()
            + (tank_y[:, :, None, :] - shell_y[:, None, :, :]).square()
        )
        incoming_mask = shell_visible[:, None, :, :].to(board.dtype)
        incoming_clearance = (
            torch.sqrt(incoming_distance) * incoming_mask
            + self.CELL * (1.0 - incoming_mask)
        ).amin(dim=(-1, -2))
        incoming_collision = (
            (incoming_distance <= 26.0 ** 2)
            & shell_visible[:, None, :, :]
        )
        incoming_times = torch.where(
            incoming_collision,
            times,
            torch.full_like(incoming_distance, self.HORIZON),
        ).amin(dim=-1)

        enemy = board[:, 40:70].reshape(batch, 3, 10)
        enemy_x, enemy_y = self._world_points(enemy[..., :2], x, y, facing)
        enemy_present = (enemy[..., 9] > 0.5) & (board[:, 49:50] > 0.5)

        burst = board[:, 7] > 0.5
        fire_angle = tank_facing[:, :, :1] + self.spread * burst.to(board.dtype)[:, None, None]
        fire_dx = torch.cos(fire_angle)
        fire_dy = torch.sin(fire_angle)
        muzzle_x = x[:, None, None].expand(-1, 9, 3)
        muzzle_y = y[:, None, None].expand(-1, 9, 3)
        muzzle_distance, _ = self.wall_hit(
            muzzle_x.reshape(batch, 27),
            muzzle_y.reshape(batch, 27),
            fire_dx.reshape(batch, 27),
            fire_dy.reshape(batch, 27),
            walls,
            self.SHOT_CLEARANCE,
        )
        open_muzzle = (muzzle_distance.reshape(batch, 9, 3) > 27.0)

        slots = torch.round(board[:, 2:3] * 5.0).clamp(0, 5)
        free_slots = 5.0 - slots
        ray_index = torch.arange(3, device=board.device).view(1, 1, 3)
        burst_ray = burst[:, None, None] & (ray_index < free_slots[:, :, None])
        single_ray = ray_index == 0
        firing_ray = burst_ray | (~burst[:, None, None] & single_ray)
        may_fire = (board[:, 1:2] < 0.06) & (slots < 5.0)
        launched = firing_ray & may_fire[:, :, None] & open_muzzle

        launch_x = muzzle_x + fire_dx * 27.0
        launch_y = muzzle_y + fire_dy * 27.0
        launched_x, launched_y, launched_visible = self.paths(
            launch_x.reshape(batch, 27),
            launch_y.reshape(batch, 27),
            fire_dx.reshape(batch, 27),
            fire_dy.reshape(batch, 27),
            launched.reshape(batch, 27),
            walls,
        )
        launched_x = launched_x.reshape(batch, 9, 3, 16)
        launched_y = launched_y.reshape(batch, 9, 3, 16)
        launched_visible = launched_visible.reshape(batch, 9, 3, 16)

        own_distance = (
            (tank_x[:, :, None, :] - launched_x).square()
            + (tank_y[:, :, None, :] - launched_y).square()
        )
        own_mask = launched_visible.to(board.dtype)
        own_clearance = (
            torch.sqrt(own_distance) * own_mask
            + self.CELL * (1.0 - own_mask)
        ).amin(dim=(-1, -2))
        own_collision = (own_distance <= 26.0 ** 2) & launched_visible
        own_times = torch.where(
            own_collision,
            times[:, :, :, :].expand(-1, 9, 3, -1),
            torch.full_like(own_distance, self.HORIZON),
        ).amin(dim=-1)
        own_times = torch.where(launched, own_times, torch.full_like(own_times, self.HORIZON))

        shield = torch.where(
            board[:, 5] > 0.5,
            board[:, 9] * 8.0,
            torch.zeros_like(board[:, 9]),
        )
        without_fire = self.first_hit(incoming_times, shield)
        with_fire = self.first_hit(torch.cat((incoming_times, own_times), dim=-1), shield)
        hit_time = torch.stack((without_fire, with_fire), dim=-1).reshape(batch, 18)
        with_fire_clearance = torch.minimum(incoming_clearance, own_clearance)
        clearance = torch.stack(
            (incoming_clearance, with_fire_clearance),
            dim=-1,
        ).reshape(batch, 18).clamp(min=0.0, max=self.CELL) / self.CELL

        aim_distance = (
            (launched_x[:, :, :, None, :] - enemy_x[:, None, None, :, None]).square()
            + (launched_y[:, :, :, None, :] - enemy_y[:, None, None, :, None]).square()
        )
        aim_collision = (
            (aim_distance <= 26.0 ** 2)
            & launched_visible[:, :, :, None, :]
            & enemy_present[:, None, None, :, None]
        )
        aim_sample_times = times.unsqueeze(3).expand(batch, 9, 3, 3, -1)
        aim_times = torch.where(
            aim_collision,
            aim_sample_times,
            torch.full_like(aim_distance, self.HORIZON),
        ).amin(dim=-1)
        aim = aim_times.amin(dim=-1).amin(dim=-1)
        aim = torch.where(board[:, 49:50] > 0.5, aim, torch.full_like(aim, self.HORIZON))
        return torch.cat((hit_time.clamp_max(self.HORIZON) / self.HORIZON, clearance, 1.0 - aim / self.HORIZON), dim=1)


class Driver(nn.Module):
    def __init__(self):
        super().__init__()
        self.forecast = Forecast()
        self.map = nn.Sequential(
            nn.Conv2d(5, 8, 3, padding=1),
            nn.SiLU(),
            nn.Flatten(),
            nn.Linear(792, 48),
        )
        self.shell = nn.Sequential(
            nn.Linear(5, 24),
            nn.SiLU(),
            nn.Linear(24, 12),
        )
        self.body = nn.Sequential(
            nn.Linear(40 + 30 + 14 + 48 + 60 + 45, 192),
            nn.LayerNorm(192),
            nn.SiLU(),
            nn.Linear(192, 128),
            nn.SiLU(),
        )
        self.move_head = nn.Linear(128, 9)
        self.fire_head = nn.Linear(128, 1)
        self.motion_forecast = nn.Linear(2, 1, bias=False)
        self.fire_forecast = nn.Linear(3, 1, bias=False)
        self.critic = nn.Sequential(
            nn.Linear(128 + 45, 64),
            nn.SiLU(),
            nn.Linear(64, 1),
        )

    def features(self, board):
        batch = board.shape[0]
        maze = self.map(board[:, 204:].reshape(-1, 5, 9, 11))
        shells = board[:, 70:190].reshape(batch, 20, 6)
        shell_distance = shells[..., :2].square().sum(dim=-1)
        shell_distance = torch.where(
            shells[..., 5] > 0.5,
            shell_distance,
            torch.full_like(shell_distance, float("inf")),
        )
        nearest = torch.topk(shell_distance, k=5, dim=-1, largest=False).indices
        selected = torch.gather(shells, 1, nearest.unsqueeze(-1).expand(-1, -1, 6))
        shell_mask = (selected[..., 5:6] > 0.5).to(board.dtype)
        shell_features = (self.shell(selected[..., :5]) * shell_mask).flatten(1)
        forecast = self.forecast(board)
        hidden = self.body(torch.cat(
            (
                board[:, :40],
                board[:, 40:70].reshape(batch, 30),
                board[:, 190:204],
                maze,
                shell_features,
                forecast,
            ),
            dim=1,
        ))
        return torch.cat((hidden, forecast), dim=1)

    def logits(self, features):
        hidden = features[:, :128]
        forecast = features[:, 128:]
        hit_time = forecast[:, :18].reshape(-1, 9, 2)
        clearance = forecast[:, 18:36].reshape(-1, 9, 2)
        aim = forecast[:, 36:45]

        motion_terms = torch.stack((hit_time[..., 0], clearance[..., 0]), dim=-1)
        move_logits = self.move_head(hidden) + self.motion_forecast(motion_terms).squeeze(-1)

        fire_terms = torch.stack(
            (
                aim,
                hit_time[..., 0] - hit_time[..., 1],
                clearance[..., 0] - clearance[..., 1],
            ),
            dim=-1,
        )
        fire_delta = self.fire_head(hidden) + self.fire_forecast(fire_terms).squeeze(-1)
        return torch.stack((move_logits, move_logits + fire_delta), dim=-1).reshape(-1, ACTIONS)

    def value(self, features):
        return self.critic(features)

    def forward(self, board):
        return self.logits(self.features(board))


def export(model, path, sample):
    import onnx
    import onnxruntime as ort
    model.eval()
    model.cpu()
    sample = sample.detach().cpu().reshape(-1, WIDTH).contiguous()
    torch.onnx.export(model, (sample,), str(path), input_names=["board"], output_names=["actions"],
                      opset_version=17, dynamo=False, external_data=False,
                      dynamic_axes={"board": {0: "batch"}, "actions": {0: "batch"}})
    graph = onnx.load(path)
    onnx.helper.set_model_props(graph, {"contract": CONTRACT})
    onnx.checker.check_model(graph)
    onnx.save(graph, path)
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = opts.inter_op_num_threads = 1
    session = ort.InferenceSession(str(path), opts, providers=["CPUExecutionProvider"])
    with torch.no_grad():
        predicted = cast(np.ndarray, session.run(None, {"board": sample.numpy()})[0])
        np.testing.assert_allclose(predicted, model(sample).numpy(), atol=2e-5, rtol=2e-5)
