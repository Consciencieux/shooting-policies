"""Lightweight Policy and Critic for Tank Trouble's board699.actions18 contract."""
from typing import cast

import numpy as np
import torch
from torch import nn

WIDTH, ACTIONS = 699, 18
CONTRACT = "tank-trouble.board699.actions18"
RECORD = np.dtype([("board", "<f4", WIDTH), ("action", "<i4"), ("reward", "<f4"), ("end", "<i4")])


class Driver(nn.Module):
    def __init__(self):
        super().__init__()
        self.map = nn.Sequential(
            nn.Conv2d(5, 8, 3, padding=1),
            nn.SiLU(),
            nn.Flatten(),
            nn.Linear(792, 48),
        )
        # Every shell in the observation is encoded; the pool below is what drops unfilled slots.
        self.shell = nn.Sequential(
            nn.Linear(5, 24),
            nn.SiLU(),
            nn.Linear(24, 12),
            nn.ReLU(),
        )
        self.body = nn.Sequential(
            nn.Linear(40 + 8 + 30 + 14 + 48 + 24, 192),
            nn.LayerNorm(192),
            nn.SiLU(),
            nn.Linear(192, 128),
            nn.SiLU(),
        )
        self.drive = nn.Linear(128, 3)
        self.turn = nn.Linear(128, 3)
        self.press = nn.Linear(128, 2)
        self.register_buffer("drive_map", torch.zeros(3, ACTIONS), persistent=False)
        self.register_buffer("turn_map", torch.zeros(3, ACTIONS), persistent=False)
        self.register_buffer("press_map", torch.zeros(2, ACTIONS), persistent=False)
        for action in range(ACTIONS):
            self.drive_map[action // 6, action] = 1
            self.turn_map[action // 2 % 3, action] = 1
            self.press_map[action % 2, action] = 1
        self.critic = nn.Sequential(
            nn.Linear(128, 64),
            nn.SiLU(),
            nn.Linear(64, 1),
        )

    def features(self, board):
        batch = board.shape[0]
        maze = self.map(board[:, 204:].reshape(-1, 5, 9, 11))
        shells = board[:, 70:190].reshape(batch, 20, 6)
        shell_mask = (shells[..., 5:6] > 0.5).to(board.dtype)
        encoded = self.shell(shells[..., :5]) * shell_mask
        peak = encoded.amax(dim=1)
        mean = encoded.sum(dim=1) / shell_mask.sum(dim=1).clamp_min(1.0)
        angles = board[:, [10, 11, 14, 15, 18, 19, 22, 23]]
        detail = torch.stack((1.0 - angles[:, 0::2], angles[:, 1::2]), dim=2).flatten(1)
        detail = (detail * 12.0).clamp(-2.0, 2.0)
        return self.body(torch.cat(
            (
                board[:, :40],
                detail,
                board[:, 40:70].reshape(batch, 30),
                board[:, 190:204],
                maze,
                peak,
                mean,
            ),
            dim=1,
        ))

    def heads(self, features):
        return self.drive(features), self.turn(features), self.press(features)

    def logits(self, features):
        drive, turn, press = self.heads(features)
        return drive @ self.drive_map + turn @ self.turn_map + press @ self.press_map

    def value(self, features):
        return self.critic(features)

    def forward(self, board):
        return self.logits(self.features(board))


def probe_boards():
    """Inputs used to verify the exported graph: an empty board and one with live shells."""
    empty = torch.zeros(1, WIDTH)
    generator = torch.Generator().manual_seed(20261211)
    noisy = torch.rand(1, WIDTH, generator=generator)
    slots = noisy[0, 70:190].view(20, 6)
    slots[:, 5] = (torch.arange(20) % 2).to(torch.float32)
    return empty, noisy


def export(model, path, sample=None):
    import onnx
    import onnxruntime as ort

    model.eval()
    model.cpu()
    if sample is None:
        sample = torch.zeros(1, WIDTH)
    else:
        sample = sample.detach().cpu().reshape(-1, WIDTH).contiguous()[:1]
    torch.onnx.export(
        model, (sample,), str(path),
        input_names=["board"], output_names=["actions"],
        opset_version=17, dynamo=False, external_data=False,
        dynamic_axes={"board": {0: "batch"}, "actions": {0: "batch"}},
    )
    graph = onnx.load(path)
    onnx.helper.set_model_props(graph, {"contract": CONTRACT})
    onnx.checker.check_model(graph)
    onnx.save(graph, path)
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = opts.inter_op_num_threads = 1
    session = ort.InferenceSession(str(path), opts, providers=["CPUExecutionProvider"])
    probes = [sample, *probe_boards()]
    with torch.no_grad():
        for probe in probes:
            predicted = cast(np.ndarray, session.run(None, {"board": probe.numpy()})[0])
            if predicted.shape != (1, ACTIONS):
                raise RuntimeError(f"{path}: actions shape {predicted.shape} != (1, {ACTIONS})")
            np.testing.assert_allclose(predicted, model(probe).numpy(), atol=2e-5, rtol=2e-5)
