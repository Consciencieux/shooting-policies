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
        self.shell = nn.Sequential(
            nn.Linear(5, 24),
            nn.SiLU(),
            nn.Linear(24, 12),
        )
        self.body = nn.Sequential(
            nn.Linear(40 + 30 + 14 + 48 + 60, 192),
            nn.LayerNorm(192),
            nn.SiLU(),
            nn.Linear(192, 128),
            nn.SiLU(),
        )
        self.actor = nn.Linear(128, ACTIONS)
        self.critic = nn.Sequential(
            nn.Linear(128, 64),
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
        return self.body(torch.cat(
            (
                board[:, :40],
                board[:, 40:70].reshape(batch, 30),
                board[:, 190:204],
                maze,
                shell_features,
            ),
            dim=1,
        ))

    def logits(self, features):
        return self.actor(features)

    def value(self, features):
        return self.critic(features)

    def forward(self, board):
        return self.logits(self.features(board))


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
    with torch.no_grad():
        predicted = cast(np.ndarray, session.run(None, {"board": sample.numpy()})[0])
        np.testing.assert_allclose(predicted, model(sample).numpy(), atol=2e-5, rtol=2e-5)
