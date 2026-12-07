"""Policy and critic for Tank Trouble's fixed-size board contract."""
from typing import cast

import numpy as np
import torch
from torch import nn

WIDTH, ACTIONS = 699, 18
CONTRACT = "tank-trouble.board699.actions18"
RECORD = np.dtype([("board", "<f4", WIDTH), ("action", "<i4"), ("reward", "<i4"), ("end", "<i4")])


class Driver(nn.Module):
    def __init__(self):
        super().__init__()
        self.maze = nn.Sequential(nn.Conv2d(5, 4, 3, padding=1), nn.ReLU(), nn.AdaptiveAvgPool2d(1))
        self.entities = nn.ModuleList(nn.Sequential(nn.Linear(d, 8), nn.Tanh()) for d in (10, 6, 7))
        self.trunk = nn.Sequential(nn.Linear(40 + 8 + 4 + 24, 96), nn.Tanh(), nn.Linear(96, 96), nn.Tanh())
        self.drive = nn.Linear(96, 3)
        self.turn = nn.Linear(96, 3)
        self.press = nn.Linear(96, 2)
        self.value = nn.Linear(96, 1)

    def features(self, x):
        maze = self.maze(x[:, 204:].reshape(-1, 5, 9, 11)).flatten(1)
        entities = []
        for group, layer in zip((x[:, 40:70].reshape(-1, 3, 10),
                                 x[:, 70:190].reshape(-1, 20, 6),
                                 x[:, 190:204].reshape(-1, 2, 7)), self.entities):
            encoded = layer(group) * group[:, :, -1:]
            entities.append(encoded.sum(1) / group[:, :, -1:].sum(1).clamp_min(1))
        angles = x[:, [10, 11, 14, 15, 18, 19, 22, 23]]
        detail = torch.stack((1 - angles[:, 0::2], angles[:, 1::2]), dim=2).flatten(1)
        detail = (detail * 12).clamp(-2, 2)
        return self.trunk(torch.cat([x[:, :40], detail, maze, *entities], dim=1))

    def heads(self, h):
        return self.drive(h), self.turn(h), self.press(h)

    def logits(self, h):
        drive, turn, press = self.heads(h)
        return (drive[:, :, None, None] + turn[:, None, :, None] + press[:, None, None, :]).reshape(-1, 18)

    def forward(self, board):
        return self.logits(self.features(board))


def export(model, path, sample):
    import onnx
    import onnxruntime as ort
    model.eval()
    sample = sample.reshape(-1, WIDTH)[:1].contiguous()
    torch.onnx.export(model, (sample,), str(path), input_names=["board"], output_names=["actions"],
                      opset_version=17, dynamo=False, external_data=False)
    graph = onnx.load(path)
    onnx.helper.set_model_props(graph, {"name": "Maze Pilot", "contract": CONTRACT})
    onnx.checker.check_model(graph)
    onnx.save(graph, path)
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = opts.inter_op_num_threads = 1
    session = ort.InferenceSession(str(path), opts, providers=["CPUExecutionProvider"])
    with torch.no_grad():
        predicted = cast(np.ndarray, session.run(None, {"board": sample.numpy()})[0])
        np.testing.assert_allclose(predicted, model(sample).numpy(), atol=2e-5, rtol=2e-5)

