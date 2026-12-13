"""Policy and critic for Tank Trouble's fixed-size board contract."""
from typing import cast

import numpy as np
import torch

WIDTH, ACTIONS = 699, 18
CONTRACT = "tank-trouble.board699.actions18"
RECORD = np.dtype([("board", "<f4", WIDTH), ("action", "<i4"), ("reward", "<i4"), ("end", "<i4")])


def export(model, path, sample):
    import onnx
    import onnxruntime as ort
    model.eval()
    sample = sample.reshape(-1, WIDTH)[:1].contiguous()
    torch.onnx.export(model, (sample,), str(path), input_names=["board"], output_names=["actions"],
                      opset_version=17, dynamo=False, external_data=False)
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
