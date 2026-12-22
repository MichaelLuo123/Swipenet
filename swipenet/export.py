"""Export the validation winner and check logits and ranked predictions on development data."""

import numpy as np
import onnx
import onnxruntime as ort
import torch

from .fetch import RAW
from .prepare import RUN
from .ranking import Dictionary
from .synthetic import vocabulary
from .train import load_data
from .trajectory import FRAMES, load_keyboard
from .validate import (BATCH_EVAL, candidates_for, load_model, read_json, write_json)


def checkpoint(name, report):
    return RUN / name / f"{report['selected'][name]['epoch']}.pt"


def session(path):
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    options.inter_op_num_threads = 1
    return ort.InferenceSession(str(path), sess_options=options, providers=["CPUExecutionProvider"])


@torch.no_grad()
def compare(model, runtime, dictionary, xy):
    candidates = candidates_for(dictionary, xy)
    max_error = 0
    matches = 0
    for batch, ids in zip(xy.split(BATCH_EVAL), candidates.split(BATCH_EVAL), strict=True):
        reference = model(batch)
        exported = torch.from_numpy(runtime.run(["logits"], {"xy": batch.numpy()})[0])
        torch.testing.assert_close(reference, exported, rtol=1e-4, atol=5e-5)
        max_error = max(max_error, (reference - exported).abs().max().item())
        torch_ids = dictionary.rerank(reference, ids)[:, :3]
        onnx_ids = dictionary.rerank(exported, ids)[:, :3]
        matches += int((torch_ids == onnx_ids).all(1).sum())
    if matches != len(xy):
        raise ValueError("Ranked PyTorch and ONNX predictions differ")
    return dict(onnx=onnx.__version__, onnxruntime=ort.__version__, rows=len(xy),
                ordered_top3_matches=matches, max_abs_logit_difference=max_error)


def main():
    torch.set_num_threads(4)
    keyboard = load_keyboard(RAW / "qwerty.json")
    report = read_json(RUN / "validation.json")
    model = load_model(checkpoint(report["best_neural"], report), keyboard)
    xy, _ = load_data("real_validation")
    path = RUN / "swipenet.onnx"
    torch.onnx.export(
        model, torch.zeros(1, FRAMES, 2), str(path), dynamo=False, opset_version=17,
        input_names=["xy"], output_names=["logits"],
        dynamic_axes={"xy": {0: "batch"}, "logits": {0: "batch"}},
    )
    onnx.checker.check_model(str(path))
    runtime = session(path)
    result = compare(model, runtime, Dictionary(vocabulary(), keyboard), xy)
    result.update(model=report["best_neural"], bytes=path.stat().st_size, opset=17)
    write_json(RUN / "export.json", result)
    print(result)


if __name__ == "__main__":
    main()
