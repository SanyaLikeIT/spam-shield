"""Portable, dynamic ONNX graphs for sparse margins and binary DistilBERT logits."""

from pathlib import Path
from typing import Any

import numpy as np
import onnx
import torch
from onnx import TensorProto, helper, numpy_helper

from .linear import Bundle


def sparse_graph(bundle: Bundle, target: Path) -> None:
    # Each row carries only its active column indices and TF-IDF values, padded with zero.
    nodes = [
        helper.make_node("Gather", ["weights", "indices"], ["active"]),
        helper.make_node("Mul", ["active", "values"], ["effects"]),
        helper.make_node("ReduceSum", ["effects", "axis"], ["total"], keepdims=1),
        helper.make_node("Add", ["total", "intercept"], ["margin"]),
        helper.make_node("Mul", ["margin", "zero"], ["negative"]),
        helper.make_node("Concat", ["negative", "margin"], ["logits"], axis=1),
    ]
    info = helper.make_tensor_value_info
    inputs = [
        info("indices", TensorProto.INT64, ["batch", "active_features"]),
        info("values", TensorProto.DOUBLE, ["batch", "active_features"]),
    ]
    parameters = [
        numpy_helper.from_array(np.asarray(value, dtype=dtype), name)
        for name, value, dtype in [
            ("weights", bundle.weights, np.float64),
            ("axis", [1], np.int64),
            ("intercept", [bundle.bias], np.float64),
            ("zero", [0.0], np.float64),
        ]
    ]
    graph = helper.make_graph(
        nodes,
        "sparse_score",
        inputs,
        [info("logits", TensorProto.DOUBLE, ["batch", 2])],
        initializer=parameters,
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)], ir_version=9)
    onnx.checker.check_model(model)
    onnx.save(model, target)


class Logits(torch.nn.Module):
    def __init__(self, encoder: Any):
        super().__init__()
        self.encoder = encoder

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        result: torch.Tensor = self.encoder(
            input_ids=input_ids, attention_mask=attention_mask, return_dict=False
        )[0]
        return result.float()


def neural_graph(encoder: Any, target: Path, device: torch.device) -> None:
    if next(encoder.parameters()).device != device:
        raise ValueError("Encoder device mismatch")
    ids = torch.tensor([[2, 5, 3, 0], [2, 5, 6, 3]], dtype=torch.long, device=device)
    wrapper = Logits(encoder).eval()
    axes = {0: "batch", 1: "sequence"}
    with torch.inference_mode():
        torch.onnx.export(
            wrapper,
            (ids, ids.ne(0).long()),
            str(target),
            opset_version=17,
            input_names=["input_ids", "attention_mask"],
            output_names=["logits"],
            dynamic_axes={"input_ids": axes, "attention_mask": axes, "logits": {0: "batch"}},
            dynamo=False,
            external_data=False,
        )
    onnx.checker.check_model(str(target))


def quantize(source: Path, target: Path) -> None:
    from onnxruntime.quantization import QuantType, quantize_dynamic  # type: ignore[import-untyped]

    quantize_dynamic(
        str(source),
        str(target),
        weight_type=QuantType.QInt8,
        op_types_to_quantize=["MatMul", "Gemm"],
        per_channel=True,
    )
    onnx.checker.check_model(str(target))
    graph = onnx.load(target, load_external_data=False).graph
    if not any(n.op_type == "MatMulInteger" for n in graph.node):
        raise ValueError("No INT8 matrix operations were exported")
