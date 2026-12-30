"""Explicit device loading and synthetic boundary checks of DistilBERT checkpoints."""

from pathlib import Path
from typing import Any

import numpy as np
import torch
from safetensors.torch import load_file

from .backbones import DISTIL, snapshot, tokenizer
from .batches import LENGTHS, pad
from .calibration import Calibration, Policy, binary_scores
from .engine import require_cuda
from .records import Task, sha


def load_distil(weights: Path, digest: str, device: torch.device) -> Any:
    from transformers import AutoConfig, AutoModelForSequenceClassification

    if device.type == "cuda":
        require_cuda(device)
    elif device.type != "cpu":
        raise ValueError("Unsupported inference device")
    if weights.is_symlink() or sha(weights) != digest:
        raise ValueError("Invalid DistilBERT checkpoint")
    config = AutoConfig.from_pretrained(
        snapshot(DISTIL, weights=False),
        local_files_only=True,
        trust_remote_code=False,
        id2label={0: "ham", 1: "spam"},
        label2id={"ham": 0, "spam": 1},
    )
    model = AutoModelForSequenceClassification.from_config(config, attn_implementation="eager")  # type: ignore[no-untyped-call]
    model.load_state_dict(load_file(weights), strict=True)
    model.requires_grad_(False).eval().to(device)
    if any(p.device != device for p in model.parameters()):
        raise RuntimeError("Unexpected inference device")
    return model


@torch.inference_mode()
def boundary_check(
    task: Task,
    weights: Path,
    digest: str,
    device: torch.device,
    calibration: Calibration,
    policy: Policy,
) -> dict[str, float]:
    require_cuda(device)
    if task == "toxicity" or task != policy.task:
        raise ValueError("Mismatched DistilBERT spam policy")
    length = LENGTHS[task]
    tok = tokenizer(DISTIL)
    texts = ["Blue kite", "Café at noon", ""] + [
        "blue " * n for n in (length - 3, length - 2, length - 1, length * 4)
    ]
    ids = tok(texts, max_length=length, truncation=True, return_token_type_ids=False)["input_ids"]
    if (
        [len(row) for row in ids[3:]] != [length - 1, length, length, length]
        or ids[4] != ids[5]
        or ids[4] != ids[6]
        or any(row[-1] != tok.sep_token_id for row in ids)
    ):
        raise ValueError("Unexpected truncation boundary")
    results = []
    for target in (torch.device("cpu"), device):
        model = load_distil(weights, digest, target)
        logits = model(**pad(ids, tok.pad_token_id, target)).logits
        if (
            logits.device != target
            or logits.shape != (len(texts), 2)
            or not torch.isfinite(logits).all()
        ):
            raise ValueError("Incorrect inference result")
        torch.testing.assert_close(logits[4:6], logits[5:7], rtol=1e-5, atol=2e-5)
        results.append(logits.cpu())
        del model
    cpu, gpu = results
    torch.testing.assert_close(cpu, gpu, rtol=2e-5, atol=2e-5)
    p, q = [calibration.predict(binary_scores(values.double().numpy())) for values in results]
    np.testing.assert_allclose(p, q, rtol=2e-5, atol=2e-5)
    if [policy.decide(float(x)) for x in p] != [policy.decide(float(x)) for x in q]:
        raise RuntimeError("CPU and CUDA decisions differ")
    return {
        "logit_max_error": float((cpu - gpu).abs().max()),
        "probability_max_error": float(np.abs(p - q).max()),
    }
