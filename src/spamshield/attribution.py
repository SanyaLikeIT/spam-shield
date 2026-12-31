"""Signed effects without text, token strings or vocabulary entries in the result."""

import math
import re
from collections.abc import Callable
from typing import Any

import numpy as np
from sklearn.linear_model import Ridge

from .batches import encode
from .calibration import Values, binary_scores
from .engine import inference_logits
from .linear import Bundle, sparse
from .partitions import Example
from .transformer import Transformer

MAX_GROUPS = 6
MAX_MASKS = 12


def contributions(model: Bundle, text: str, top: int = 12) -> dict[str, Any]:
    """The exported NB coefficients are class-1 minus class-0 log probabilities."""
    if model.method == "dummy" or not text.strip() or not 1 <= top <= 64:
        raise ValueError("Expected text and a supported linear explanation")
    matrix = sparse(model.transformer().transform([text]))
    weights = np.asarray(model.weights)
    terms = matrix.data * weights[matrix.indices]
    margin = float((matrix @ weights)[0] + model.bias)
    if not math.isclose(math.fsum(terms) + model.bias, margin, rel_tol=1e-10, abs_tol=1e-10):
        raise ValueError("Attribution sum mismatch")
    rank = np.argsort(-np.abs(terms), kind="stable")
    boundaries = np.cumsum([len(d.terms) for d in model.dictionaries])
    effects = []
    for i in rank[:top]:
        index = int(matrix.indices[i])
        block = model.dictionaries[boundaries.searchsorted(index, side="right")].block
        effects.append({"column": index, "block": block, "value": float(terms[i])})
    return {
        "margin": margin,
        "intercept": model.bias,
        "effects": effects,
        "remainder": math.fsum(terms[rank[top:]]),
        "nonzero_features": len(rank),
    }


def _shap(values: Values, width: int) -> list[float]:
    # Each coalition S excluding feature i has weight 1 / (d * C(d-1, |S|)).
    effects = []
    for i in range(width):
        bit = 1 << i
        effects.append(
            math.fsum(
                (values[s | bit] - values[s]) / (width * math.comb(width - 1, s.bit_count()))
                for s in range(len(values))
                if not s & bit
            )
        )
    if not math.isclose(values[0] + math.fsum(effects), values[-1], abs_tol=1e-12):
        raise ValueError("SHAP reconstruction mismatch")
    return effects


def local_effects(text: str, probability: Callable[[list[str]], Values]) -> dict[str, Any]:
    """Exact deletion SHAP and cosine-kernel LIME on the same bounded neighborhood."""
    if not text.strip() or len(text) > 4096:
        raise ValueError("Expected 1 to 4096 characters")
    words = [m.start() for m in re.finditer(r"\S+", text)]
    width = min(MAX_GROUPS, len(words))
    cuts = [0, *(words[j * len(words) // width] for j in range(1, width)), len(text)]
    spans = [[cuts[i], cuts[i + 1]] for i in range(width)]
    present = ((np.arange(2**width)[:, None] >> np.arange(width)) & 1).astype(np.float64)
    variants = [
        "".join(text[a:b] for (a, b), keep in zip(spans, mask, strict=True) if keep)
        for mask in present
    ]
    values = probability(variants)
    if (
        values.shape != (len(variants),)
        or not np.isfinite(values).all()
        or np.any((values < 0) | (values > 1))
    ):
        raise ValueError("Expected one probability per coalition")
    # For binary masks the cosine similarity to the full input is sqrt(fraction present).
    distance = 1.0 - np.sqrt(present.mean(axis=1))
    weights = np.exp(-0.5 * (distance / 0.25) ** 2)
    lime = Ridge(alpha=0.001).fit(present, values, sample_weight=weights)
    fitted = lime.predict(present)
    return {
        "spans": spans,
        "evaluations": len(values),
        "probability": float(values[-1]),
        "shap": {"base": float(values[0]), "effects": _shap(values, width)},
        "lime": {
            "intercept": float(lime.intercept_),
            "effects": lime.coef_.tolist(),
            "prediction": float(fitted[-1]),
            "weighted_rmse": float(np.sqrt(np.average((values - fitted) ** 2, weights=weights))),
        },
    }


def mask_variants(
    ids: list[int], special: set[int], mask_id: int, maximum: int
) -> tuple[list[int], list[list[int]]]:
    if not 1 <= maximum <= MAX_MASKS or mask_id not in special:
        raise ValueError("Unsupported mask token or mask budget")
    positions = [i for i, token in enumerate(ids) if token not in special]
    if not positions:
        raise ValueError("No maskable tokens")
    if len(positions) > maximum:
        positions = [positions[i] for i in np.linspace(0, len(positions) - 1, maximum, dtype=int)]
    return positions, [ids, *(ids[:i] + [mask_id] + ids[i + 1 :] for i in positions)]


def masking(model: Transformer, row: Example, maximum: int = MAX_MASKS) -> dict[str, Any]:
    model.policy_for(row.language)
    ids = encode(model.tok, [row], model.limit)[0]
    positions, variants = mask_variants(
        ids, set(model.tok.all_special_ids), model.tok.mask_token_id, maximum
    )
    logits = inference_logits(
        model.model, variants, model.tok.pad_token_id, model.device, model.batch
    )
    p = model.calibration.predict(binary_scores(logits.double().numpy()))
    return {
        "positions": positions,
        "probability": float(p[0]),
        "effects": (p[0] - p[1:]).tolist(),
    }
