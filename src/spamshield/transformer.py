"""One checked checkpoint and tokenizer interface for fine-tuned classifiers."""

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from safetensors.torch import load_file

from .backbones import BERT, DISTIL, ROBERTA, XLM, snapshot, specification, tokenizer
from .batches import encode
from .calibration import Calibration, Policy, Values, binary_scores
from .engine import inference_logits, require_cuda
from .partitions import Example, split_key
from .records import Receipt, Run, Task, fingerprint, sha

NAMES = {"teacher": BERT, "student": DISTIL, "distilled": DISTIL, "roberta": ROBERTA}
MULTILINGUAL = {"xlm_english": XLM, "xlm_pooled": XLM}


def languages(task: Task) -> tuple[str, ...]:
    if task == "toxicity":
        return ("en", "es", "de")
    if task in ("sms", "email"):
        return ("en",)
    raise ValueError("Unknown task")


def label_order(name: str) -> list[str]:
    return ["non_toxic", "toxic"] if name == XLM else ["ham", "spam"]


def language_policies(run: Run, stats: dict[str, Any]) -> dict[str, Policy]:
    table = stats["languages"]
    if set(table) != set(languages(run.task)):
        raise ValueError("Missing or unexpected policy language")
    result = {}
    for language, entry in table.items():
        policy = Policy.model_validate(entry["policy"])
        transfer = run.stage == "xlm_english" and language != "en"
        if (
            policy.task != run.task
            or entry["regime"] != ("zero_shot" if transfer else "supervised")
            or entry["policy_language"] != ("en" if transfer else language)
            or (transfer and policy != Policy.model_validate(table["en"]["policy"]))
        ):
            raise ValueError("Incompatible language policy")
        result[language] = policy
    return result


def load_classifier(name: str, weights: Path, digest: str, device: torch.device) -> Any:
    from transformers import AutoConfig, AutoModelForSequenceClassification

    if device.type == "cuda":
        require_cuda(device)
    elif device.type != "cpu":
        raise ValueError("Unsupported inference device")
    if name not in {*NAMES.values(), XLM} or weights.is_symlink() or sha(weights) != digest:
        raise ValueError("Invalid Transformer checkpoint")
    labels = label_order(name)
    config = AutoConfig.from_pretrained(
        snapshot(name, weights=False),
        local_files_only=True,
        trust_remote_code=False,
        id2label=dict(enumerate(labels)),
        label2id={label: i for i, label in enumerate(labels)},
    )
    model = AutoModelForSequenceClassification.from_config(config, attn_implementation="eager")  # type: ignore[no-untyped-call]
    model.load_state_dict(load_file(weights), strict=True)
    model.requires_grad_(False).eval().to(device)
    if any(p.device != device for p in model.parameters()):
        raise RuntimeError("Unexpected inference device")
    return model


def compatible(run: Run, task: Task, stage: str) -> str:
    names = MULTILINGUAL if task == "toxicity" else NAMES
    if (
        (task == "email" and stage != "student")
        or stage not in names
        or run.task != task
        or run.stage != stage
        or run.split != split_key(task)
        or run.configuration.get("labels") != label_order(names[stage])
        or (
            task == "toxicity"
            and run.configuration.get("english_only") is not (stage == "xlm_english")
        )
    ):
        raise ValueError("Unsupported classifier or label order")
    name = names[stage]
    spec = specification(name)
    if run.model_revisions.get(name) != spec.revision or run.inputs.get("backbone") != fingerprint(
        spec.model_dump()
    ):
        raise ValueError("Incompatible model or tokenizer revision")
    return name


@dataclass
class Transformer:
    model: Any
    tok: Any
    calibration: Calibration
    policies: dict[str, Policy]
    device: torch.device
    limit: int
    batch: int

    def policy_for(self, language: str) -> Policy:
        if language not in self.policies:
            raise ValueError("Unsupported language")
        return self.policies[language]

    @classmethod
    def load(cls, run: Run, receipt: Receipt, payload: Path, device: torch.device) -> "Transformer":
        name = compatible(run, run.task, run.stage)
        if receipt.key != run.key:
            raise ValueError("Wrong artifact receipt")
        receipt.verify(payload)
        artifact = next(a for a in receipt.artifacts if a.name == "best.safetensors")
        model = load_classifier(name, payload / artifact.name, artifact.sha256, device)
        stats = json.loads((payload / "comparison.json").read_bytes())
        options = stats["calibration"]
        mapping = Calibration.model_validate(options["methods"][options["selected"]]["fit"])
        policies = language_policies(run, stats)
        length = run.configuration["tokens"]
        size = run.configuration["inference_batch"]
        if (
            type(length) is not int
            or type(size) is not int
            or not 1 <= size <= 128
            or not 2 <= length <= 512
        ):
            raise ValueError("Invalid inference policy or limits")
        return cls(model, tokenizer(name), mapping, policies, device, length, size)

    def score(self, rows: list[Example], limit: int | None = None) -> Values:
        length = self.limit if limit is None else limit
        if not 2 <= length <= 512 or any(row.language not in self.policies for row in rows):
            raise ValueError("Unsupported language or length")
        tokens = encode(self.tok, rows, length)
        logits = inference_logits(
            self.model, tokens, self.tok.pad_token_id, self.device, self.batch
        )
        return binary_scores(logits.double().numpy())
