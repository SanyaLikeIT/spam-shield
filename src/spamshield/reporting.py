"""Verify final DVC reports and publish only aggregate statistics and provenance."""

import json
import math
import tempfile
from pathlib import Path

from .final_stats import Table, quality
from .freeze import DEV, LOCK, expected, read_freeze
from .partitions import TASKS, split_key
from .records import Receipt, Report, Run, Task, atomic, canonical, fingerprint, safe_child, sha
from .registry import Catalog
from .tracking import client
from .vault import PROJECT, restore, storage

PUBLIC = PROJECT / "results"
TEST = PROJECT / "frontend/public/test.json"
TEST_PIN = PROJECT / "frontend/src/test.sha256"


def read(path: Path) -> Table:
    value = json.loads(path.read_bytes())
    if not isinstance(value, dict):
        raise ValueError("Expected a mapping")
    return value


def validate_slice(row: Table, n: int, repeats: int) -> None:
    if (
        row["n"] != n
        or len(row["bins"]) != 10
        or sum(b["n"] for b in row["bins"]) != n
        or sum(b["n"] for b in row["errors"]) != n
        or not 0 < row["positive"] < n
        or not 0 < row["groups"] <= n
        or len(row["decision_digest"]) != 64
        or row["combined"] != row["review"] + (row["flags"] or 0)
        or row["combined"] != row["combined_tp"] + row["combined_fp"]
    ):
        raise ValueError("Inconsistent aggregate counts")
    for key, count in (("tp", row["positive"]), ("fp", n - row["positive"])):
        curve = row[key]
        if (
            len(curve) != 101
            or curve[0] != count
            or min(curve) < 0
            or curve[50] != row["half_" + key]
            or any(a < b for a, b in zip(curve[:-1], curve[1:], strict=True))
        ):
            raise ValueError("Inconsistent PR points")
    for name in ("half", "combined", "flag"):
        if name == "flag" and row["flags"] is None:
            if not row["null_reasons"]["flags"]:
                raise ValueError("Missing disabled flag reason")
            continue
        tp, fp, tn, fn = (row[name + "_" + metric] for metric in ("tp", "fp", "tn", "fn"))
        if tp + fp + tn + fn != n or tp + fn != row["positive"] or min(tp, fp, tn, fn) < 0:
            raise ValueError("Inconsistent confusion counts")
        for field in ("precision", "recall", "macro_f1", "f1", "fpr"):
            if name + "_" + field not in row["intervals"]:
                raise ValueError("Missing operating point uncertainty")
    for key in ("ap", "ece", "brier", "prevalence", "review_fraction", "coverage"):
        if not 0 <= row[key] <= 1 or key not in row["intervals"]:
            raise ValueError("Incomplete probability metrics")
    for k, ci in row["intervals"].items():
        bounds = ci["ci95"]
        if not 0 <= ci["undefined"] <= repeats or (
            (bounds is None) != (ci["undefined"] == repeats)
        ):
            raise ValueError("Invalid bootstrap interval")
        if bounds is not None and (
            len(bounds) != 2 or not all(map(math.isfinite, bounds)) or bounds[0] > bounds[1]
        ):
            raise ValueError("Invalid bootstrap bounds")
        if row[k] is None and not row["null_reasons"].get(k):
            raise ValueError("Missing null reason")


def validate(task: Task, record: Table, lock: Table) -> None:
    plan = lock["plan"]
    frozen = lock["tasks"][task]
    if (
        record["task"] != task
        or record["split"] != split_key(task)
        or record["freeze"] != sha(LOCK)
        or record["started"] < lock["created"]
        or not record["versions"]
        or set(record["populations"]) != set(plan["populations"][task])
        or set(record["edits"])
        != {p for p in expected(task) if p.split(".")[0] in plan["stress"][task]}
        or bool(record["synthetic"]) != (task == "toxicity")
    ):
        raise ValueError("Incomplete evaluation")
    for part, models in record["populations"].items():
        target = part.split("_")[0] if part.endswith("_test") else task
        block = "external" if part == "external" else "test"
        audit = record["audit"][target]
        if (
            audit["group_overlap"] != 0
            or audit[block] != lock["tasks"][target]["snapshot"]["sizes"][block]
        ):
            raise ValueError("Wrong target population")
        if (
            set(models) != expected(task)
            or set(record["exports"][part]) != {p for p in models if p.startswith("onnx_")}
            or set(record["paired"][part]) != {a + " minus " + b for a, b in frozen["pairs"]}
        ):
            raise ValueError("Missing profiles or paired differences")
        for slices in models.values():
            multilingual = task == "toxicity" and part == "test"
            if set(slices) != ({"en", "es", "de", "macro", "pooled"} if multilingual else {"en"}):
                raise ValueError("Unexpected language breakdown")
            for lang, row in slices.items():
                if lang == "macro":
                    if not math.isclose(
                        sum(slices[k]["ap"] for k in ("de", "es", "en")) / 3, row["ap"]
                    ):
                        raise ValueError("Invalid language mean")
                    continue
                count = (
                    audit[block]
                    if lang == "pooled"
                    else sum(audit[f"{block}_{lang}_{i}"] for i in [0, 1])
                )
                validate_slice(row, count, plan["resamples"])
    if quality(record["populations"]["test"], plan["quality"][task]) != record["quality"]:
        raise ValueError("Inconsistent quality check")


def ui_data(dev: Table, record: Table) -> Table:
    if record["registry"] != dev["registry"] or dev["split"] != record["split"] or record["repeat"]:
        raise ValueError("Refusing to mix different experiments")
    slices = []
    for item in dev["slices"]:
        profile = item["model"] + "." + item["device"]
        result = record["populations"]["test"][profile][item["language"]]
        if record["versions"][item["model"]] != item["version"]:
            raise ValueError("Unknown evaluation model")
        fields = ("n", "groups", "positive", "bins", "errors", "tp", "fp", "ap", "brier", "ece")
        policy = ("flags", "flag_precision", "review", "combined_recall", "combined_fn")
        slices.append(
            {
                **item,
                **{k: result[k] for k in fields},
                "research": item["research"]
                or bool(record["exports"]["test"].get(profile, {}).get("failed")),
                "policy": {k: result.get(k) for k in policy},
                "ap_interval": result["intervals"]["ap"],
                "brier_interval": result["intervals"]["brier"],
            }
        )
    return {**dev, "slices": slices, "partition": "test", "run": record["run"]}


def chart(record: Table, path: Path) -> None:
    from matplotlib.figure import Figure

    task = record["task"]
    figure = Figure(figsize=(9, 3.8), layout="constrained")
    left, right = figure.subplots(1, 2)
    language = "pooled" if task == "toxicity" else "en"
    profiles = {
        "sms": ["selected.cpu", "student.cuda", "distilled.cuda", "roberta.cuda"],
        "email": ["selected.cpu", "student.cuda", "minilm_english.cuda"],
        "toxicity": ["selected.cpu", "minilm_pooled.cuda", "xlm_english.cuda", "xlm_pooled.cuda"],
    }[task]
    for name, color in zip(
        profiles, ["#236388", "#d36739", "#42936c", "#7d56ad"][: len(profiles)], strict=True
    ):
        row = record["populations"]["test"][name][language]
        points = [
            (tp / row["positive"], tp / (tp + fp))
            for tp, fp in zip(row["tp"], row["fp"], strict=True)
            if tp + fp
        ]
        bins = [(b["predicted"], b["observed"]) for b in row["bins"] if b["n"]]
        left.plot(
            *zip(*points, strict=True),
            label=f"{name.split('.')[0]}   AP {row['ap']:.4f}",
            color=color,
        )
        right.plot(*zip(*bins, strict=True), color=color, marker="o", markersize=3)
    left.legend(fontsize=8, frameon=False, loc="lower left")
    right.plot([0, 1], [0, 1], "--", color="#728393", linewidth=1)
    left.set(xlabel="Recall", ylabel="Precision")
    right.set(xlabel="Mean probability", ylabel="Observed fraction")
    for ax in (left, right):
        ax.set(xlim=(-0.02, 1.02), ylim=(-0.02, 1.02))
        ax.grid(alpha=0.18)
        ax.spines[["top", "right"]].set_visible(False)
    figure.suptitle(
        f"{task.upper()}  /  Primary test   ·   {language}   ·   n = {row['n']:,}", fontsize=12
    )
    figure.savefig(path, dpi=130)


def sources() -> Table:
    return {t: read(PROJECT / f"configs/sources/{t}.json") for t in TASKS}


def materialize(run: Run, lock: Table, create: bool) -> Table:
    base = storage()
    root = base / "reports" / run.key
    receipt = Receipt.model_validate_json((base / "index" / run.key / "receipt.json").read_bytes())
    if (
        run.mode != "final"
        or run.stage != "evaluation"
        or run.inputs["freeze"] != sha(LOCK)
        or run.split != split_key(run.task)
        or run.seed != lock["plan"]["seed"]
    ):
        raise ValueError("Unknown final experiment")
    archive = root / "final"
    if not archive.exists() and create:
        with tempfile.TemporaryDirectory(dir=root) as tmp:
            work = Path(tmp)
            data = restore(base, run, receipt, work / "dvc")
            folder = work / "final"
            folder.mkdir(mode=0o700)
            for artifact in receipt.artifacts:
                atomic(
                    safe_child(folder, artifact.name), safe_child(data, artifact.name).read_bytes()
                )
            receipt.verify(folder)
            folder.rename(archive)
    receipt.verify(archive)
    catalog = Catalog.model_validate_json((archive / "registry.json").read_bytes())
    if (
        sha(archive / "freeze.json") != sha(LOCK)
        or catalog.task != run.task
        or {m.name: m.version for m in catalog.models} != run.model_revisions
    ):
        raise ValueError("Invalid archived freeze or versions")
    stats = read(archive / "metrics.json")
    result = {
        **stats,
        "task": run.task,
        "run": run.key,
        "registry": run.inputs["registry"],
        "split": run.split,
        "versions": run.model_revisions,
        "freeze": run.inputs["freeze"],
        "repeat": run.configuration["repeat"],
        "started": run.configuration["started"],
        "gpu": run.configuration["gpu"],
        "source_code": run.source_code,
        "software": {
            k: run.software[k]
            for k in ("python", "torch", "numpy", "transformers", "onnxruntime-gpu", "scikit-learn")
        },
        "audit": read(archive / "audit.json"),
        "quality": quality(stats["populations"]["test"], lock["plan"]["quality"][run.task]),
    }
    validate(run.task, result, lock)
    target = root / "summary"
    files = ("results.json", "curves.png")
    if create and not target.exists():
        with tempfile.TemporaryDirectory(dir=root) as tmp:
            out = Path(tmp) / "summary"
            atomic(out / files[0], canonical(result) + b"\n")
            chart(result, out / files[1])
            atomic(out / "manifest.json", canonical({name: sha(out / name) for name in files}))
            out.rename(target)
    if (
        read(target / "manifest.json") != {name: sha(target / name) for name in files}
        or (target / files[0]).read_bytes() != canonical(result) + b"\n"
    ):
        raise ValueError("Corrupt local export")
    return result


def verify_history() -> list[Run]:
    base = storage()
    tracking = client(base)
    final = []
    total = 0
    for folder in sorted((base / "reports").iterdir()):
        if not folder.is_dir() or folder.is_symlink():
            raise ValueError("Invalid report directory")
        records = list(folder.glob("*.json"))
        if not records:
            raise ValueError("Missing local report")
        for path in records:
            report = Report.model_validate_json(path.read_bytes())
            run = report.run
            index = base / "index" / run.key
            receipt = Receipt.model_validate_json((index / "receipt.json").read_bytes())
            entry = tracking.get_run(path.stem)
            if (
                folder.name != run.key
                or run != Run.model_validate_json((index / "run.json").read_bytes())
                or receipt.key != run.key
                or receipt != Receipt.model_validate_json((index / "expected.json").read_bytes())
                or entry.data.params["report"] != fingerprint(report.model_dump(mode="json"))
                or entry.data.tags["identity"] != run.key
                or entry.info.status != ("FAILED" if report.failures else "FINISHED")
            ):
                raise ValueError(f"Local report mismatch at {run.key}")
            total += 1
            if run.mode == "final":
                final.append(run)
    print(total, "reports verified against MLflow and DVC indexes", flush=True)
    return final


def latest() -> list[Run]:
    runs = [
        Run.model_validate_json((storage() / f"evaluation/{t}/run.json").read_bytes())
        for t in TASKS
    ]
    if (
        tuple(r.task for r in runs) != TASKS
        or len({str(r.configuration["started"]) for r in runs}) != 1
        or len({str(r.configuration["repeat"]) for r in runs}) != 1
    ):
        raise ValueError("Incomplete evaluation attempt")
    return runs


def summary(data: list[Table]) -> Table:
    return {
        "freeze": sha(LOCK),
        "schema": 1,
        "started": data[0]["started"],
        "pr_grid": "tp and fp at score >= i / 100, i = 0..100. AP uses all distinct scores.",
        "errors": "Length in characters: <=80, 81-320, >320. FP and FN use score >= 0.5.",
        "regimes": "For toxicity, *_english is supervised on en and zero-shot on es/de. *_pooled uses en/es/de. Macro is an unweighted mean of language metrics. Pooled scores all rows together.",
        "scope": "No threshold updates. External scores reflect collection and label shifts. Synthetic mentions measure sensitivity in fixed contexts only.",
        "tasks": {
            r["task"]: {
                "run": r["run"],
                "quality": r["quality"],
                "split": r["split"],
                "metrics": r["task"] + "/results.json",
                "chart": r["task"] + "/curves.png",
            }
            for r in data
        },
    }


def files() -> list[Path]:
    return [
        LOCK,
        LOCK.with_suffix(".sha256"),
        DEV,
        PROJECT / "frontend/src/development.sha256",
        TEST,
        TEST_PIN,
        PUBLIC / "sources.json",
        PUBLIC / "results.json",
        *(PUBLIC / t / f for t in TASKS for f in ("curves.png", "results.json")),
    ]


def digests() -> Table:
    return {f.relative_to(PROJECT).as_posix(): sha(f) for f in files()}


def public_data() -> list[Table]:
    lock = read_freeze(LOCK)
    if (
        digests() != read(PUBLIC / "manifest.json")
        or sha(DEV) != lock["development"]
        or sha(TEST) != TEST_PIN.read_text().strip()
        or sources() != read(PUBLIC / "sources.json")
    ):
        raise ValueError("Invalid public digest or source")
    data = []
    for task in TASKS:
        record = read(PUBLIC / task / "results.json")
        validate(task, record, lock)
        if record["versions"] != {
            k: v["version"] for k, v in lock["tasks"][task]["models"].items()
        }:
            raise ValueError("Public model version mismatch")
        data.append(record)
    if len({r["started"] for r in data}) != 1 or summary(data) != read(PUBLIC / "results.json"):
        raise ValueError("Incomplete public report")
    dashboard = [ui_data(d, r) for d, r in zip(json.loads(DEV.read_bytes()), data, strict=True)]
    if TEST.read_bytes() != canonical(dashboard) + b"\n":
        raise ValueError("Test dashboard lost final statistics")
    return data


def export(data: list[Table]) -> None:
    if any(r["repeat"] for r in data):
        raise ValueError("Replays cannot replace published results")
    if (PUBLIC / "manifest.json").exists():
        if public_data() != data:
            raise FileExistsError("Published report is immutable")
        return
    for record in data:
        for name in ("results.json", "curves.png"):
            src = storage() / "reports" / record["run"] / "summary" / name
            atomic(PUBLIC / record["task"] / name, src.read_bytes())
    dashboard = [ui_data(d, r) for d, r in zip(json.loads(DEV.read_bytes()), data, strict=True)]
    atomic(TEST, canonical(dashboard) + b"\n")
    atomic(TEST_PIN, (sha(TEST) + "\n").encode())
    atomic(PUBLIC / "sources.json", canonical(sources()) + b"\n")
    atomic(PUBLIC / "results.json", canonical(summary(data)) + b"\n")
    atomic(PUBLIC / "manifest.json", canonical(digests()) + b"\n")
    if public_data() != data:
        raise ValueError("Lossy report export")


def command(action: str) -> None:
    lock = read_freeze(LOCK)
    if action == "verify-public":
        data = public_data()
        print("Verified", len(data), "frozen public reports", sha(PUBLIC / "manifest.json"))
        return
    runs = latest()
    history = verify_history()
    if any(run not in history for run in runs):
        raise ValueError("Missing evaluation record")
    if action == "export-final":
        data = [materialize(r, lock, True) for r in runs]
        if not data[0]["repeat"]:
            export(data)
    elif action == "verify-report":
        for run in history:
            record = materialize(run, lock, False)
            if not record["repeat"] and record != read(PUBLIC / run.task / "results.json"):
                raise ValueError("Published report differs from archived evaluation")
    else:
        raise ValueError("Unknown reporting action")
    print(action, "verified", len(history), "final reports", flush=True)
