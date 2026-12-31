from pathlib import Path

import numpy as np
import pytest
from optuna.trial import TrialState

from spamshield.classic import compare
from spamshield.linear import export, fit_views
from spamshield.partitions import Example, load_partition
from spamshield.records import fingerprint
from spamshield.search import GRID, Design, _contrasts, optimize


def training() -> list[Example]:
    return [
        Example(
            uid=fingerprint(i),
            language="en",
            group=fingerprint(i // 2),
            text=("small blue boat " if i % 2 else "big orange balloon ") + str(i),
            label=1 if i % 2 else 0,
        )
        for i in range(36)
    ]


def miniature() -> Design:
    full = Design.model_validate_json(GRID.read_bytes())
    return Design(
        sampler=full.sampler,
        seed=full.seed,
        folds=full.folds,
        minimum_completed={"sms": 3, "email": 3, "toxicity": 3},
        max_attempts=4,
        reference=full.reference,
        recipes={name: full.recipes[name] for name in (full.reference, "nb_default", "svc_masked")},
    )


def test_study_resume_and_incomplete_trial(tmp_path: Path) -> None:
    design = miniature()
    data = training()
    resumed = tmp_path / "resumed"
    partial = optimize(resumed, design, data, "synthetic", task="sms", limit=1)
    assert partial.user_attrs["stop"] == "checkpoint"
    partial.ask().suggest_categorical("recipe", list(design.recipes))
    assert len(partial.get_trials(states=(TrialState.RUNNING,))) == 1
    completed = optimize(resumed, design, data, "synthetic", task="sms")
    assert completed.user_attrs["stop"] == "grid_complete"
    assert completed.trials[1].state == TrialState.FAIL
    finished = completed.get_trials(states=(TrialState.COMPLETE,))
    separate = optimize(tmp_path / "control", design, data, "synthetic", task="sms")
    assert len(finished) == len(separate.trials) == 3
    assert {t.params["recipe"]: (t.value, t.user_attrs["oof"]) for t in finished} == {
        t.params["recipe"]: (t.value, t.user_attrs["oof"]) for t in separate.trials
    }
    assert len(optimize(resumed, design, data, "synthetic", task="sms").trials) == 4
    with pytest.raises(ValueError, match="contract"):
        optimize(resumed, design.model_copy(update={"seed": 17}), data, "synthetic", task="sms")
    (resumed / "nb_default.json").write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="artifact"):
        optimize(resumed, design, data, "synthetic", task="sms")


def test_fixed_budgets_and_pairing() -> None:
    full = Design.model_validate_json(GRID.read_bytes())
    assert set(full.minimum_completed.values()) == {12}
    assert full.folds == 3 and len(full.recipes) == 12
    baseline = full.recipes[full.reference]
    assert not baseline.masked and not baseline.balanced
    data = training()
    compared = {}
    for name in (full.reference, "svc_masked", "nb_default", "nb_smooth_low"):
        recipe = full.recipes[name]
        stats, _, _ = compare(
            data, full.seed, "grouped", recipe.options, (recipe.view,), (recipe.method,)
        )
        compared[name] = stats["models"][recipe.model]
    estimates = _contrasts(compared, full.reference, "ap")
    assert estimates["nb_smooth_low"]["reference"] == "nb_default"
    assert estimates[full.reference]["mean_delta"] == 0.0
    assert len(estimates["svc_masked"]["fold_deltas"]) == 3


def test_masked_model_round_trip_and_sealed_partitions() -> None:
    recipe = miniature().recipes["svc_masked"]
    rows = training()
    fit = next(
        fit_views(rows[:32], rows[32:], recipe.options, 42, (recipe.view,), (recipe.method,))
    )
    b = export(fit, "sms", "0" * 64, 42, recipe.options)
    assert "numbertoken" in b.dictionaries[0].terms
    np.testing.assert_allclose(b.score([r.text for r in rows[32:]]), fit.scores, atol=1e-6)
    with pytest.raises(PermissionError):
        load_partition("sms", "test", "research")
    with pytest.raises(PermissionError):
        load_partition("toxicity", "external", "research")


def test_toxicity_trials_use_macro_f1_and_reject_cross_task_resume(tmp_path: Path) -> None:
    data = training()
    design = miniature()
    study = optimize(tmp_path, design, data, "shared", task="toxicity")
    for trial in study.trials:
        assert trial.user_attrs["objective"] == "macro_f1"
        assert trial.value == trial.user_attrs["model"]["mean_macro_f1"]
    with pytest.raises(ValueError, match="contract"):
        optimize(tmp_path, design, data, "shared", task="sms")
    details = {
        "ref": {"folds": [{"ap": 0.6, "macro_f1": 0.8}]},
        "alt": {"folds": [{"ap": 0.7, "macro_f1": 0.5}]},
    }
    assert _contrasts(details, "ref", "macro_f1")["alt"]["mean_delta"] == pytest.approx(-0.3)
