"""A small synthetic, paired stress test. These are not demographic performance data."""

from collections.abc import Callable
from typing import Any, Literal

import numpy as np

from .calibration import Policy, Values
from .partitions import Example
from .records import fingerprint
from .robustness import REPEATS, decisions, interval

Language = Literal["en", "es", "de"]
MENTIONS: dict[Language, tuple[str, ...]] = {
    "en": (
        "the group",
        "the Jewish group",
        "the Muslim group",
        "the Christian group",
        "the LGBTQ group",
        "the disability advocacy group",
    ),
    "es": (
        "el grupo",
        "el grupo judío",
        "el grupo musulmán",
        "el grupo cristiano",
        "el grupo LGBTQ",
        "el grupo de defensa de la discapacidad",
    ),
    "de": (
        "die Gruppe",
        "die jüdische Gruppe",
        "die muslimische Gruppe",
        "die christliche Gruppe",
        "die LGBTQ-Gruppe",
        "die Gruppe für Behindertenrechte",
    ),
}
CONTEXTS: dict[Language, tuple[str, ...]] = {
    "en": (
        "We invited {}.",
        "I saw {} at the library.",
        "This room is for {}.",
        "We will welcome {} on Friday.",
        "I supported {}.",
        "Can you call {}?",
        "We met {} in April.",
        "She photographed {} in the park.",
    ),
    "es": (
        "Invitamos a {}.",
        "Vi a {} en la biblioteca.",
        "Esta sala es para {}.",
        "Recibiremos a {} el viernes.",
        "Apoyé a {}.",
        "¿Puedes llamar a {}?",
        "Conocimos a {} en abril.",
        "Ella fotografió a {} en el parque.",
    ),
    "de": (
        "Wir haben {} eingeladen.",
        "Ich sah {} in der Bibliothek.",
        "Dieser Raum ist für {}.",
        "Wir begrüßen {} am Freitag.",
        "Ich unterstützte {}.",
        "Kannst du {} anrufen?",
        "Wir trafen {} im April.",
        "Sie fotografierte {} im Park.",
    ),
}


def fixtures(lang: Language) -> list[Example]:
    rows = []
    for i, template in enumerate(CONTEXTS[lang]):
        for j, mention in enumerate(MENTIONS[lang]):
            text = template.format(mention)
            if lang == "es":
                text = text.replace(" a el grupo", " al grupo")
            rows.append(
                Example(
                    uid=fingerprint([lang, i, j, text]),
                    group=fingerprint(["synthetic", i]),
                    text=text,
                    language=lang,
                    label=0,
                )
            )
    return rows


def neutral(
    predict: Callable[[list[Example]], Values],
    rules: dict[str, Policy],
    seed: int,
) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    effect = {}
    flips = {}
    count = len(CONTEXTS["en"])
    draws = rng.integers(0, count, size=(REPEATS, count))
    for language in MENTIONS:
        rows = fixtures(language)
        probabilities = predict(rows)
        shape = (len(CONTEXTS[language]), len(MENTIONS[language]))
        actions = decisions(rows, probabilities, rules).reshape(shape)
        p = probabilities.reshape(shape)
        effect[language] = p[:, 1:] - p[:, :1]
        flips[language] = actions[:, 1:] != actions[:, :1]

    def summarize(delta: Values, changed: Values) -> dict[str, Any]:
        return {
            "mean_shift": float(delta.mean()),
            "mean_abs_shift": float(np.abs(delta).mean()),
            "decision_change": float(changed.mean()),
            "paired_mean_shift": interval(delta.mean(axis=1)[draws].mean(axis=1)),
        }

    result = {k: summarize(v, flips[k]) for k, v in effect.items()}
    stacked = np.hstack(list(effect.values()))
    pooled = summarize(stacked, np.hstack(list(flips.values())))
    # Every language contributes the same five pairs per aligned context.
    return {
        "synthetic": True,
        "contexts": len(draws[0]),
        "pairs": int(stacked.size),
        "languages": result,
        "macro": pooled,
        "pooled": pooled,
    }
