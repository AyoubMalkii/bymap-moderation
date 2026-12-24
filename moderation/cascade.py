"""The decision cascade: rules -> model -> human review."""
from __future__ import annotations

from dataclasses import asdict, dataclass

from sklearn.pipeline import Pipeline

from .normalize import detect_script
from .rules import apply_rules

# Fallback only. The value actually served is chosen on the training data by
# scripts/evaluate.py and stored in artifacts/config.json.
DEFAULT_REVIEW_THRESHOLD = 0.5


@dataclass
class Decision:
    label: str
    score: float
    step: str            # "rules" | "model" | "human_review"
    reason: str
    needs_review: bool
    script: str

    def to_dict(self) -> dict:
        return asdict(self)


class Moderator:
    """Rules, then model, then human review.

    review_threshold: below this confidence, any model decision goes to a human.
    block_threshold:  a model decision that would REMOVE a post (any label other
                      than "acceptable") needs at least this confidence, otherwise
                      it goes to a human. Wrongly blocking a legitimate Derja post
                      costs more than a short review delay, so blocking needs more
                      certainty than accepting.
    """

    def __init__(self, model: Pipeline | None, review_threshold: float = DEFAULT_REVIEW_THRESHOLD,
                 use_rules: bool = True, block_threshold: float | None = None):
        self.model = model
        self.review_threshold = review_threshold
        self.block_threshold = review_threshold if block_threshold is None else max(block_threshold, review_threshold)
        self.use_rules = use_rules

    def moderate(self, text: str) -> Decision:
        script = detect_script(text)
        if self.use_rules:
            hit = apply_rules(text)
            if hit is not None:
                return Decision(hit.label, 1.0, "rules", f"rule '{hit.rule}': {hit.reason}", False, script)

        if self.model is None:
            return Decision("acceptable", 0.0, "human_review", "no model loaded", True, script)

        proba = self.model.predict_proba([text])[0]
        classes = list(self.model.classes_)
        best = int(proba.argmax())
        label, score = classes[best], float(proba[best])
        runner_up = sorted(zip(proba, classes), reverse=True)[1]

        needed = self.block_threshold if label != "acceptable" else self.review_threshold
        if score < needed:
            return Decision(
                label, round(score, 4), "human_review",
                f"low model confidence ({score:.2f} for '{label}', {runner_up[0]:.2f} for '{runner_up[1]}')",
                True, script,
            )
        return Decision(label, round(score, 4), "model",
                        f"model confidence {score:.2f} for '{label}'", False, script)
