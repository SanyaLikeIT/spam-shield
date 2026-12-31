"""Ephemeral manual review. Only predictions and generated row keys survive scoring."""

import csv
import io
import time
import uuid
from typing import Literal, Self

from pydantic import Field, model_validator

from .inference import Choice, Language, Message, Prediction, Runtime
from .records import Record

MAX_FILE = 1024 * 1024
MAX_ROWS = 1000
TTL = 1800
MAX_SESSIONS = 32
Label = Literal["ham", "spam", "toxic", "non_toxic"]
Action = Literal["accept", "correct", "skip"]
File = Literal["scores.csv", "decisions.csv"]


def parse(data: bytes, language: Language) -> list[Message]:
    if not 0 < len(data) <= MAX_FILE or b"\0" in data:
        raise ValueError("Invalid CSV size or content")
    try:
        stream = io.StringIO(data.decode("utf-8-sig"), newline="")
        reader = csv.reader(stream, strict=True)
        header = next(reader, None)
        if header not in (["text"], ["id", "text"], ["text", "id"]):
            raise ValueError("Unexpected columns")
        column = header.index("text")
        result: list[Message] = []
        for row in reader:
            if len(result) >= MAX_ROWS or len(row) != len(header):
                raise ValueError("Invalid record")
            result.append(Message(text=row[column], language=language))
        if not result:
            raise ValueError("Empty import")
        return result
    except (csv.Error, ValueError):
        raise ValueError("Invalid CSV") from None


class Operation(Record):
    action: Literal["accept", "correct", "skip", "undo", "reset"]
    row_id: str | None = Field(default=None, pattern=r"^r_[0-9a-f]{32}$")
    label: Label | None = None

    @model_validator(mode="after")
    def check(self) -> Self:
        if (self.action in ("undo", "reset")) != (self.row_id is None) or (
            self.action == "correct"
        ) != (self.label is not None):
            raise ValueError("Invalid action arguments")
        return self


class Row(Record):
    row_id: str
    row_number: int
    prediction: Prediction
    action: Action | None = None
    reviewed_label: Label | None = None


class State(Record):
    rows: list[Row]
    pending: list[str]
    can_undo: bool


class Review:
    def __init__(self, predictions: list[Prediction]):
        if not 1 <= len(predictions) <= MAX_ROWS:
            raise ValueError("Invalid queue size")
        self.rows: dict[str, Row] = {}
        self.history: list[str] = []
        for i, prediction in enumerate(predictions, 1):
            key = "r_" + uuid.uuid4().hex
            self.rows[key] = Row(row_id=key, row_number=i, prediction=prediction)
        self.priority = sorted(
            self.rows,
            key=lambda k: (
                self.rows[k].prediction.decision != "review",
                abs(self.rows[k].prediction.score - 0.5),
                self.rows[k].row_number,
            ),
        )
        self.updated = time.monotonic()

    def state(self) -> State:
        return State(
            rows=list(self.rows.values()),
            pending=[k for k in self.priority if self.rows[k].action is None],
            can_undo=bool(self.history),
        )

    def apply(self, op: Operation) -> State:
        if op.action in ("undo", "reset"):
            if op.action == "undo" and not self.history:
                raise ValueError("No previous action")
            while self.history:
                key = self.history.pop()
                self.rows[key] = self.rows[key].model_copy(
                    update={"action": None, "reviewed_label": None}
                )
                if op.action == "undo":
                    break
            return self.state()
        if op.row_id not in self.rows or op.row_id is None:
            raise ValueError("Unknown row")
        row = self.rows[op.row_id]
        if row.action is not None:
            raise ValueError("Undo the previous action first")
        labels = ("non_toxic", "toxic") if row.prediction.task == "toxicity" else ("ham", "spam")
        if op.action == "correct" and (op.label not in labels or op.label == row.prediction.label):
            raise ValueError("Invalid label correction")
        label = row.prediction.label if op.action == "accept" else op.label
        self.rows[op.row_id] = row.model_copy(update={"action": op.action, "reviewed_label": label})
        self.history.append(op.row_id)
        return self.state()

    def export(self, filename: File) -> bytes:
        stream = io.StringIO(newline="")
        writer = csv.writer(stream)
        common = [
            "row_id",
            "row_number",
            "task",
            "language",
            "model",
            "version",
            "policy_version",
            "action",
        ]
        scores = filename == "scores.csv"
        writer.writerow(common + (["score", "label", "decision"] if scores else ["reviewed_label"]))
        for row in self.rows.values():
            p = row.prediction
            fields = [
                row.row_id,
                row.row_number,
                p.task,
                p.language,
                p.model,
                p.version,
                p.policy_version,
                row.action or "pending",
            ]
            if scores:
                writer.writerow([*fields, p.score, p.label, p.decision])
            else:
                writer.writerow([*fields, row.reviewed_label or ""])
        return stream.getvalue().encode("utf-8")


class Sessions:
    """Accessed on the API event loop. No user text or source IDs enter this mapping."""

    def __init__(self) -> None:
        self.active: dict[str, Review] = {}

    def expire(self) -> None:
        now = time.monotonic()
        for key in list(self.active):
            if now - self.active[key].updated >= TTL:
                del self.active[key]

    def create(self, predictions: list[Prediction]) -> str:
        self.expire()
        if len(self.active) >= MAX_SESSIONS:
            raise OverflowError("Review capacity reached")
        key = uuid.uuid4().hex
        self.active[key] = Review(predictions)
        return key

    def get(self, key: str) -> Review:
        self.expire()
        session = self.active[key]
        session.updated = time.monotonic()
        return session


def score_csv(
    runtime: Runtime, data: bytes, choice: Choice, language: Language
) -> list[Prediction]:
    return runtime.predict(choice, parse(data, language))
