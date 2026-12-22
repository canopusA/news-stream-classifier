"""Small, testable event contracts between the three stages."""

import json
import math
from datetime import UTC, datetime
from time import perf_counter

MODELS = ("tfidf", "word2vec", "distilbert")
LABELS = ("World", "Sports", "Business", "Sci/Tech")


def now():
    return datetime.now(UTC).isoformat()


def text(value, limit=100000):
    if (
        not isinstance(value, str)
        or not value.strip()
        or len(value) > limit
        or "\x00" in value
    ):
        raise ValueError("invalid text field")
    value.encode("utf8")
    return value


def instant(value):
    dt = datetime.fromisoformat(text(value, 60))
    if dt.tzinfo is None or dt.year < 1970 or dt.year > 2100:
        raise ValueError("invalid timestamp")
    return dt.isoformat()


def decode(payload, classified=False):
    data = json.loads(payload or b"null")
    if not isinstance(data, dict):
        raise TypeError("event must be a JSON object")
    row = {
        k: text(data[k], n) for k, n in (("id", 128), ("source", 80), ("text", 100000))
    }
    row["created_at"] = instant(data["created_at"])
    row["run_id"] = text(data.get("run_id", "stage2"), 100)
    label = data.get("expected_category")
    if label is not None and label not in LABELS:
        raise ValueError("unknown label")
    row["expected_category"] = label
    if classified:
        if data["category"] not in LABELS or data["model"] not in MODELS:
            raise ValueError("unknown prediction or model")
        row.update(
            category=data["category"],
            model=data["model"],
            worker=text(data["worker"], 128),
            processed_at=instant(data["processed_at"]),
        )
        for key in ("confidence", "inference_ms"):
            val = float(data[key])
            if not math.isfinite(val) or val < 0 or (key == "confidence" and val > 1):
                raise ValueError("bad metric")
            row[key] = val
    return row


def predict(rows, predictor, name, worker):
    if not rows:
        return []
    start = perf_counter()
    answers = predictor.predict_batch([row["text"] for row in rows])
    ms = 1000 * (perf_counter() - start) / len(rows)
    finish = now()
    return [
        dict(
            row,
            category=out["category"],
            confidence=float(out["confidence"]),
            model=name,
            worker=worker,
            processed_at=finish,
            inference_ms=ms,
        )
        for row, out in zip(rows, answers, strict=True)
    ]


def encode(data):
    return json.dumps(data, ensure_ascii=False, allow_nan=False).encode("utf-8")
