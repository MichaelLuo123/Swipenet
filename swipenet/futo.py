"""Parse complete records from FUTO swipe-1 byte ranges. Preserve publisher splits."""

import json
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .trajectory import Rejected, Swipe, normalize


@dataclass
class Split:
    swipes: list[Swipe] = field(default_factory=list)
    sessions: set[str] = field(default_factory=set, repr=False)
    accepted_sessions: set[str] = field(default_factory=set, repr=False)
    rejected: Counter = field(default_factory=Counter)
    partial_tail: bool = False


def parse(row: dict) -> Swipe:
    if row["potentially_invalid_sentence"] is True:
        raise Rejected("flagged_sentence")
    if row["potentially_invalid_sentence"] is not False or not isinstance(row["word"], str):
        raise Rejected("bad_schema")
    word = row["word"].strip(".,!?;").lower()
    # FUTO already expresses x and y as fractions of canvas_width and canvas_height.
    events = [[p["t"], p["x"], p["y"]] for p in row["data"]]
    if any(type(v) not in (float, int) for event in events for v in event):
        raise Rejected("bad_schema")
    return normalize(word, np.asarray(events, dtype=np.float64))


def read_prefix(path: Path, *, complete: bool = False) -> Split:
    split = Split()
    seen = set()
    with path.open("rb") as source:
        for line in source:
            if not complete and not line.endswith(b"\n"):
                split.partial_tail = True
                break
            try:
                row = json.loads(line)
                session = row.get("session") if isinstance(row, dict) else None
                if not isinstance(session, str) or not session.strip():
                    raise Rejected("missing_session")
                split.sessions.add(session)
                swipe = parse(row)
                trace = swipe.xy.tobytes()
                if trace in seen:
                    raise Rejected("duplicate_trace")
                seen.add(trace)
                split.swipes.append(swipe)
                split.accepted_sessions.add(session)
            except Rejected as error:
                split.rejected[str(error)] += 1
            except (KeyError, TypeError, OverflowError, json.JSONDecodeError, UnicodeError):
                split.rejected["bad_schema"] += 1
    return split


def check_splits(train: Split, validation: Split) -> None:
    if not train.swipes or not validation.swipes:
        raise ValueError("Both real splits must be nonempty")
    if train.sessions & validation.sessions:
        raise ValueError("Session overlap between training and validation")
    train_traces = {s.xy.tobytes() for s in train.swipes}
    if any(s.xy.tobytes() in train_traces for s in validation.swipes):
        raise ValueError("Duplicate trajectory across splits")
