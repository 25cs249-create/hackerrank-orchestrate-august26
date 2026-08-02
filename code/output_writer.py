from __future__ import annotations

import csv
from pathlib import Path
from typing import Sequence, Tuple

from decision_engine import Module4DecisionResult


def write_output(
    output_path: Path,
    output_columns: Tuple[str, ...],
    message_ids: Sequence[str],
    message_categories: Sequence[str],
    decision_results: Sequence[Module4DecisionResult],
) -> None:
    if len(message_ids) != len(message_categories) or len(message_ids) != len(decision_results):
        raise ValueError("Module 5 requires one category and decision result for every input message.")

    with output_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=output_columns, lineterminator="\n")
        writer.writeheader()
        for index in range(len(message_ids)):
            decision = decision_results[index]
            writer.writerow(
                {
                    "message_id": message_ids[index],
                    "action": decision.action,
                    "message_type": message_categories[index],
                    "reason": decision.reason,
                    "confidence": decision.confidence,
                    "evidence_message_ids": decision.evidence_message_ids,
                }
            )
