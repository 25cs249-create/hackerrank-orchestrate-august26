from __future__ import annotations

import csv
import re
import sys
from dataclasses import dataclass, field
from datetime import datetime, time, timedelta, timezone, tzinfo
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Set, Tuple, TypedDict

from classification_engine import ClassificationInput, IntentEvaluator, SignalExtractor
from decision_engine import DecisionEngine, DecisionInput
from output_writer import write_output

MISSING = "__MISSING__"
EMPTY = "__EMPTY__"
UNKNOWN_ENTITY = "__UNKNOWN_ENTITY__"
NO_EVIDENCE = "__NO_EVIDENCE__"
TIMESTAMP_UNKNOWN = "__TIMESTAMP_UNKNOWN__"

EXPECTED_SCHEMAS: Dict[str, Tuple[str, ...]] = {
    "messages.csv": (
        "message_id",
        "user_id",
        "conversation_type",
        "group_id",
        "business_id",
        "sender_user_id",
        "created_at",
        "message_text",
        "media_type",
        "media_id",
        "forwarded_count",
    ),
    "users.csv": (
        "user_id",
        "do_not_disturb_window",
        "messages_opened_30d",
        "messages_replied_30d",
        "notifications_dismissed_30d",
        "messages_reported_30d",
    ),
    "groups.csv": (
        "group_id",
        "group_name",
        "group_type",
        "member_count",
        "admin_count",
        "created_at",
        "messages_30d",
    ),
    "group_members.csv": (
        "group_id",
        "user_id",
        "role",
        "joined_at",
        "messages_sent_30d",
        "messages_read_30d",
        "replies_sent_30d",
        "notifications_dismissed_30d",
        "group_muted_by_user",
    ),
    "business_accounts.csv": (
        "business_id",
        "display_name",
        "brand_name",
        "category",
        "verified",
        "official_domain",
        "domain_used_by_sender",
        "account_age_days",
        "messages_sent_30d",
        "user_reports_30d",
        "domain_used_by_sender_age_days",
    ),
    "user_business_history.csv": (
        "user_id",
        "business_id",
        "why_user_knows_account",
        "last_activity_at",
        "allows_promotions",
        "promotions_opted_out_at",
        "activity_count_180d",
        "messages_opened_30d",
        "messages_dismissed_30d",
        "messages_replied_30d",
        "last_reply_at",
    ),
    "message_history.csv": (
        "message_id",
        "user_id",
        "conversation_type",
        "group_id",
        "business_id",
        "sender_user_id",
        "created_at",
        "message_text",
        "media_type",
        "media_id",
        "forwarded_count",
    ),
    "message_events.csv": (
        "user_id",
        "message_id",
        "message_opened",
        "message_replied",
        "reaction_time_minutes",
        "notification_dismissed",
        "muted_after_message",
        "message_reported",
    ),
    "images.csv": ("image_id", "file_path"),
    "voice_notes.csv": ("voice_note_id", "file_path"),
    "daily_notification_summary.csv": (
        "user_id",
        "date",
        "notifications_sent",
        "notifications_dismissed",
    ),
}

# Memory strategy constants are static and deterministic.
MEMORY_STRATEGY: Dict[str, str] = {
    "users.csv": "full_index_by_user_id",
    "groups.csv": "full_index_by_group_id",
    "group_members.csv": "bidirectional_sets_by_group_and_user",
    "business_accounts.csv": "full_index_by_business_id",
    "user_business_history.csv": "additive_index_by_user_business_pair",
    "message_history.csv": "pre_aggregated_by_recipient_sender",
    "message_events.csv": "pre_aggregated_by_message_id",
    "images.csv": "full_index_by_image_id",
    "voice_notes.csv": "full_index_by_voice_note_id",
    "daily_notification_summary.csv": "last_row_wins_by_user_date",
    "messages.csv": "streamed_row_iterator",
}


@dataclass(frozen=True)
class DatasetPaths:
    repo_root: Path
    dataset_dir: Path
    problem_statement_path: Path
    messages_path: Path
    output_template_path: Path
    sample_messages_path: Path
    auxiliary_paths: Dict[str, Path]


@dataclass(frozen=True)
class OutputContract:
    columns: Tuple[str, ...]
    column_order: Tuple[str, ...]
    empty_serialization: Dict[str, str]


@dataclass(frozen=True)
class SpecContract:
    action_values: Tuple[str, ...]
    message_type_values: Tuple[str, ...]
    required_output_columns: Tuple[str, ...]
    evidence_empty_value: str
    confidence_min: float
    confidence_max: float
    confidence_precision: Optional[int]
    reason_graded: bool
    confidence_graded: bool
    one_row_per_input_row: bool
    output_row_order_requirement: Optional[str]
    dnd_rule_spec: Optional[str]
    fatigue_update_semantics: Optional[str]
    unresolved_open_questions: Tuple[str, ...]


@dataclass(frozen=True)
class StartupDiagnostics:
    warnings: Tuple[str, ...] = field(default_factory=tuple)
    errors: Tuple[str, ...] = field(default_factory=tuple)


@dataclass(frozen=True)
class ContractBundle:
    paths: DatasetPaths
    output_contract: OutputContract
    spec_contract: SpecContract
    diagnostics: StartupDiagnostics


@dataclass(frozen=True)
class HistoricalPairAggregate:
    message_ids: Tuple[str, ...]
    total_messages: int
    total_forwarded_count: int
    max_timestamp_utc: Optional[datetime]


@dataclass(frozen=True)
class MessageEventsAggregate:
    open_count: int
    replied_count: int
    dismissed_count: int
    muted_count: int
    reported_count: int


@dataclass(frozen=True)
class Layer1Indexes:
    users_by_id: Dict[str, Dict[str, object]]
    groups_by_id: Dict[str, Dict[str, object]]
    group_members_by_group: Dict[str, Set[str]]
    group_members_by_user: Dict[str, Set[str]]
    businesses_by_id: Dict[str, Dict[str, object]]
    user_business_history_by_pair: Dict[Tuple[str, str], List[Dict[str, object]]]
    message_history_by_pair: Dict[Tuple[str, str], HistoricalPairAggregate]
    message_events_by_message_id: Dict[str, MessageEventsAggregate]
    images_by_id: Dict[str, Dict[str, object]]
    voice_notes_by_id: Dict[str, Dict[str, object]]
    daily_summary_by_user_date: Dict[Tuple[str, str], Dict[str, object]]
    ingestion_warnings: Tuple[str, ...]


class MessageHistoryIntermediate(TypedDict):
    message_ids: List[str]
    total_messages: int
    total_forwarded_count: int
    max_timestamp_utc: Optional[datetime]


class MessageEventsIntermediate(TypedDict):
    open_count: int
    replied_count: int
    dismissed_count: int
    muted_count: int
    reported_count: int


@dataclass(frozen=True)
class StreamMessageRow:
    row_index: int
    values: Dict[str, object]


@dataclass(frozen=True)
class TimestampContext:
    timestamp_utc: object
    user_local_datetime: object
    local_date: object
    dnd_active: Optional[bool]


@dataclass(frozen=True)
class EntityContext:
    recipient_user: object
    sender_entity: object
    group_entity: object
    business_entity: object
    media_entity: object
    media_lookup_state: str


@dataclass(frozen=True)
class EvidenceContext:
    state: str
    evidence_message_ids: Tuple[str, ...]
    max_timestamp_utc: Optional[datetime]


@dataclass(frozen=True)
class MediaFeatureContext:
    media_type_class: str
    size_category: object
    duration_category: object
    caption_text: object
    sender_media_pattern: str


@dataclass(frozen=True)
class Layer2FeatureRow:
    row_index: int
    message_id: str
    timestamp: TimestampContext
    entities: EntityContext
    evidence: EvidenceContext
    media_features: MediaFeatureContext
    completeness: Dict[str, str]


def resolve_paths() -> DatasetPaths:
    repo_root = Path(__file__).resolve().parents[1]
    dataset_dir = repo_root / "dataset"
    return DatasetPaths(
        repo_root=repo_root,
        dataset_dir=dataset_dir,
        problem_statement_path=repo_root / "problem_statement.md",
        messages_path=dataset_dir / "messages.csv",
        output_template_path=dataset_dir / "output.csv",
        sample_messages_path=dataset_dir / "sample_messages.csv",
        auxiliary_paths={
            "users.csv": dataset_dir / "users.csv",
            "groups.csv": dataset_dir / "groups.csv",
            "group_members.csv": dataset_dir / "group_members.csv",
            "business_accounts.csv": dataset_dir / "business_accounts.csv",
            "user_business_history.csv": dataset_dir / "user_business_history.csv",
            "message_history.csv": dataset_dir / "message_history.csv",
            "message_events.csv": dataset_dir / "message_events.csv",
            "images.csv": dataset_dir / "images.csv",
            "voice_notes.csv": dataset_dir / "voice_notes.csv",
            "daily_notification_summary.csv": dataset_dir / "daily_notification_summary.csv",
        },
    )


def _read_text(path: Path) -> str:
    return path.read_text(encoding="utf-8-sig")


def _read_first_rows(path: Path, limit: int = 8) -> List[List[str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.reader(handle)
        rows: List[List[str]] = []
        for idx, row in enumerate(reader):
            rows.append(row)
            if idx + 1 >= limit:
                break
        return rows


def _normalize_csv_value(value: str) -> str:
    return value.strip()


def _normalize_field(value: Optional[str]) -> object:
    if value is None:
        return MISSING
    trimmed = value.strip()
    if trimmed == "":
        return EMPTY
    return trimmed


def _as_str(value: object) -> str:
    return "" if value in (MISSING, EMPTY) else str(value)


def _parse_int(value: object) -> Optional[int]:
    if value in (MISSING, EMPTY):
        return None
    try:
        return int(str(value))
    except ValueError:
        return None


def _parse_timestamp_utc(value: object) -> Optional[datetime]:
    if value in (MISSING, EMPTY):
        return None
    text = str(value)
    parsed: Optional[datetime] = None
    try:
        parsed = datetime.fromisoformat(text.replace(" ", "T"))
    except ValueError:
        pass
    if parsed is None:
        try:
            parsed = datetime.strptime(text, "%Y-%m-%d %H:%M")
        except ValueError:
            return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc)


def _parse_local_time_window(raw_window: object) -> Optional[Tuple[time, time]]:
    if raw_window in (MISSING, EMPTY):
        return None
    text = str(raw_window)
    match = re.fullmatch(r"\s*(\d{2}):(\d{2})-(\d{2}):(\d{2})\s*", text)
    if not match:
        return None
    h1, m1, h2, m2 = [int(part) for part in match.groups()]
    if h1 > 23 or h2 > 23 or m1 > 59 or m2 > 59:
        return None
    return time(hour=h1, minute=m1), time(hour=h2, minute=m2)


def _parse_utc_offset(raw_value: str) -> Optional[timezone]:
    text = raw_value.strip().upper()
    text = text.replace("UTC", "")
    text = text.replace("GMT", "")
    if not text:
        return None
    match = re.fullmatch(r"([+-]?)(\d{1,2})(?::?(\d{2}))?", text)
    if not match:
        return None
    sign_text, hour_text, minute_text = match.groups()
    sign = -1 if sign_text == "-" else 1
    hours = int(hour_text)
    minutes = int(minute_text or "0")
    if hours > 14 or minutes > 59:
        return None
    total_minutes = sign * (hours * 60 + minutes)
    return timezone(timedelta(minutes=total_minutes))


def _resolve_user_timezone(user_record: object) -> Optional[tzinfo]:
    if not isinstance(user_record, dict):
        return None
    for field_name in ("utc_offset", "timezone_offset", "timezone"):
        raw = user_record.get(field_name, MISSING)
        if raw in (MISSING, EMPTY):
            continue
        if field_name == "timezone":
            try:
                from zoneinfo import ZoneInfo

                return ZoneInfo(str(raw))
            except Exception:
                maybe_offset = _parse_utc_offset(str(raw))
                if maybe_offset is not None:
                    return maybe_offset
                continue
        parsed_offset = _parse_utc_offset(str(raw))
        if parsed_offset is not None:
            return parsed_offset
    return None


def _evaluate_dnd(local_dt: object, dnd_window: object) -> Optional[bool]:
    if not isinstance(local_dt, datetime):
        return None
    parsed = _parse_local_time_window(dnd_window)
    if parsed is None:
        return None
    start, end = parsed
    now_time = local_dt.time()
    if start <= end:
        return start <= now_time <= end
    return now_time >= start or now_time <= end


def extract_output_contract(template_path: Path) -> OutputContract:
    rows = _read_first_rows(template_path, limit=8)
    if not rows:
        raise ValueError("dataset/output.csv is empty and has no header row.")

    header = tuple(_normalize_csv_value(col) for col in rows[0])
    if not all(header):
        raise ValueError("dataset/output.csv header contains empty column names.")

    empty_serialization: Dict[str, str] = {column: "" for column in header}
    if len(rows) > 1:
        template_row = rows[1]
        for idx, column in enumerate(header):
            if idx < len(template_row):
                empty_serialization[column] = template_row[idx]

    return OutputContract(
        columns=header,
        column_order=header,
        empty_serialization=empty_serialization,
    )


def _extract_bulleted_backtick_values_from_block(markdown: str, block_pattern: str) -> Tuple[str, ...]:
    match = re.search(block_pattern, markdown, flags=re.IGNORECASE | re.MULTILINE)
    if not match:
        return tuple()
    block = match.group(1)
    values = re.findall(r"^\s*-\s+`([^`]+)`", block, flags=re.MULTILINE)
    return tuple(value.strip() for value in values if value.strip())


def _extract_required_output_columns(markdown: str) -> Tuple[str, ...]:
    match = re.search(
        r"Required columns,\s*in order:\s*\n((?:\s*-\s+`[^`]+`\s*\n)+)",
        markdown,
        flags=re.IGNORECASE | re.MULTILINE,
    )
    if not match:
        return tuple()
    values = re.findall(r"^\s*-\s+`([^`]+)`", match.group(1), flags=re.MULTILINE)
    return tuple(value.strip() for value in values if value.strip())


def _extract_confidence_range(markdown: str) -> Tuple[float, float]:
    match = re.search(r"`confidence`:\s*number\s*from\s*`([0-9.]+)`\s*to\s*`([0-9.]+)`", markdown, re.IGNORECASE)
    if not match:
        return 0.0, 1.0
    return float(match.group(1)), float(match.group(2))


def _extract_evidence_empty(markdown: str) -> str:
    match = re.search(r"write\s+`([^`]+)`\s+if\s+no\s+useful\s+historical\s+message\s+exists", markdown, re.IGNORECASE)
    if not match:
        return ""
    return match.group(1).strip()


def extract_spec_contract(problem_statement_path: Path) -> SpecContract:
    markdown = _read_text(problem_statement_path)

    actions = _extract_bulleted_backtick_values_from_block(
        markdown, r"`action`:\s*\n((?:\s*-\s+`[^`]+`[^\n]*\n)+)"
    )
    message_types = _extract_bulleted_backtick_values_from_block(
        markdown, r"`message_type`:\s*\n((?:\s*-\s+`[^`]+`[^\n]*\n)+)"
    )
    required_columns = _extract_required_output_columns(markdown)
    confidence_min, confidence_max = _extract_confidence_range(markdown)
    evidence_empty = _extract_evidence_empty(markdown)

    reason_graded = "usefulness and consistency of `reason`" in markdown
    confidence_graded = "reasonable confidence calibration" in markdown
    one_row_per_input_row = "For every row in `dataset/messages.csv`, generate one row in `output.csv`." in markdown

    unresolved: List[str] = []
    confidence_precision: Optional[int] = None
    output_row_order_requirement: Optional[str] = None
    dnd_rule_spec: Optional[str] = None
    fatigue_update_semantics: Optional[str] = None

    if confidence_precision is None:
        unresolved.append("confidence_precision")
    if output_row_order_requirement is None:
        unresolved.append("output_row_order_requirement")
    if dnd_rule_spec is None:
        unresolved.append("dnd_rule_spec")
    if fatigue_update_semantics is None:
        unresolved.append("fatigue_update_semantics")

    return SpecContract(
        action_values=actions,
        message_type_values=message_types,
        required_output_columns=required_columns,
        evidence_empty_value=evidence_empty,
        confidence_min=confidence_min,
        confidence_max=confidence_max,
        confidence_precision=confidence_precision,
        reason_graded=reason_graded,
        confidence_graded=confidence_graded,
        one_row_per_input_row=one_row_per_input_row,
        output_row_order_requirement=output_row_order_requirement,
        dnd_rule_spec=dnd_rule_spec,
        fatigue_update_semantics=fatigue_update_semantics,
        unresolved_open_questions=tuple(unresolved),
    )


def _read_csv_header(path: Path) -> Optional[Tuple[str, ...]]:
    if not path.exists():
        return None
    rows = _read_first_rows(path, limit=1)
    if not rows:
        return tuple()
    return tuple(_normalize_csv_value(col) for col in rows[0])


def run_startup_validation(paths: DatasetPaths, output_contract: OutputContract, spec_contract: SpecContract) -> StartupDiagnostics:
    warnings: List[str] = []
    errors: List[str] = []

    if not paths.problem_statement_path.exists():
        errors.append("problem_statement.md is missing.")
    if not paths.output_template_path.exists():
        errors.append("dataset/output.csv template is missing.")

    if not paths.messages_path.exists():
        warnings.append("dataset/messages.csv is absent. Pipeline should emit header-only output when full run layer is implemented.")
    else:
        messages_header = _read_csv_header(paths.messages_path)
        if messages_header == tuple():
            warnings.append("dataset/messages.csv is empty (no header).")

    if not paths.sample_messages_path.exists():
        warnings.append("dataset/sample_messages.csv is absent. Schema-direction checks are skipped.")

    for table_name, table_path in paths.auxiliary_paths.items():
        if not table_path.exists():
            warnings.append(f"Auxiliary table absent: {table_name}; it will be treated as zero-row during full pipeline execution.")

    if spec_contract.required_output_columns and output_contract.column_order != spec_contract.required_output_columns:
        errors.append(
            "Output template header does not match problem statement required output columns. "
            f"template={output_contract.column_order} spec={spec_contract.required_output_columns}"
        )

    if not spec_contract.action_values:
        errors.append("Could not extract allowed `action` values from problem_statement.md.")
    if not spec_contract.message_type_values:
        errors.append("Could not extract allowed `message_type` values from problem_statement.md.")
    if not spec_contract.evidence_empty_value:
        warnings.append("Could not extract evidence empty serialization from spec; default is unresolved.")

    return StartupDiagnostics(warnings=tuple(warnings), errors=tuple(errors))


def load_contract_bundle() -> ContractBundle:
    paths = resolve_paths()
    output_contract = extract_output_contract(paths.output_template_path)
    spec_contract = extract_spec_contract(paths.problem_statement_path)
    diagnostics = run_startup_validation(paths, output_contract, spec_contract)
    return ContractBundle(
        paths=paths,
        output_contract=output_contract,
        spec_contract=spec_contract,
        diagnostics=diagnostics,
    )


def _iter_csv_records(path: Path, expected_schema: Tuple[str, ...]) -> Iterable[Tuple[int, Dict[str, object], List[str]]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.reader(handle)
        try:
            raw_header = next(reader)
        except StopIteration:
            return

        header = [_normalize_csv_value(col) for col in raw_header]
        header_positions: Dict[str, int] = {name: idx for idx, name in enumerate(header)}
        missing_expected = [col for col in expected_schema if col not in header_positions]
        duplicate_header_signature = tuple(header)

        row_number = 1
        for raw_row in reader:
            row_number += 1
            normalized = [_normalize_csv_value(cell) for cell in raw_row]
            if tuple(normalized) == duplicate_header_signature:
                continue

            record: Dict[str, object] = {}
            for column in expected_schema:
                idx = header_positions.get(column)
                if idx is None:
                    record[column] = MISSING
                elif idx >= len(raw_row):
                    record[column] = MISSING
                else:
                    record[column] = _normalize_field(raw_row[idx])
            yield row_number, record, missing_expected


def _sender_entity_key(record: Dict[str, object]) -> str:
    sender_user_id = _as_str(record.get("sender_user_id", MISSING))
    business_id = _as_str(record.get("business_id", MISSING))
    group_id = _as_str(record.get("group_id", MISSING))
    if sender_user_id:
        return f"user:{sender_user_id}"
    if business_id:
        return f"business:{business_id}"
    if group_id:
        return f"group:{group_id}"
    return "sender:unknown"


def load_layer1_indexes(paths: DatasetPaths) -> Layer1Indexes:
    warnings: List[str] = []

    users_by_id: Dict[str, Dict[str, object]] = {}
    groups_by_id: Dict[str, Dict[str, object]] = {}
    group_members_by_group: Dict[str, Set[str]] = {}
    group_members_by_user: Dict[str, Set[str]] = {}
    businesses_by_id: Dict[str, Dict[str, object]] = {}
    user_business_history_by_pair: Dict[Tuple[str, str], List[Dict[str, object]]] = {}
    message_history_intermediate: Dict[Tuple[str, str], MessageHistoryIntermediate] = {}
    message_events_intermediate: Dict[str, MessageEventsIntermediate] = {}
    images_by_id: Dict[str, Dict[str, object]] = {}
    voice_notes_by_id: Dict[str, Dict[str, object]] = {}
    daily_summary_by_user_date: Dict[Tuple[str, str], Dict[str, object]] = {}

    for table_name, expected_schema in EXPECTED_SCHEMAS.items():
        if table_name == "messages.csv":
            continue
        table_path = paths.dataset_dir / table_name
        if not table_path.exists():
            warnings.append(f"{table_name} missing; treating as empty table.")
            continue

        for row_number, record, missing_expected in _iter_csv_records(table_path, expected_schema):
            if missing_expected:
                warnings.append(
                    f"{table_name}: missing expected columns {missing_expected}; row {row_number} used MISSING sentinels."
                )

            if table_name == "users.csv":
                user_id = _as_str(record["user_id"])
                if not user_id:
                    warnings.append(f"{table_name}: dropped row {row_number}; user_id missing.")
                    continue
                users_by_id[user_id] = record
                continue

            if table_name == "groups.csv":
                group_id = _as_str(record["group_id"])
                if not group_id:
                    warnings.append(f"{table_name}: dropped row {row_number}; group_id missing.")
                    continue
                groups_by_id[group_id] = record
                continue

            if table_name == "group_members.csv":
                group_id = _as_str(record["group_id"])
                user_id = _as_str(record["user_id"])
                if not group_id or not user_id:
                    warnings.append(f"{table_name}: dropped row {row_number}; group_id or user_id missing.")
                    continue
                group_members_by_group.setdefault(group_id, set()).add(user_id)
                group_members_by_user.setdefault(user_id, set()).add(group_id)
                continue

            if table_name == "business_accounts.csv":
                business_id = _as_str(record["business_id"])
                if not business_id:
                    warnings.append(f"{table_name}: dropped row {row_number}; business_id missing.")
                    continue
                businesses_by_id[business_id] = record
                continue

            if table_name == "user_business_history.csv":
                user_id = _as_str(record["user_id"])
                business_id = _as_str(record["business_id"])
                if not user_id or not business_id:
                    warnings.append(f"{table_name}: dropped row {row_number}; user_id or business_id missing.")
                    continue
                user_business_history_by_pair.setdefault((user_id, business_id), []).append(record)
                continue

            if table_name == "message_history.csv":
                user_id = _as_str(record["user_id"])
                message_id = _as_str(record["message_id"])
                if not user_id or not message_id:
                    warnings.append(f"{table_name}: dropped row {row_number}; user_id or message_id missing.")
                    continue
                pair_key = (user_id, _sender_entity_key(record))
                aggregate = message_history_intermediate.setdefault(
                    pair_key,
                    {
                        "message_ids": [],
                        "total_messages": 0,
                        "total_forwarded_count": 0,
                        "max_timestamp_utc": None,
                    },
                )
                aggregate["message_ids"].append(message_id)
                aggregate["total_messages"] += 1
                aggregate["total_forwarded_count"] += _parse_int(record.get("forwarded_count", EMPTY)) or 0
                parsed_ts = _parse_timestamp_utc(record.get("created_at", EMPTY))
                current_max = aggregate["max_timestamp_utc"]
                if parsed_ts is not None and (current_max is None or parsed_ts > current_max):
                    aggregate["max_timestamp_utc"] = parsed_ts
                continue

            if table_name == "message_events.csv":
                message_id = _as_str(record["message_id"])
                if not message_id:
                    warnings.append(f"{table_name}: dropped row {row_number}; message_id missing.")
                    continue
                aggregate = message_events_intermediate.setdefault(
                    message_id,
                    {
                        "open_count": 0,
                        "replied_count": 0,
                        "dismissed_count": 0,
                        "muted_count": 0,
                        "reported_count": 0,
                    },
                )
                aggregate["open_count"] += _parse_int(record.get("message_opened", EMPTY)) or 0
                aggregate["replied_count"] += _parse_int(record.get("message_replied", EMPTY)) or 0
                aggregate["dismissed_count"] += _parse_int(record.get("notification_dismissed", EMPTY)) or 0
                aggregate["muted_count"] += _parse_int(record.get("muted_after_message", EMPTY)) or 0
                aggregate["reported_count"] += _parse_int(record.get("message_reported", EMPTY)) or 0
                continue

            if table_name == "images.csv":
                image_id = _as_str(record["image_id"])
                if not image_id:
                    warnings.append(f"{table_name}: dropped row {row_number}; image_id missing.")
                    continue
                images_by_id[image_id] = record
                continue

            if table_name == "voice_notes.csv":
                voice_note_id = _as_str(record["voice_note_id"])
                if not voice_note_id:
                    warnings.append(f"{table_name}: dropped row {row_number}; voice_note_id missing.")
                    continue
                voice_notes_by_id[voice_note_id] = record
                continue

            if table_name == "daily_notification_summary.csv":
                user_id = _as_str(record["user_id"])
                date_value = _as_str(record["date"])
                if not user_id or not date_value:
                    warnings.append(f"{table_name}: dropped row {row_number}; user_id or date missing.")
                    continue
                daily_summary_by_user_date[(user_id, date_value)] = record

    message_history_by_pair: Dict[Tuple[str, str], HistoricalPairAggregate] = {}
    for pair_key, aggregate in message_history_intermediate.items():
        message_ids = sorted(set(aggregate["message_ids"]))
        message_history_by_pair[pair_key] = HistoricalPairAggregate(
            message_ids=tuple(message_ids),
            total_messages=aggregate["total_messages"],
            total_forwarded_count=aggregate["total_forwarded_count"],
            max_timestamp_utc=aggregate["max_timestamp_utc"],
        )

    message_events_by_message_id: Dict[str, MessageEventsAggregate] = {}
    for message_id, aggregate in message_events_intermediate.items():
        message_events_by_message_id[message_id] = MessageEventsAggregate(
            open_count=aggregate["open_count"],
            replied_count=aggregate["replied_count"],
            dismissed_count=aggregate["dismissed_count"],
            muted_count=aggregate["muted_count"],
            reported_count=aggregate["reported_count"],
        )

    return Layer1Indexes(
        users_by_id=users_by_id,
        groups_by_id=groups_by_id,
        group_members_by_group=group_members_by_group,
        group_members_by_user=group_members_by_user,
        businesses_by_id=businesses_by_id,
        user_business_history_by_pair=user_business_history_by_pair,
        message_history_by_pair=message_history_by_pair,
        message_events_by_message_id=message_events_by_message_id,
        images_by_id=images_by_id,
        voice_notes_by_id=voice_notes_by_id,
        daily_summary_by_user_date=daily_summary_by_user_date,
        ingestion_warnings=tuple(warnings),
    )


def iter_messages(paths: DatasetPaths) -> Iterable[StreamMessageRow]:
    expected_schema = EXPECTED_SCHEMAS["messages.csv"]
    if not paths.messages_path.exists():
        return
    row_index = 0
    for _, record, _ in _iter_csv_records(paths.messages_path, expected_schema):
        yield StreamMessageRow(row_index=row_index, values=record)
        row_index += 1


def _assemble_timestamp_context(message_row: StreamMessageRow, users_by_id: Dict[str, Dict[str, object]]) -> TimestampContext:
    timestamp_utc = _parse_timestamp_utc(message_row.values.get("created_at", EMPTY))
    if timestamp_utc is None:
        return TimestampContext(
            timestamp_utc=TIMESTAMP_UNKNOWN,
            user_local_datetime=UNKNOWN_ENTITY,
            local_date=UNKNOWN_ENTITY,
            dnd_active=None,
        )

    user_id = _as_str(message_row.values.get("user_id", MISSING))
    user_record = users_by_id.get(user_id, UNKNOWN_ENTITY)
    timezone_obj = _resolve_user_timezone(user_record)
    if timezone_obj is None:
        local_dt: object = UNKNOWN_ENTITY
        local_date: object = UNKNOWN_ENTITY
        dnd_active: Optional[bool] = None
    else:
        local_dt = timestamp_utc.astimezone(timezone_obj)
        local_date = local_dt.date().isoformat()
        dnd_window = user_record.get("do_not_disturb_window", MISSING) if isinstance(user_record, dict) else MISSING
        dnd_active = _evaluate_dnd(local_dt, dnd_window)

    return TimestampContext(
        timestamp_utc=timestamp_utc,
        user_local_datetime=local_dt,
        local_date=local_date,
        dnd_active=dnd_active,
    )


def _assemble_entity_context(message_row: StreamMessageRow, layer1: Layer1Indexes) -> EntityContext:
    values = message_row.values
    user_id = _as_str(values.get("user_id", MISSING))
    conversation_type = _as_str(values.get("conversation_type", MISSING))
    group_id = _as_str(values.get("group_id", MISSING))
    business_id = _as_str(values.get("business_id", MISSING))
    sender_user_id = _as_str(values.get("sender_user_id", MISSING))
    media_type = _as_str(values.get("media_type", MISSING))
    media_id = _as_str(values.get("media_id", MISSING))

    recipient_user: object = layer1.users_by_id.get(user_id, UNKNOWN_ENTITY)
    sender_entity: object = UNKNOWN_ENTITY
    if conversation_type in ("personal", "group") and sender_user_id:
        sender_entity = layer1.users_by_id.get(sender_user_id, UNKNOWN_ENTITY)
    elif conversation_type == "business" and business_id:
        sender_entity = layer1.businesses_by_id.get(business_id, UNKNOWN_ENTITY)

    group_entity: object = UNKNOWN_ENTITY
    if group_id:
        group_entity = layer1.groups_by_id.get(group_id, UNKNOWN_ENTITY)

    business_entity: object = UNKNOWN_ENTITY
    if business_id:
        business_entity = layer1.businesses_by_id.get(business_id, UNKNOWN_ENTITY)

    media_entity: object = UNKNOWN_ENTITY
    media_lookup_state = "NONE"
    if media_id:
        if media_type == "image":
            media_entity = layer1.images_by_id.get(media_id, UNKNOWN_ENTITY)
        elif media_type == "voice":
            media_entity = layer1.voice_notes_by_id.get(media_id, UNKNOWN_ENTITY)
        else:
            # Unknown media_type still checks both indexes for robustness.
            media_entity = layer1.images_by_id.get(media_id, layer1.voice_notes_by_id.get(media_id, UNKNOWN_ENTITY))
        media_lookup_state = "FOUND" if isinstance(media_entity, dict) else "UNKNOWN_MEDIA"

    return EntityContext(
        recipient_user=recipient_user,
        sender_entity=sender_entity,
        group_entity=group_entity,
        business_entity=business_entity,
        media_entity=media_entity,
        media_lookup_state=media_lookup_state,
    )


def _assemble_evidence_context(message_row: StreamMessageRow, layer1: Layer1Indexes, timestamp: TimestampContext) -> EvidenceContext:
    if not isinstance(timestamp.timestamp_utc, datetime):
        return EvidenceContext(state=NO_EVIDENCE, evidence_message_ids=tuple(), max_timestamp_utc=None)

    user_id = _as_str(message_row.values.get("user_id", MISSING))
    pair_key = (user_id, _sender_entity_key(message_row.values))
    aggregate = layer1.message_history_by_pair.get(pair_key)
    if aggregate is None:
        return EvidenceContext(state=NO_EVIDENCE, evidence_message_ids=tuple(), max_timestamp_utc=None)
    if aggregate.max_timestamp_utc is None or aggregate.max_timestamp_utc >= timestamp.timestamp_utc:
        return EvidenceContext(state=NO_EVIDENCE, evidence_message_ids=tuple(), max_timestamp_utc=aggregate.max_timestamp_utc)
    return EvidenceContext(
        state="HAS_EVIDENCE",
        evidence_message_ids=aggregate.message_ids,
        max_timestamp_utc=aggregate.max_timestamp_utc,
    )


def _assemble_media_features(message_row: StreamMessageRow, entities: EntityContext, evidence: EvidenceContext) -> MediaFeatureContext:
    media_type = _as_str(message_row.values.get("media_type", MISSING)).lower()
    media_type_class = "UNKNOWN_MEDIA_TYPE"
    if media_type in ("image", "voice"):
        media_type_class = media_type
    elif media_type == "":
        media_type_class = "text_or_none"

    size_category: object = UNKNOWN_ENTITY
    duration_category: object = UNKNOWN_ENTITY
    caption_text: object = EMPTY
    sender_media_pattern = "NO_EVIDENCE" if evidence.state == NO_EVIDENCE else "HAS_EVIDENCE"

    # Dataset media index currently exposes only file paths; size/duration/caption are unavailable in Module 2.
    if isinstance(entities.media_entity, dict):
        size_category = UNKNOWN_ENTITY
        duration_category = UNKNOWN_ENTITY
        caption_text = EMPTY

    return MediaFeatureContext(
        media_type_class=media_type_class,
        size_category=size_category,
        duration_category=duration_category,
        caption_text=caption_text,
        sender_media_pattern=sender_media_pattern,
    )


def assemble_layer2_features(layer1: Layer1Indexes, message_rows: Iterable[StreamMessageRow]) -> List[Layer2FeatureRow]:
    feature_rows: List[Layer2FeatureRow] = []
    for message_row in message_rows:
        timestamp_ctx = _assemble_timestamp_context(message_row, layer1.users_by_id)
        entities_ctx = _assemble_entity_context(message_row, layer1)
        evidence_ctx = _assemble_evidence_context(message_row, layer1, timestamp_ctx)
        media_ctx = _assemble_media_features(message_row, entities_ctx, evidence_ctx)

        completeness = {
            "timestamp": "full" if isinstance(timestamp_ctx.timestamp_utc, datetime) else "absent",
            "local_time": "full" if isinstance(timestamp_ctx.user_local_datetime, datetime) else "degraded",
            "recipient_user": "full" if isinstance(entities_ctx.recipient_user, dict) else "absent",
            "sender_entity": "full" if isinstance(entities_ctx.sender_entity, dict) else "degraded",
            "group_entity": "full" if isinstance(entities_ctx.group_entity, dict) else "degraded",
            "business_entity": "full" if isinstance(entities_ctx.business_entity, dict) else "degraded",
            "media_entity": "full" if isinstance(entities_ctx.media_entity, dict) else "degraded",
            "causal_evidence": "full" if evidence_ctx.state == "HAS_EVIDENCE" else "absent",
        }

        feature_rows.append(
            Layer2FeatureRow(
                row_index=message_row.row_index,
                message_id=_as_str(message_row.values.get("message_id", MISSING)),
                timestamp=timestamp_ctx,
                entities=entities_ctx,
                evidence=evidence_ctx,
                media_features=media_ctx,
                completeness=completeness,
            )
        )
    return feature_rows


def _emit_diagnostics(bundle: ContractBundle, layer1: Layer1Indexes, layer2_rows: List[Layer2FeatureRow]) -> None:
    print("=== Module 0+1+2: Bootstrap, Ingestion, Feature Assembly ===", file=sys.stderr)
    print(f"Repo root: {bundle.paths.repo_root}", file=sys.stderr)
    print(f"Output columns: {bundle.output_contract.column_order}", file=sys.stderr)
    print(f"Allowed action values: {bundle.spec_contract.action_values}", file=sys.stderr)
    print(f"Allowed message_type values: {bundle.spec_contract.message_type_values}", file=sys.stderr)
    print(f"Evidence empty serialization: '{bundle.spec_contract.evidence_empty_value}'", file=sys.stderr)
    print(f"Confidence range: {bundle.spec_contract.confidence_min}..{bundle.spec_contract.confidence_max}", file=sys.stderr)
    if bundle.spec_contract.unresolved_open_questions:
        print("Unresolved open questions: " + ", ".join(bundle.spec_contract.unresolved_open_questions), file=sys.stderr)
    print("Memory strategy:", file=sys.stderr)
    for table_name in sorted(MEMORY_STRATEGY):
        print(f"  {table_name}: {MEMORY_STRATEGY[table_name]}", file=sys.stderr)

    print("Layer 1 index sizes:", file=sys.stderr)
    print(f"  users: {len(layer1.users_by_id)}", file=sys.stderr)
    print(f"  groups: {len(layer1.groups_by_id)}", file=sys.stderr)
    print(f"  group_members(group->users): {len(layer1.group_members_by_group)}", file=sys.stderr)
    print(f"  group_members(user->groups): {len(layer1.group_members_by_user)}", file=sys.stderr)
    print(f"  businesses: {len(layer1.businesses_by_id)}", file=sys.stderr)
    print(f"  user_business_history pairs: {len(layer1.user_business_history_by_pair)}", file=sys.stderr)
    print(f"  message_history pairs: {len(layer1.message_history_by_pair)}", file=sys.stderr)
    print(f"  message_events messages: {len(layer1.message_events_by_message_id)}", file=sys.stderr)
    print(f"  images: {len(layer1.images_by_id)}", file=sys.stderr)
    print(f"  voice_notes: {len(layer1.voice_notes_by_id)}", file=sys.stderr)
    print(f"  daily_summary entries: {len(layer1.daily_summary_by_user_date)}", file=sys.stderr)
    print(f"Layer 2 feature rows: {len(layer2_rows)}", file=sys.stderr)
    if layer2_rows:
        timestamp_unknown_count = sum(1 for row in layer2_rows if row.timestamp.timestamp_utc == TIMESTAMP_UNKNOWN)
        unknown_recipient_count = sum(1 for row in layer2_rows if row.entities.recipient_user == UNKNOWN_ENTITY)
        unknown_media_count = sum(1 for row in layer2_rows if row.entities.media_lookup_state == "UNKNOWN_MEDIA")
        no_evidence_count = sum(1 for row in layer2_rows if row.evidence.state == NO_EVIDENCE)
        print(f"  layer2 timestamp_unknown: {timestamp_unknown_count}", file=sys.stderr)
        print(f"  layer2 unknown_recipient: {unknown_recipient_count}", file=sys.stderr)
        print(f"  layer2 unknown_media: {unknown_media_count}", file=sys.stderr)
        print(f"  layer2 no_evidence: {no_evidence_count}", file=sys.stderr)

    for warning in bundle.diagnostics.warnings:
        print(f"WARNING: {warning}", file=sys.stderr)
    for warning in layer1.ingestion_warnings:
        print(f"WARNING: {warning}", file=sys.stderr)
    for error in bundle.diagnostics.errors:
        print(f"ERROR: {error}", file=sys.stderr)


def main() -> int:
    try:
        bundle = load_contract_bundle()
    except FileNotFoundError as exc:
        print(f"ERROR: Required file missing: {exc}", file=sys.stderr)
        return 2
    except ValueError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2

    layer1 = load_layer1_indexes(bundle.paths)
    message_stream = list(iter_messages(bundle.paths))
    layer2_rows = assemble_layer2_features(layer1, message_stream)
    signal_extractor = SignalExtractor()
    intent_evaluator = IntentEvaluator()
    classification_results = [
        intent_evaluator.evaluate(signal_extractor.extract(ClassificationInput(stream, feature_row)))
        for stream, feature_row in zip(message_stream, layer2_rows)
    ]
    _emit_diagnostics(bundle, layer1, layer2_rows)

    if bundle.diagnostics.errors:
        return 2

    decision_engine = DecisionEngine()
    decision_results = [
        decision_engine.decide(DecisionInput(classification_result, feature_row))
        for classification_result, feature_row in zip(classification_results, layer2_rows)
    ]
    message_ids = [_as_str(message_row.values.get("message_id", MISSING)) for message_row in message_stream]
    write_output(
        bundle.paths.output_template_path,
        bundle.output_contract.column_order,
        message_ids,
        [classification_result.message_category for classification_result in classification_results],
        decision_results,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
