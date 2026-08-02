from __future__ import annotations

from dataclasses import dataclass
from patterns import (
    EVENT_PATTERN,
    GREETING_PATTERN,
    OTP_DIGITS_PATTERN,
    OTP_PATTERN,
    PROMO_PATTERN,
    SCAM_PATTERN,
    TRANSACTION_PATTERN,
)


@dataclass(frozen=True)
class ClassificationInput:
    stream: object
    features: object


@dataclass(frozen=True)
class ParsedSignals:
    text: str
    forwarded_count: int
    has_recipient_user: bool
    has_group_entity: bool
    has_business_entity: bool
    is_verified_business: bool
    sender_in_contacts: bool
    has_evidence: bool
    dnd_active: bool
    has_multimodal_media: bool
    scam_match: bool
    otp_match: bool
    otp_digits_match: bool
    transaction_match: bool
    event_match: bool
    promo_match: bool
    greeting_match: bool


@dataclass(frozen=True)
class Module3ClassificationResult:
    message_category: str
    urgency_signal: bool
    trust_signal: bool
    spam_signal: bool
    scam_signal: bool
    business_relevance_signal: bool
    personal_relevance_signal: bool
    group_relevance_signal: bool
    fatigue_sensitivity_signal: bool
    quiet_hour_sensitivity_signal: bool
    multimodal_relevance_signal: bool


def _mapping_value(value: object, key: str) -> object:
    if isinstance(value, dict):
        return value.get(key)
    return None


def _field_value(value: object, field_name: str) -> object:
    return getattr(value, field_name, None)


def _flag_is_set(value: object) -> bool:
    return value is True or value == 1 or value == "1"


def _non_negative_int(value: object) -> int:
    if isinstance(value, int):
        return max(0, value)
    if isinstance(value, str):
        try:
            return max(0, int(value.strip()))
        except ValueError:
            return 0
    return 0


class SignalExtractor:
    def extract(self, input_data: ClassificationInput) -> ParsedSignals:
        stream_values = _field_value(input_data.stream, "values")
        raw_text = _mapping_value(stream_values, "message_text")
        text = raw_text if isinstance(raw_text, str) else ""
        forwarded_count = _non_negative_int(_mapping_value(stream_values, "forwarded_count"))

        entities = _field_value(input_data.features, "entities")
        completeness = _field_value(input_data.features, "completeness")
        timestamp = _field_value(input_data.features, "timestamp")
        media_features = _field_value(input_data.features, "media_features")

        recipient_user = _field_value(entities, "recipient_user")
        sender_entity = _field_value(entities, "sender_entity")
        group_entity = _field_value(entities, "group_entity")
        business_entity = _field_value(entities, "business_entity")
        business_verified = _mapping_value(business_entity, "verified")
        sender_in_contacts = _flag_is_set(_mapping_value(sender_entity, "is_in_contacts"))

        has_recipient_user = _mapping_value(completeness, "recipient_user") == "full"
        has_group_entity = _mapping_value(completeness, "group_entity") == "full"
        has_business_entity = _mapping_value(completeness, "business_entity") == "full"
        has_evidence = _mapping_value(completeness, "causal_evidence") == "full"
        dnd_active = _field_value(timestamp, "dnd_active") is True
        media_type_class = _field_value(media_features, "media_type_class")
        has_multimodal_media = media_type_class in ("image", "voice")

        return ParsedSignals(
            text=text,
            forwarded_count=forwarded_count,
            has_recipient_user=has_recipient_user,
            has_group_entity=has_group_entity,
            has_business_entity=has_business_entity,
            is_verified_business=_flag_is_set(business_verified),
            sender_in_contacts=sender_in_contacts,
            has_evidence=has_evidence,
            dnd_active=dnd_active,
            has_multimodal_media=has_multimodal_media,
            scam_match=SCAM_PATTERN.search(text) is not None,
            otp_match=OTP_PATTERN.search(text) is not None,
            otp_digits_match=OTP_DIGITS_PATTERN.search(text) is not None,
            transaction_match=TRANSACTION_PATTERN.search(text) is not None,
            event_match=EVENT_PATTERN.search(text) is not None,
            promo_match=PROMO_PATTERN.search(text) is not None,
            greeting_match=GREETING_PATTERN.match(text) is not None,
        )


class IntentEvaluator:
    def evaluate(self, signals: ParsedSignals) -> Module3ClassificationResult:
        spam_signal = signals.forwarded_count > 5 and not signals.is_verified_business
        personal_relevance_signal = (
            signals.has_recipient_user
            and not signals.has_group_entity
            and not signals.has_business_entity
        )

        if signals.scam_match:
            message_category = "scam"
        elif spam_signal:
            message_category = "spam"
        elif signals.otp_match and signals.otp_digits_match:
            message_category = "urgent"
        elif signals.transaction_match:
            message_category = "payment"
        elif signals.event_match:
            message_category = "event"
        elif signals.has_business_entity and signals.promo_match:
            message_category = "promotion"
        elif signals.has_business_entity:
            message_category = "business_update"
        elif signals.forwarded_count > 0:
            message_category = "forward"
        elif signals.greeting_match:
            message_category = "greeting"
        elif personal_relevance_signal or signals.sender_in_contacts:
            message_category = "personal"
        else:
            message_category = "unknown"

        return Module3ClassificationResult(
            message_category=message_category,
            urgency_signal=(signals.otp_match and signals.otp_digits_match) or signals.transaction_match,
            trust_signal=(
                signals.is_verified_business or signals.sender_in_contacts or signals.has_evidence
            ),
            spam_signal=spam_signal,
            scam_signal=signals.scam_match,
            business_relevance_signal=signals.has_business_entity,
            personal_relevance_signal=personal_relevance_signal,
            group_relevance_signal=signals.has_group_entity,
            fatigue_sensitivity_signal=signals.promo_match or signals.forwarded_count > 5,
            quiet_hour_sensitivity_signal=signals.dnd_active,
            multimodal_relevance_signal=signals.has_multimodal_media,
        )
