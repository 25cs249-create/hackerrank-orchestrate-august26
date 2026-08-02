from __future__ import annotations

from dataclasses import dataclass

from classification_engine import Module3ClassificationResult


@dataclass(frozen=True)
class DecisionInput:
    classification: Module3ClassificationResult
    features: object


@dataclass(frozen=True)
class Module4DecisionResult:
    action: str
    confidence: float
    reason: str
    evidence_message_ids: str


def _evidence_message_ids(features: object) -> str:
    """Preserve Module 2 evidence order without sorting or deduplication."""
    evidence = getattr(features, "evidence", None)
    message_ids = getattr(evidence, "evidence_message_ids", None)
    if not isinstance(message_ids, tuple) or not message_ids:
        return "none"
    return ";".join(str(message_id) for message_id in message_ids)


class DecisionEngine:
    def decide(self, input_data: DecisionInput) -> Module4DecisionResult:
        classification = input_data.classification

        # Rule 1: confirmed scam signals are always suppressed.
        if classification.scam_signal:
            action = "mute"
            reason = "SCAM_PATTERN_MATCH"
        # Rule 2: confirmed spam signals are always suppressed.
        elif classification.spam_signal:
            action = "mute"
            reason = "SPAM_PATTERN_MATCH"
        # Rule 3: OTP and transaction urgency signals interrupt immediately.
        elif classification.urgency_signal:
            action = "notify"
            reason = "URGENT_SIGNAL"
        # Rule 4: event messages notify unless the DND window is active.
        elif classification.message_category == "event":
            if classification.quiet_hour_sensitivity_signal:
                action = "digest"
                reason = "EVENT_QUIET_HOURS"
            else:
                action = "notify"
                reason = "EVENT_MESSAGE"
        # Rule 5: personal or recognized-group messages notify unless DND is active.
        elif classification.personal_relevance_signal or classification.group_relevance_signal:
            if classification.quiet_hour_sensitivity_signal:
                action = "digest"
                reason = "PERSONAL_OR_GROUP_QUIET_HOURS"
            else:
                action = "notify"
                reason = "PERSONAL_OR_GROUP_MESSAGE"
        # Rule 6: business-relevant messages are delivered later.
        elif classification.business_relevance_signal:
            action = "digest"
            reason = "BUSINESS_MESSAGE"
        # Rule 7: fatigue applies only after every higher-priority rule has missed.
        elif classification.fatigue_sensitivity_signal:
            action = "mute"
            reason = "FATIGUE_SENSITIVE_MESSAGE"
        # Rule 8: remaining trusted or multimodal messages are delivered later.
        elif classification.trust_signal or classification.multimodal_relevance_signal:
            action = "digest"
            reason = "DEFAULT_DIGEST"
        # Rule 9: all other messages are low relevance and suppressed.
        else:
            action = "mute"
            reason = "LOW_RELEVANCE"

        # Confidence tier 1: scam and spam signals are the strongest determinations.
        if classification.scam_signal or classification.spam_signal:
            confidence = 0.95
        # Confidence tier 2: urgency signals are the next strongest determinations.
        elif classification.urgency_signal:
            confidence = 0.90
        # Confidence tier 3: event, personal, and group relevance are direct context signals.
        elif (
            classification.message_category == "event"
            or classification.personal_relevance_signal
            or classification.group_relevance_signal
        ):
            confidence = 0.85
        # Confidence tier 4: trusted and business-relevant messages have supporting context.
        elif classification.trust_signal or classification.business_relevance_signal:
            confidence = 0.75
        # Confidence tier 5: all remaining deterministic decisions use the base tier.
        else:
            confidence = 0.60

        return Module4DecisionResult(
            action=action,
            confidence=confidence,
            reason=reason,
            evidence_message_ids=_evidence_message_ids(input_data.features),
        )
