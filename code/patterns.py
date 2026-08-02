from __future__ import annotations

import re


OTP_PATTERN = re.compile(
    r"\b(?:otp|one[\s-]?time(?:[\s-]?(?:password|code))?|verification[\s-]?code|passcode)\b",
    re.IGNORECASE,
)
OTP_DIGITS_PATTERN = re.compile(r"\b\d{4,8}\b")
TRANSACTION_PATTERN = re.compile(
    r"\b(?:transaction|payment|paid|pay(?:ment)?\s+(?:due|received)|debited|credited|refund|invoice|receipt)\b",
    re.IGNORECASE,
)
SCAM_PATTERN = re.compile(
    r"\b(?:scam|fraud|phishing|smishing|fake\s+(?:offer|link|account)|verify\s+your\s+(?:account|identity))\b",
    re.IGNORECASE,
)
PROMO_PATTERN = re.compile(
    r"\b(?:sale|offer|discount|deal|promo(?:tion)?|cashback|coupon|buy\s+now|limited\s+time)\b",
    re.IGNORECASE,
)
OPERATIONAL_PATTERN = re.compile(
    r"\b(?:update|scheduled|delivered|shipped|confirmed|maintenance|service)\b",
    re.IGNORECASE,
)
EVENT_PATTERN = re.compile(
    r"\b(?:event|meeting|appointment|rsvp|invite|invitation|webinar|workshop|today|tomorrow)\b",
    re.IGNORECASE,
)
GREETING_PATTERN = re.compile(r"(?:hi|hello|hey|good\s+(?:morning|afternoon|evening))\b", re.IGNORECASE)
