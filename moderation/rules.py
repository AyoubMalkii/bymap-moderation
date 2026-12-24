"""Step 1 of the cascade: high-precision rules.

Rules only fire on combinations that are very unlikely in a legitimate post
(for example "a phone number AND a request to send money first"). A single
signal such as a phone number or the word "promo" never decides on its own,
because local shops post exactly that every day.

Each rule returns the label it votes for and a human-readable reason.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

from .normalize import PHONE_RE, URL_RE, normalize_arabic


@dataclass(frozen=True)
class RuleHit:
    label: str
    rule: str
    reason: str


def _kw(*words: str) -> re.Pattern:
    return re.compile("|".join(words), re.IGNORECASE)


# Requests to send / pay money (FR, Arabic script, Arabizi)
MONEY_REQUEST = _kw(
    r"\benvoye[zr]\b", r"\bpaye[zr]\b", r"\bvirement\b", r"\btransfert\b", r"western\s*union",
    r"frais (?:de|du) (?:livraison|dossier|transfert)", r"\bavance\b", r"\bd17\b.*\b(?:envoy|ab3ath|ابعث)",
    r"ab3ath", r"khalles", r"\bfrais\b",
    r"ابعث", r"خلص", r"بالتحويل", r"بفيرمو", r"عربون", r"مصاريف", r"بالويسترن",
)
# Requests for credentials / banking data
CREDENTIALS = _kw(
    r"code (?:de )?(?:la )?carte", r"num[ée]ro (?:de )?(?:la )?carte", r"numero el carte",
    r"code re[çc]u", r"identifiants", r"infos bancaires", r"\bcin\b", r"code mta3 el carte",
    r"الكود", r"نومرو الكارطه", r"المعلومات البنكيه", r"بطاقه التعريف",
)
# "You won" / prize bait
PRIZE = _kw(
    r"vous avez gagn[ée] (?:un|une|le|\d)", r"\bgagnant\b", r"gros lot", r"tirage", r"rba7t\b",
    r"\bjeyza\b", r"ربحت", r"الجايزه", r"سحب",
)
URGENCY = _kw(r"\burgent\b", r"\bsuspendu", r"bloqu[ée]", r"\b3ajel\b", r"عاجل", r"يتسكر", r"محبوس", r"ma7bous", r"bech yetsakker")
SHORTENER = re.compile(r"\b(?:bit\.ly|tinyurl\.com|t\.co|goo\.gl|cutt\.ly)/\S+", re.IGNORECASE)
IP_LINK = re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}/\S*")
RISKY_TLD = re.compile(r"\b[\w-]+\.(?:xyz|top|click|link)\b", re.IGNORECASE)


def _prep(text: str) -> str:
    return normalize_arabic(text.lower())


def scam_rules(text: str) -> list[RuleHit]:
    t = _prep(text)
    hits: list[RuleHit] = []
    has_phone = bool(PHONE_RE.search(t))
    money = bool(MONEY_REQUEST.search(t))
    suspicious_link = bool(SHORTENER.search(t) or IP_LINK.search(t) or RISKY_TLD.search(t))

    if has_phone and money:
        hits.append(RuleHit("scam", "phone+money", "phone number together with a request to send money"))
    if PRIZE.search(t) and (money or CREDENTIALS.search(t)):
        hits.append(RuleHit("scam", "prize+payment", "prize announcement that asks for a payment or personal data"))
    if CREDENTIALS.search(t) and (suspicious_link or has_phone or URGENCY.search(t)):
        hits.append(RuleHit("scam", "credentials", "asks for card code, ID or login details"))
    if suspicious_link and (URGENCY.search(t) or money or PRIZE.search(t)):
        hits.append(RuleHit("scam", "suspicious-link", "shortened, IP or risky-domain link combined with urgency or payment"))
    return hits


def spam_rules(text: str) -> list[RuleHit]:
    hits: list[RuleHit] = []
    urls = URL_RE.findall(text)
    if len(urls) >= 2 and len(set(u.lower() for u in urls)) < len(urls):
        hits.append(RuleHit("spam", "repeated-link", "the same link is repeated"))
    words = re.findall(r"\w+", text.lower())
    if len(words) >= 6:
        # share of the most frequent word, ignoring very short function words
        content = [w for w in words if len(w) > 2]
        if content:
            top = max(content.count(w) for w in set(content))
            if top >= 4 and top / len(words) >= 0.4:
                hits.append(RuleHit("spam", "repetition", "one word makes up most of the message"))
    return hits


def apply_rules(text: str) -> RuleHit | None:
    """Return the first decisive rule hit (scam takes precedence over spam)."""
    hits = scam_rules(text) or spam_rules(text)
    return hits[0] if hits else None
