"""Text normalisation and script detection.

Design notes
- Arabizi uses digits as letters (3 = ع, 7 = ح, 9 = ق, 5 = خ, 2 = ء), so digits
  inside words are kept; only stand-alone phone-like numbers are masked.
- Arabic script is normalised (alef variants, ta marbuta, alif maqsura,
  diacritics, tatweel) so spelling variants share character n-grams.
- URLs and phone numbers are replaced by placeholder tokens so the model learns
  "there is a link / a number" rather than memorising one specific link.
"""
from __future__ import annotations

import re
import unicodedata

URL_RE = re.compile(
    r"(?:https?://|www\.)\S+"                       # explicit URLs
    r"|\b(?:\d{1,3}\.){3}\d{1,3}(?:/\S*)?"          # IP-literal links
    r"|\b[\w-]+(?:\.[\w-]+)*\.(?:com|net|org|tn|xyz|top|shop|click|info|biz|ly|link|online|site)(?:/\S*)?",
    re.IGNORECASE,
)
# Tunisian-style mobile numbers: 8 digits, optionally grouped (20 111 222, 20111222, +216 ...)
PHONE_RE = re.compile(r"(?:\+?216[\s.-]?)?\b\d{2}[\s.-]?\d{3}[\s.-]?\d{3}\b")

_AR_DIACRITICS = re.compile(r"[\u0610-\u061A\u064B-\u065F\u0670\u06D6-\u06ED]")
_ARABIC_CHAR = re.compile(r"[\u0600-\u06FF]")
_LATIN_CHAR = re.compile(r"[A-Za-zÀ-ÿ]")
# A digit glued to letters, typical of Arabizi: "3aslema", "s5oun", "7atta"
_ARABIZI_DIGIT = re.compile(r"[a-z][2-9]|[2-9][a-z]", re.IGNORECASE)
# digits glued to units are French/English, not Arabizi: "7h", "24h", "20dt", "5kg"
_UNIT = re.compile(r"\b\d+(?:h|dt|tnd|kg|km|min|mn|%)\b", re.IGNORECASE)
_ARABIZI_WORDS = {
    "barcha", "behi", "behya", "chkoun", "mta3", "mte3ek", "mte3i", "houni", "hedha",
    "hedhi", "ya3tikom", "bech", "bark", "tawa", "lyoum", "ghodwa", "mouch", "ama",
    "kifech", "3la", "fel", "mel", "el", "w", "ya", "chay", "7ouma", "nhar",
}


def normalize_arabic(text: str) -> str:
    text = _AR_DIACRITICS.sub("", text)
    text = text.replace("\u0640", "")  # tatweel
    text = re.sub("[إأآٱ]", "ا", text)
    text = text.replace("ة", "ه").replace("ى", "ي")
    return text


def mask_entities(text: str) -> str:
    text = URL_RE.sub(" URLTOKEN ", text)
    text = PHONE_RE.sub(" PHONETOKEN ", text)
    return text


def normalize(text: str) -> str:
    """Normalisation used before the statistical model."""
    text = unicodedata.normalize("NFKC", text)
    text = mask_entities(text)
    text = normalize_arabic(text)
    text = text.lower()
    # squeeze long letter repetitions: "aaaaaaa" -> "aaa" (keeps the "elongation" signal)
    text = re.sub(r"(.)\1{3,}", r"\1\1\1", text)
    return re.sub(r"\s+", " ", text).strip()


def detect_script(text: str) -> str:
    """Return 'ar' (Arabic script), 'arabizi' or 'fr' (Latin script, non-Arabizi).

    Heuristic, used by the API only: the evaluation uses the gold script labels.
    """
    stripped = PHONE_RE.sub(" ", URL_RE.sub(" ", text))
    stripped = _UNIT.sub(" ", stripped)
    n_ar = len(_ARABIC_CHAR.findall(stripped))
    n_lat = len(_LATIN_CHAR.findall(stripped))
    if n_ar >= n_lat:
        return "ar"
    words = re.findall(r"[\w']+", stripped.lower())
    digit_words = sum(1 for w in words if _ARABIZI_DIGIT.search(w))
    lexicon_hits = sum(1 for w in words if w in _ARABIZI_WORDS)
    if digit_words >= 1 or lexicon_hits >= 2:
        return "arabizi"
    return "fr"
