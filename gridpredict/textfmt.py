"""Turkish number and date formatting (decimal comma, Turkish month/day names)."""
from __future__ import annotations

import pandas as pd

MONTHS_TR = ["Ocak", "Şubat", "Mart", "Nisan", "Mayıs", "Haziran", "Temmuz", "Ağustos",
             "Eylül", "Ekim", "Kasım", "Aralık"]
DAYS_TR = ["Pazartesi", "Salı", "Çarşamba", "Perşembe", "Cuma", "Cumartesi", "Pazar"]
DAYS_TR_SHORT = ["Pzt", "Sal", "Çar", "Per", "Cum", "Cmt", "Paz"]


def tr_num(value: float, digits: int = 2, signed: bool = False) -> str:
    """0.4233 -> '0,423' (Turkish uses a decimal comma)."""
    text = f"{value:+.{digits}f}" if signed else f"{value:.{digits}f}"
    if text in ("-0" + ("." + "0" * digits if digits else ""),):
        text = text[1:]
    return text.replace("-", "−").replace(".", ",")


def tr_pct(value: float, digits: int = 1) -> str:
    return "%" + tr_num(value, digits)


def tr_date(day, short: bool = False, weekday: bool = True) -> str:
    """'2010-04-14' -> '14 Nisan 2010 Çarşamba' or, short, '14 Nis Çar'."""
    d = pd.Timestamp(day)
    if short:
        return f"{d.day} {MONTHS_TR[d.month - 1][:3]} {DAYS_TR_SHORT[d.day_of_week]}"
    text = f"{d.day} {MONTHS_TR[d.month - 1]} {d.year}"
    return f"{text} {DAYS_TR[d.day_of_week]}" if weekday else text


# ------------------------------------------------------------------ clock times in Turkish prose
# Turkish suffixes follow the last spoken word of the hour ("on altı" -> 16.00'da).
_HOUR_WORD = ["sıfır", "bir", "iki", "üç", "dört", "beş", "altı", "yedi", "sekiz", "dokuz", "on",
              "bir", "iki", "üç", "dört", "beş", "altı", "yedi", "sekiz", "dokuz", "yirmi",
              "bir", "iki", "üç", "dört"]
# word -> (locative, dative, ablative, accusative)
_SUFFIX = {
    "sıfır": ("da", "a", "dan", "ı"), "bir": ("de", "e", "den", "i"), "iki": ("de", "ye", "den", "yi"),
    "üç": ("te", "e", "ten", "ü"), "dört": ("te", "e", "ten", "ü"), "beş": ("te", "e", "ten", "i"),
    "altı": ("da", "ya", "dan", "yı"), "yedi": ("de", "ye", "den", "yi"), "sekiz": ("de", "e", "den", "i"),
    "dokuz": ("da", "a", "dan", "u"), "on": ("da", "a", "dan", "u"), "yirmi": ("de", "ye", "den", "yi"),
}


def hhmm(hour: int) -> str:
    """16 -> '16.00' (Turkish writes clock times with a dot). 24 is kept as '24.00' (end of day)."""
    hour = int(hour)
    return "24.00" if hour == 24 else f"{hour % 24:02d}.00"


def _saat(hour: int, case: int) -> str:
    return f"{hhmm(hour)}'{_SUFFIX[_HOUR_WORD[int(hour) % 25]][case]}"


def saat_de(hour: int) -> str:
    """Locative: 16 -> "16.00'da", 13 -> "13.00'te"."""
    return _saat(hour, 0)


def saat_e(hour: int) -> str:
    """Dative: 16 -> "16.00'ya", 14 -> "14.00'e"."""
    return _saat(hour, 1)


def saat_den(hour: int) -> str:
    """Ablative: 16 -> "16.00'dan", 13 -> "13.00'ten"."""
    return _saat(hour, 2)


def saat_i(hour: int) -> str:
    """Accusative: 16 -> "16.00'yı", 14 -> "14.00'ü"."""
    return _saat(hour, 3)


# ------------------------------------------------------------------ suffixes after numbers ("60'ında", "92'sinde")
_ONES = ["", "bir", "iki", "üç", "dört", "beş", "altı", "yedi", "sekiz", "dokuz"]
_TENS = ["", "on", "yirmi", "otuz", "kırk", "elli", "altmış", "yetmiş", "seksen", "doksan"]
_VOWELS = "aeıioöuü"


def _last_word(value) -> str:
    """Last spoken word of a number as written in Turkish text: 60 -> 'altmış', '85,8' -> 'sekiz'."""
    text = str(value).strip().lstrip("%+−-")
    part = text.split(",")[-1] if "," in text else text.replace(".", "")
    n = int(part)
    if n == 0:
        return "sıfır"
    if n % 10:
        return _ONES[n % 10]
    if n % 100:
        return _TENS[(n // 10) % 10]
    if n % 1000:
        return "yüz"
    return "bin" if n % 1_000_000 else "milyon"


def _harmony(word: str) -> str:
    last = [ch for ch in word if ch in _VOWELS][-1]
    return {"a": "ı", "ı": "ı", "e": "i", "i": "i", "o": "u", "u": "u", "ö": "ü", "ü": "ü"}[last]


def iyelik(value) -> str:
    """Third-person possessive after a number: 60'ı, 24'ü, 28'i, 92'si, 126'sı, 100'ü."""
    word = _last_word(value)
    v = _harmony(word)
    return f"{value}'{'s' if word[-1] in _VOWELS else ''}{v}"


def iyelik_de(value) -> str:
    """Possessive + locative after a number: 60'ında, 24'ünde, 92'sinde, 126'sında."""
    base = iyelik(value)
    return base + ("nda" if base[-1] in "ıu" else "nde")
