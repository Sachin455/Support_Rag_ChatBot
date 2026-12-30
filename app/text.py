"""Small tokenizer shared by keyword search and the offline embedder."""
import re

STOP = set("""a an and are as at be been but by can could did do does for from get got had has have how i if in into
is it its me my no not of on or our please should so tell than that the their them then there these they this to us
was we were what when where which who why will with would you your about am any just like want need much many long
hi hello thanks also""".split())


def stem(word: str) -> str:
    for suffix in ("ing", "ed", "es", "s"):
        if word.endswith(suffix) and len(word) - len(suffix) >= 3 and not word.endswith("ss"):
            word = word[:-len(suffix)]
            break
    return word[:-1] if word.endswith("e") and len(word) > 3 else word


def tokenize(text: str) -> list[str]:
    return [stem(w) for w in re.findall(r"[a-z0-9]+", text.lower()) if w not in STOP]
