"""Text normalisation: lower-casing, tokenising, spelling correction, light stemming."""
import difflib
import re

STOPWORDS = {
    "a", "an", "the", "i", "me", "my", "we", "our", "you", "your", "u", "it", "is", "are",
    "am", "be", "do", "does", "did", "can", "could", "would", "should", "will", "to", "of",
    "in", "on", "at", "for", "with", "and", "or", "there", "this", "that", "what", "which",
    "how", "please", "any", "anything", "some", "have", "has", "get", "if", "so", "too",
    "like", "want", "need", "s", "d", "m", "ll", "re", "ve", "just", "also", "by", "from",
    "about", "up", "out", "i'm", "its", "here",
    "am", "pm",  # times of day carry no intent information
}

# Common chat abbreviations expanded before anything else.
SLANG = {"u": "you", "ur": "your", "pls": "please", "plz": "please", "wat": "what",
         "wht": "what", "r": "are", "thx": "thanks", "ty": "thanks", "im": "i",
         "whats": "what", "wats": "what", "dont": "do", "u'r": "you"}

_TOKEN = re.compile(r"[a-z0-9]+")


def tokenize(text: str) -> list[str]:
    tokens = _TOKEN.findall(text.lower().replace("wi-fi", "wifi"))
    return [SLANG.get(t, t) for t in tokens]


def stem(word: str) -> str:
    """Very small suffix stripper (enough to merge 'reservations'/'reserve', 'delivers'/'deliver')."""
    for suffix in ("ations", "ation", "ings", "ing", "ies", "ed", "es", "s", "e"):
        if word.endswith(suffix) and len(word) - len(suffix) >= 3:
            return word[: -len(suffix)]
    return word


class Normalizer:
    """Maps raw text to a list of stemmed content tokens, correcting typos
    against the vocabulary seen in the training phrases."""

    def __init__(self, cutoff: float = 0.75):
        self.cutoff = cutoff
        self.vocab: set[str] = set()

    def fit(self, texts):
        self.vocab = {t for text in texts for t in tokenize(text)
                      if t not in STOPWORDS and len(t) > 1}
        return self

    def correct(self, token: str) -> str:
        if token in self.vocab or token in STOPWORDS or len(token) < 3 or token.isdigit():
            return token
        # Typos rarely change the first letter; requiring it stops real words that are
        # simply unknown from being "corrected" into something else (flat -> late).
        candidates = [w for w in self.vocab if w[0] == token[0]]
        match = difflib.get_close_matches(token, candidates, n=1, cutoff=self.cutoff)
        return match[0] if match else token

    def analyse(self, text: str) -> dict:
        raw = tokenize(text)
        corrected = [self.correct(t) for t in raw]
        content = [t for t in corrected if t not in STOPWORDS and not t.isdigit()]
        known = [t for t in content if t in self.vocab]
        return {
            "tokens": [stem(t) for t in content],
            "corrections": {r: c for r, c in zip(raw, corrected) if r != c},
            "known_ratio": len(known) / len(content) if content else 0.0,
            "n_known": len(known),
        }

    def __call__(self, text: str) -> str:
        return " ".join(self.analyse(text)["tokens"])
