"""Naive Bayes intent classifier for the restaurant FAQ.

Pipeline: question -> normalise (typo correction + stemming) -> bag of words (uni+bigrams)
-> Multinomial Naive Bayes -> intent + probability -> answer, a refusal, or a fallback
when the question looks out of scope.

The two rejection settings can be changed per question (``ask(q, threshold=0.3)``), so the
console and web interfaces can show how they trade answered questions against wrong guesses.
The defaults (0.40 / 0.50) were chosen on data/validation.csv and are used for all reported results.
"""
import json
from dataclasses import dataclass, field
from pathlib import Path

from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline

from .preprocess import Normalizer

DATA = Path(__file__).resolve().parent.parent / "data" / "faq.json"
HELP_COMMANDS = {"help", "commands", "topics", "what can you do", "what can i ask",
                 "what can i ask you", "what do you know", "how does this work"}
REFUSAL_INTENT = "not_in_knowledge_base"   # trained like any intent, answered as a refusal

DEFAULT_THRESHOLD = 0.40
DEFAULT_MIN_KNOWN_RATIO = 0.50


@dataclass
class Reply:
    answer: str
    intent: str | None          # answered intent; None = refusal / fallback
    confidence: float           # probability of the best intent
    predicted: str              # best intent even when rejected
    known_ratio: float          # share of content words the model knows
    corrections: dict = field(default_factory=dict)   # typo fixes, e.g. {"crad": "card"}
    status: str = "answer"      # "answer" | "refusal" | "fallback" | "help"
    reason: str = ""            # why the bot answered or rejected, for debug output
    top: list = field(default_factory=list)            # [(intent, probability), ...] top 3


class FAQChatbot:
    def __init__(self, data_path: str | Path = DATA, threshold: float = DEFAULT_THRESHOLD,
                 min_known_ratio: float = DEFAULT_MIN_KNOWN_RATIO, alpha: float = 0.05):
        self.kb = json.loads(Path(data_path).read_text(encoding="utf-8"))
        self.answers = {i["tag"]: i["answer"] for i in self.kb["intents"]}
        self.fallback = self.kb["fallback_answer"]
        self.threshold = threshold
        self.min_known_ratio = min_known_ratio
        self.alpha = alpha

        texts, labels = [], []
        for intent in self.kb["intents"]:
            for p in intent["patterns"]:
                texts.append(p)
                labels.append(intent["tag"])
            # Items named in the answer (e.g. "tiramisu", "Aperol Spritz") are added as
            # one-word/short examples so a question about a single item is recognised.
            for k in intent.get("keywords", []):
                texts.append(k)
                labels.append(intent["tag"])
        self.training_texts = texts

        self.normalizer = Normalizer().fit(texts)
        self.model = Pipeline([
            ("bow", CountVectorizer(analyzer=self._features)),   # unigrams + bigrams
            ("nb", MultinomialNB(alpha=alpha)),
        ])
        self.model.fit(texts, labels)

    def _features(self, text: str) -> list[str]:
        toks = self.normalizer.analyse(text)["tokens"]
        return toks + [f"{a}_{b}" for a, b in zip(toks, toks[1:])]

    def ask(self, question: str, threshold: float | None = None,
            min_known_ratio: float | None = None) -> Reply:
        threshold = self.threshold if threshold is None else threshold
        min_known = self.min_known_ratio if min_known_ratio is None else min_known_ratio

        # 'help' is a fixed command (the fallback message tells users to type it).
        if question.strip().lower().strip("?!. ") in HELP_COMMANDS:
            return Reply(self.answers["help"], "help", 1.0, "help", 1.0,
                         status="help", reason="help command", top=[("help", 1.0)])

        info = self.normalizer.analyse(question)
        probs = self.model.predict_proba([question])[0]
        order = probs.argsort()[::-1]
        top = [(str(self.model.classes_[i]), float(probs[i])) for i in order[:3]]
        intent, conf = top[0]
        base = dict(confidence=conf, predicted=intent, known_ratio=info["known_ratio"],
                    corrections=info["corrections"], top=top)

        if info["n_known"] == 0 or info["known_ratio"] < min_known:
            return Reply(self.fallback, None, status="fallback",
                         reason=f"only {info['known_ratio']:.0%} of the words are known "
                                f"(minimum {min_known:.0%})", **base)
        if conf < threshold:
            return Reply(self.fallback, None, status="fallback",
                         reason=f"probability {conf:.2f} is below the threshold {threshold:.2f}",
                         **base)
        if intent == REFUSAL_INTENT:
            return Reply(self.answers[intent], None, status="refusal",
                         reason="classified as a question the knowledge base cannot answer",
                         **base)
        return Reply(self.answers[intent], intent, status="answer",
                     reason=f"probability {conf:.2f} ≥ threshold {threshold:.2f}", **base)
