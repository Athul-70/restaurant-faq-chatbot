"""Naive Bayes intent classifier for the restaurant FAQ.

Pipeline: question -> normalise (typo correction + stemming) -> bag of words (uni+bigrams)
-> Multinomial Naive Bayes -> intent + probability -> answer, or a fallback when the
question looks out of scope.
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


@dataclass
class Reply:
    answer: str
    intent: str | None          # None = fallback / refusal
    confidence: float
    predicted: str              # best intent even when rejected
    known_ratio: float
    corrections: dict = field(default_factory=dict)


class FAQChatbot:
    def __init__(self, data_path: str | Path = DATA, threshold: float = 0.40,
                 min_known_ratio: float = 0.5, alpha: float = 0.05):
        self.kb = json.loads(Path(data_path).read_text(encoding="utf-8"))
        self.answers = {i["tag"]: i["answer"] for i in self.kb["intents"]}
        self.fallback = self.kb["fallback_answer"]
        self.threshold = threshold
        self.min_known_ratio = min_known_ratio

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

    def ask(self, question: str) -> Reply:
        # 'help' is a fixed command (the fallback message tells users to type it).
        if question.strip().lower().strip("?!. ") in HELP_COMMANDS:
            return Reply(self.answers["help"], "help", 1.0, "help", 1.0)
        info = self.normalizer.analyse(question)
        probs = self.model.predict_proba([question])[0]
        best = probs.argmax()
        intent = self.model.classes_[best]
        conf = float(probs[best])

        in_scope = info["n_known"] > 0 and info["known_ratio"] >= self.min_known_ratio
        if in_scope and conf >= self.threshold and intent == REFUSAL_INTENT:
            return Reply(self.answers[intent], None, conf, intent,
                         info["known_ratio"], info["corrections"])
        if in_scope and conf >= self.threshold:
            return Reply(self.answers[intent], intent, conf, intent,
                         info["known_ratio"], info["corrections"])
        return Reply(self.fallback, None, conf, intent,
                     info["known_ratio"], info["corrections"])
