"""Automated checks.  Run with:  python -m pytest -q"""
import csv
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from chatbot import FAQChatbot  # noqa: E402


@pytest.fixture(scope="module")
def bot():
    return FAQChatbot()


# At least 5 different questions answered correctly (assignment requirement).
@pytest.mark.parametrize("question, intent, must_contain", [
    ("What are your opening hours?", "opening_hours", "12:00 to 22:00"),
    ("How can I make a reservation?", "reservation", "book a table"),
    ("Do you have vegetarian dishes?", "vegetarian_vegan", "vegetarian"),
    ("What payment methods do you accept?", "payment_methods", "Google Pay"),
    ("Do you offer delivery?", "delivery_takeaway", "Wolt"),
    ("menu", "menu", "Italian food"),
    ("ice cream available", "desserts", "gelato"),
])
def test_answers_faq_questions(bot, question, intent, must_contain):
    r = bot.ask(question)
    assert r.intent == intent
    assert must_contain in r.answer


@pytest.mark.parametrize("question, intent", [
    ("how do i reserv a tabel", "reservation"),
    ("any vegeterian or vegn food?", "vegetarian_vegan"),
    ("can i pay wiht credit crad?", "payment_methods"),
])
def test_handles_spelling_errors(bot, question, intent):
    assert bot.ask(question).intent == intent


@pytest.mark.parametrize("question", [
    "Who won the football match last night?",
    "What is the head chef's home phone number?",
    "What is the capital of France?",
])
def test_refuses_unanswerable_questions(bot, question):
    r = bot.ask(question)
    assert r.intent is None
    assert r.status in {"refusal", "fallback"}


def test_threshold_is_adjustable(bot):
    q = "veg foods"
    assert bot.ask(q, threshold=0.40).status == "answer"
    assert bot.ask(q, threshold=0.99).status == "fallback"
    assert bot.ask(q).status == "answer"          # default unchanged by per-call settings


def test_help_command(bot):
    assert bot.ask("help").status == "help"


def test_every_training_phrase_matches_its_intent(bot):
    for intent in bot.kb["intents"]:
        for p in intent["patterns"] + intent.get("keywords", []):
            got = bot.ask(p).intent or "not_in_knowledge_base"
            assert got == intent["tag"], f"{p!r} -> {got}, expected {intent['tag']}"


def test_test_questions_are_not_training_data(bot):
    train = {t.strip().lower() for t in bot.training_texts}
    files = ["data/validation.csv", "tests/benchmark.csv",
             "tests/new_questions_v1_1.csv", "tests/new_questions_v1_2.csv"]
    for f in files:
        with open(ROOT / f, encoding="utf-8") as fh:
            for row in csv.DictReader(fh):
                if row.get("group") == "User-reported":
                    continue
                assert row["question"].strip().lower() not in train, f"{f}: {row['question']}"
