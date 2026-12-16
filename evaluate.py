"""Evaluate the chatbot.

1. Held-out validation phrasings (data/validation.csv) – never used for training.
2. The 20-question benchmark (tests/benchmark.csv) – writes tests/benchmark_results.csv.

Intent match is reported automatically; the final 0/1 score in the Excel sheet is
assigned by hand after reading the actual answer.
"""
import csv
from pathlib import Path

from chatbot import FAQChatbot

ROOT = Path(__file__).resolve().parent


def check_no_leakage(bot, rows):
    train = {t.strip().lower() for t in bot.training_texts}
    leaked = [r["question"] for r in rows if r["question"].strip().lower() in train]
    assert not leaked, f"Test phrasings found in training data: {leaked}"


def validation(bot):
    rows = list(csv.DictReader(open(ROOT / "data/validation.csv", encoding="utf-8")))
    check_no_leakage(bot, rows)
    ok = 0
    print("Held-out validation")
    for r in rows:
        rep = bot.ask(r["question"])
        got = rep.intent or "out_of_scope"
        ok += got == r["intent"]
        mark = "OK " if got == r["intent"] else "ERR"
        print(f"  {mark} {r['question']:<50} -> {got:<22} p={rep.confidence:.2f}")
    print(f"  accuracy: {ok}/{len(rows)}\n")


def benchmark(bot):
    rows = list(csv.DictReader(open(ROOT / "tests/benchmark.csv", encoding="utf-8")))
    check_no_leakage(bot, rows)
    out = []
    print("20-question benchmark")
    for r in rows:
        rep = bot.ask(r["question"])
        got = rep.intent or "(none)"
        match = int(got == r["expected_intent"])
        out.append({**r, "predicted_intent": got, "best_intent": rep.predicted,
                    "probability": f"{rep.confidence:.3f}",
                    "known_ratio": f"{rep.known_ratio:.2f}",
                    "corrections": "; ".join(f"{a}->{b}" for a, b in rep.corrections.items()),
                    "response": rep.answer, "intent_match": match})
        print(f"  {r['id']} {'OK ' if match else 'ERR'} {r['question']:<62} -> "
              f"{got:<18} (best {rep.predicted}, p={rep.confidence:.2f}, known={rep.known_ratio:.2f})")
    path = ROOT / "tests/benchmark_results.csv"
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0]))
        w.writeheader()
        w.writerows(out)
    for g in ("Direct", "Paraphrased", "Noisy", "Unanswerable"):
        print(f"  {g:<13} {sum(o['intent_match'] for o in out if o['group'] == g)}/5")
    print(f"  Total intent matches: {sum(o['intent_match'] for o in out)}/20  -> {path.name}")


if __name__ == "__main__":
    bot = FAQChatbot()
    validation(bot)
    benchmark(bot)
