"""Evaluate the chatbot.

1. Held-out validation phrasings (data/validation.csv) – used only to choose hyper-parameters.
2. The original 20-question benchmark (tests/benchmark.csv).
3. New unseen questions written before the v1.1 changes (tests/new_questions_v1_1.csv),
   plus 4 "User-reported" questions that failed in a live demo of v1.0.
4. Fresh questions written before the v1.2 changes (tests/new_questions_v1_2.csv).

Results are written to tests/results_<set>_v<version>.csv. Intent match is computed
automatically; the final 0/1 score in the Excel sheet is assigned by hand after reading
the actual answer. Refusals (fallback or the not_in_knowledge_base intent) count as "(none)".
"""
import csv
from pathlib import Path

from chatbot import FAQChatbot

ROOT = Path(__file__).resolve().parent


def load(path):
    with open(ROOT / path, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def check_no_leakage(bot, rows):
    train = {t.strip().lower() for t in bot.training_texts}
    leaked = [r["question"] for r in rows if r["question"].strip().lower() in train]
    assert not leaked, f"Test phrasings found in training data: {leaked}"


def training_self_check(bot):
    """Every training phrase must be answered with its own intent; a phrase that is
    only filler words (e.g. "What can you do?") can never match and is flagged."""
    bad = []
    for intent in bot.kb["intents"]:
        for p in intent["patterns"] + intent.get("keywords", []):
            got = bot.ask(p).intent or "not_in_knowledge_base"
            if got != intent["tag"]:
                bad.append(f"{intent['tag']}: {p!r} -> {got}")
    print(f"Training self-check: {len(bot.training_texts) - len(bad)}/{len(bot.training_texts)} phrases OK")
    for b in bad:
        print("  ", b)
    print()


def validation(bot):
    rows = load("data/validation.csv")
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


def run_set(bot, path, name):
    rows = load(path)
    # "User-reported" rows are known failures that were fixed on purpose (regression checks),
    # so they are allowed to overlap with training data; every other test row must be unseen.
    check_no_leakage(bot, [r for r in rows if r["group"] != "User-reported"])
    out = []
    print(name)
    for r in rows:
        rep = bot.ask(r["question"])
        got = rep.intent or "(none)"
        match = int(got == r["expected_intent"])
        out.append({**r, "predicted_intent": got, "best_intent": rep.predicted,
                    "probability": f"{rep.confidence:.3f}",
                    "known_ratio": f"{rep.known_ratio:.2f}",
                    "corrections": "; ".join(f"{a}->{b}" for a, b in rep.corrections.items()),
                    "response": rep.answer, "intent_match": match})
        print(f"  {r['id']:<4}{'OK ' if match else 'ERR'} {r['question']:<62} -> "
              f"{got:<18} (best {rep.predicted}, p={rep.confidence:.2f})")
    groups = dict.fromkeys(r["group"] for r in out)
    for g in groups:
        sub = [o for o in out if o["group"] == g]
        print(f"  {g:<14} {sum(o['intent_match'] for o in sub)}/{len(sub)}")
    print(f"  Total: {sum(o['intent_match'] for o in out)}/{len(out)}\n")
    stem = Path(path).stem
    dest = ROOT / "tests" / f"results_{stem}_v{bot.kb['version']}.csv"
    with open(dest, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0]))
        w.writeheader()
        w.writerows(out)
    return out


if __name__ == "__main__":
    bot = FAQChatbot()
    print(f"Knowledge base version {bot.kb['version']}: {len(bot.answers)} intents, "
          f"{len(bot.training_texts)} training phrasings\n")
    training_self_check(bot)
    validation(bot)
    run_set(bot, "tests/benchmark.csv", "20-question benchmark")
    run_set(bot, "tests/new_questions_v1_1.csv", "New unseen questions (written before v1.1 changes)")
    run_set(bot, "tests/new_questions_v1_2.csv", "Fresh questions (written before v1.2 changes)")
