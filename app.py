"""Console interface for the Trattoria Verde FAQ chatbot.

Usage:  python app.py           (chat)
        python app.py --debug   (also show intent, probability and typo corrections)
"""
import sys

from chatbot import FAQChatbot


def main():
    debug = "--debug" in sys.argv
    bot = FAQChatbot()
    print("Trattoria Verde FAQ bot (Naive Bayes). Type 'quit' to exit.\n")
    while True:
        try:
            q = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not q:
            continue
        if q.lower() in {"quit", "exit", "q"}:
            break
        r = bot.ask(q)
        print(f"Bot: {r.answer}")
        if debug:
            print(f"     [intent={r.intent or ('FALLBACK' if r.answer == bot.fallback else 'REFUSAL')} | best={r.predicted} "
                  f"p={r.confidence:.2f} | known={r.known_ratio:.2f} | fixes={r.corrections}]")
        print()


if __name__ == "__main__":
    main()
