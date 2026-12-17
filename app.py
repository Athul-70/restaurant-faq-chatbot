"""Console interface for the Trattoria Verde FAQ chatbot.

Usage:
    python app.py                    chat with the default settings
    python app.py --debug            also show intent, probability, top-3 intents and typo fixes
    python app.py --threshold 0.3    answer more readily (more answers, more wrong guesses)
    python app.py --threshold 0.6    answer more cautiously (fewer wrong guesses, more refusals)

While chatting:
    /threshold 0.3     change the confidence threshold
    /known 0.4         change the minimum share of known words
    /debug             switch debug output on / off
    /settings          show the current settings
    help               list the topics the bot can answer
    quit               exit
"""
import argparse

from chatbot import FAQChatbot
from chatbot.bot import DEFAULT_MIN_KNOWN_RATIO, DEFAULT_THRESHOLD


def ratio(value: str) -> float:
    v = float(value)
    if not 0.0 <= v <= 1.0:
        raise ValueError("value must be between 0 and 1")
    return v


def main():
    ap = argparse.ArgumentParser(description="Trattoria Verde FAQ chatbot (Naive Bayes)")
    ap.add_argument("--debug", action="store_true", help="show intent, probability and typo fixes")
    ap.add_argument("--threshold", type=ratio, default=DEFAULT_THRESHOLD,
                    help=f"minimum probability to answer (default {DEFAULT_THRESHOLD})")
    ap.add_argument("--min-known", type=ratio, default=DEFAULT_MIN_KNOWN_RATIO,
                    help=f"minimum share of known words (default {DEFAULT_MIN_KNOWN_RATIO})")
    args = ap.parse_args()

    bot = FAQChatbot()
    threshold, min_known, debug = args.threshold, args.min_known, args.debug
    print("Trattoria Verde FAQ bot (Naive Bayes intent classifier)")
    print(f"threshold={threshold:.2f}  min-known={min_known:.0%}  "
          "| type 'help' for topics, '/settings' for options, 'quit' to exit\n")

    while True:
        try:
            q = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not q:
            continue
        low = q.lower()
        if low in {"quit", "exit", "q"}:
            print("Bot: Goodbye and buon appetito!")
            break
        if low.startswith("/"):
            cmd, *rest = low.split()
            try:
                if cmd == "/threshold" and rest:
                    threshold = ratio(rest[0])
                elif cmd == "/known" and rest:
                    min_known = ratio(rest[0])
                elif cmd == "/debug":
                    debug = not debug
                elif cmd != "/settings":
                    raise ValueError("unknown command")
            except ValueError as e:
                print(f"  ({e}; try /threshold 0.3, /known 0.4, /debug, /settings)\n")
                continue
            print(f"  settings: threshold={threshold:.2f}  min-known={min_known:.0%}  "
                  f"debug={'on' if debug else 'off'}\n")
            continue

        r = bot.ask(q, threshold=threshold, min_known_ratio=min_known)
        print(f"Bot: {r.answer}")
        if debug:
            top = ", ".join(f"{i} {p:.2f}" for i, p in r.top)
            print(f"     [{r.status.upper()}: {r.reason}]")
            print(f"     [top-3: {top} | known words {r.known_ratio:.0%}"
                  + (f" | typo fixes {r.corrections}" if r.corrections else "") + "]")
        print()


if __name__ == "__main__":
    main()
