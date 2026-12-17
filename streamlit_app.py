"""Web interface:  streamlit run streamlit_app.py"""
import pandas as pd
import streamlit as st

from chatbot import FAQChatbot
from chatbot.bot import DEFAULT_MIN_KNOWN_RATIO, DEFAULT_THRESHOLD

st.set_page_config(page_title="Trattoria Verde FAQ bot", page_icon="🍝", layout="centered")

EXAMPLES = [
    "What are your opening hours?",
    "how do i reserv a tabel",
    "veg foods",
    "do you have tiramisu?",
    "Can I pay with Google Pay?",
    "What is the waiter's name?",
    "Who won the football match?",
]
BADGE = {"answer": ("✅", "Answered"), "help": ("ℹ️", "Help"),
         "refusal": ("🚫", "Refused – not in knowledge base"),
         "fallback": ("❓", "Fallback – not confident")}


@st.cache_resource
def load_bot():
    return FAQChatbot()


bot = load_bot()
st.session_state.setdefault("history", [])
st.session_state.setdefault("threshold", DEFAULT_THRESHOLD)
st.session_state.setdefault("min_known", DEFAULT_MIN_KNOWN_RATIO)

# ---------------------------------------------------------------- sidebar
with st.sidebar:
    st.header("⚙️ Settings")
    st.slider("Confidence threshold", 0.0, 1.0, step=0.05, key="threshold",
              help="The bot answers only if the top intent's Naive Bayes probability is at "
                   "least this high. Higher = more cautious (more 'I don't know'), "
                   "lower = answers more often but guesses more.")
    st.slider("Minimum known words", 0.0, 1.0, step=0.05, key="min_known",
              help="Share of the question's content words that must appear in the training "
                   "data. Protects against completely off-topic questions.")

    def reset():
        st.session_state.threshold = DEFAULT_THRESHOLD
        st.session_state.min_known = DEFAULT_MIN_KNOWN_RATIO

    st.button("Reset to tuned defaults (0.40 / 0.50)", on_click=reset, use_container_width=True)
    show_debug = st.toggle("Show model details", value=True)
    st.divider()
    if st.button("🗑️ Clear chat", use_container_width=True):
        st.session_state.history = []
        st.rerun()
    st.divider()
    st.caption(f"**Model:** Multinomial Naive Bayes (α = {bot.alpha}), word uni- + bigrams  \n"
               f"**Knowledge base:** v{bot.kb['version']} · {len(bot.answers)} intents · "
               f"{len(bot.training_texts)} training examples  \n"
               "**Data:** self-created, fictional restaurant")

# ---------------------------------------------------------------- main
st.title("🍝 Trattoria Verde – FAQ chatbot")
st.caption("Ask about opening hours, bookings, the menu, desserts, drinks, payment, delivery, "
           "parking, accessibility and more. Type **help** to see all topics.")


def render(entry):
    st.chat_message("user").write(entry["q"])
    r = entry["r"]
    with st.chat_message("assistant", avatar="🍝"):
        st.write(r.answer)
        if show_debug:
            icon, label = BADGE[r.status]
            st.caption(f"{icon} **{label}** — {r.reason}"
                       + (f" · typo fixes: {', '.join(f'{a}→{b}' for a, b in r.corrections.items())}"
                          if r.corrections else ""))
            if r.status != "help":
                with st.expander("Top-3 intents (Naive Bayes probabilities)"):
                    df = pd.DataFrame(r.top, columns=["intent", "probability"]).set_index("intent")
                    st.bar_chart(df, horizontal=True, height=150)


def ask(question):
    th, mk = st.session_state.threshold, st.session_state.min_known
    st.session_state.history.append(
        {"q": question, "r": bot.ask(question, threshold=th, min_known_ratio=mk), "th": th, "mk": mk})


if not st.session_state.history:
    st.write("**Try an example:**")
    cols = st.columns(2)
    for i, ex in enumerate(EXAMPLES):
        if cols[i % 2].button(ex, key=f"ex{i}", use_container_width=True):
            ask(ex)
            st.rerun()

for entry in st.session_state.history:
    render(entry)

if q := st.chat_input("Ask about hours, bookings, menu, payment, delivery…"):
    ask(q)
    render(st.session_state.history[-1])
