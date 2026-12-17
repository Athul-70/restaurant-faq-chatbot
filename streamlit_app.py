"""Optional web interface:  streamlit run streamlit_app.py"""
import streamlit as st

from chatbot import FAQChatbot


@st.cache_resource
def load_bot():
    return FAQChatbot()


st.set_page_config(page_title="Trattoria Verde FAQ bot", page_icon="🍝")
st.title("🍝 Trattoria Verde – FAQ chatbot")
st.caption("Naive Bayes intent classifier · fictional restaurant")
show_debug = st.sidebar.checkbox("Show intent and probability", value=True)

bot = load_bot()
if "history" not in st.session_state:
    st.session_state.history = []

for role, text in st.session_state.history:
    st.chat_message(role).write(text)

if q := st.chat_input("Ask about hours, bookings, menu, payment, delivery…"):
    r = bot.ask(q)
    reply = r.answer
    if show_debug:
        reply += (f"\n\n`intent={r.intent or ('FALLBACK' if r.answer == bot.fallback else 'REFUSAL')} · best={r.predicted} · "
                  f"p={r.confidence:.2f} · known words={r.known_ratio:.0%}`")
    st.session_state.history += [("user", q), ("assistant", reply)]
    st.chat_message("user").write(q)
    st.chat_message("assistant").write(reply)
