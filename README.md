# 🍝 Restaurant FAQ Chatbot – Naive Bayes intent detection

A FAQ chatbot for **Trattoria Verde**, a *fictional* Italian restaurant in Vilnius, built from scratch
for the course assignment *“Restaurant Chatbot – Naive Bayes classifier for intent detection”*.
No chatbot platform (DialogFlow, Rasa, Bot Framework) is used. The user's question is classified into an
intent with a **Multinomial Naive Bayes** classifier (scikit-learn), and the answer for that intent is
returned from the knowledge base. Questions the knowledge base cannot answer get a refusal instead of a guess.

**▶ Try it online: https://restaurantchatbotnlp.streamlit.app/** (no installation needed)

```
question ─► normalise ─► bag of words ─► Naive Bayes ─► intent + probability ─► answer
            (lower-case,   (unigrams +                    │
             typo fix,      bigrams)                      ├─ intent = not_in_knowledge_base ─► refusal
             stemming)                                    └─ p < threshold or too few known words ─► fallback
```

## Quick start

Requires **Python 3.10+**.

**Windows (PowerShell)**
```powershell
git clone https://github.com/Athul-70/restaurant-faq-chatbot.git
cd restaurant-faq-chatbot
python -m venv .venv
.venv\Scripts\activate        # if blocked, run once: Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
pip install -r requirements.txt
```

**macOS / Linux**
```bash
git clone https://github.com/Athul-70/restaurant-faq-chatbot.git
cd restaurant-faq-chatbot
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

**Run**

| Command | What it does |
|---|---|
| `streamlit run streamlit_app.py` | Web chat at http://localhost:8501, with threshold sliders and a top-3 intent chart |
| `python app.py` | Console chat (`help` lists topics, `quit` exits) |
| `python app.py --debug` | Console chat that also shows the decision, top-3 intents and typo fixes |
| `python app.py --threshold 0.6` | Start with a different confidence threshold |
| `python evaluate.py` | Training self-check, validation set and all test sets → `tests/results_*.csv` |
| `python evaluate.py --sweep` | Correct / wrong / refused answers for thresholds 0.00–0.95 |
| `python -m pytest -q` | 17 automated tests |

## Example session

```
You: menu
Bot: We serve Italian food: antipasti, fresh pasta, wood-fired pizza, meat and fish main courses, and desserts. ...
You: ice cream available
Bot: Our desserts are tiramisu, panna cotta, cannoli and homemade gelato (Italian ice cream) in vanilla, pistachio and chocolate. ...
You: how do i reserv a tabel
Bot: You can book a table online on our website (trattoria-verde.example/booking) or by phone at +370 600 00000. ...
You: veg foods
Bot: Yes! Our menu has several vegetarian dishes (marked V) and vegan dishes (marked VG), ...
You: What payment methods do you accept?
Bot: We accept cash, Visa and Mastercard bank cards, Apple Pay and Google Pay. We do not accept cheques.
You: What is the waiter's name?
Bot: I'm sorry, I don't have that information. Things like holiday opening hours, today's specials, live table availability and staff details are not in my knowledge base. ...
You: Who won the football match last night?
Bot: Sorry, I don't have that information. Type 'help' to see what I can answer, or call us at +370 600 00000.
```

The full session with model details is in `demo_transcript.txt`.

**Topics (23 intents):** opening hours, reservations, menu, desserts, drinks, vegetarian/vegan food, allergens and
gluten-free food, prices, payment, delivery/takeaway, location, parking, accessibility, terrace, children, pets,
private events, Wi-Fi, greetings, thanks, goodbye, help, and *not_in_knowledge_base* (refusals).

## Adjustable confidence threshold

Naive Bayes gives a probability for every intent. The bot answers only when the best intent's probability reaches the
**confidence threshold** and at least the **minimum share of known words** of the question appears in the training data.

* **Lower threshold** → answers more often, but guesses wrong more often.
* **Higher threshold** → fewer wrong answers, but more “I don't know” for questions it could have answered.

Both settings can be changed live: with the sliders in the web app sidebar, with `--threshold` / `--min-known`
on the command line, or with `/threshold 0.3`, `/known 0.4` and `/settings` while chatting in the console.

The defaults, **0.40** and **0.50**, were chosen on the held-out validation set. `python evaluate.py --sweep`
confirms the choice on all 72 labelled non-training questions:

| Threshold | Correct | Wrong answer | Refused although answerable |
|---|---|---|---|
| 0.00 | 58 | 11 | 3 |
| 0.20 | 59 | 10 | 3 |
| 0.30 | 60 | 9 | 3 |
| **0.40 (default)** | **61** | **7** | **4** |
| 0.50 | 59 | 7 | 6 |
| 0.60 | 55 | 6 | 11 |
| 0.80 | 51 | 2 | 19 |
| 0.95 | 42 | 1 | 29 |

![Threshold sweep](docs/threshold_sweep.png)

Around 0.40 the bot gives the most correct answers. Going higher removes only a few more wrong answers, at the cost of
many unnecessary refusals.

## Project structure

| Path | Contents |
|---|---|
| `data/faq.json` | Knowledge base: 23 intents, each with an answer, training phrasings and (for some) item keywords; 331 training examples; data source note |
| `data/validation.csv` | 22 held-out phrasings (18 in-domain + 4 out-of-domain), used only to choose hyper-parameters |
| `chatbot/preprocess.py` | Tokenisation, chat-slang expansion (`u`→`you`), typo correction, light stemming |
| `chatbot/bot.py` | `FAQChatbot`: CountVectorizer + MultinomialNB, refusal intent, adjustable threshold, `help` command |
| `app.py` | Console chat |
| `streamlit_app.py` | Web chat |
| `evaluate.py` | Self-check, validation, test sets, threshold sweep |
| `tests/test_chatbot.py` | pytest tests |
| `tests/benchmark.csv` | The graded 20-question benchmark (5 direct, 5 paraphrased, 5 noisy, 5 unanswerable) |
| `tests/new_questions_v1_1.csv` | 20 new questions written before the v1.1 changes + 4 questions that failed in a live demo |
| `tests/new_questions_v1_2.csv` | 10 fresh questions written before the v1.2 changes |
| `tests/results_*.csv`, `tests/threshold_sweep.csv` | Saved outputs |

**Data source:** self-created teaching data. All restaurant facts, the address, phone number and
e-mail are invented; the dataset contains no personal information.

## Method details

* **Features:** bag of words of stemmed content words + word bigrams (`CountVectorizer` with a custom analyser).
* **Classifier:** `MultinomialNB(alpha=0.05)`.
* **Training data:** example questions per intent, plus short item keywords taken from the answer
  (e.g. *tiramisu*, *gelato*, *Aperol Spritz*), so a question about a single menu item is recognised.
* **Typo handling:** an unknown word of 3+ letters is replaced by the closest training word that starts with
  the same letter (`difflib`, similarity ≥ 0.75), e.g. `vegeterian → vegetarian`, `crad → card`.
* **Refusals:** a `not_in_knowledge_base` intent is trained on restaurant-like questions the FAQ cannot
  answer (holiday hours, specials, live availability, staff details, general chit-chat).
* **Fair testing:** hyper-parameters are chosen on `data/validation.csv` only; every test set was written
  before the version it tests; tests check that no test question is in the training data.

## Results

The graded benchmark was run once on **v1.0** (scores assigned by hand after reading each answer):

| Group | v1.0 (graded) | v1.2 |
|---|---|---|
| Direct | 5 / 5 | 5 / 5 |
| Paraphrased | 3 / 5 | 3 / 5 |
| Noisy (spelling errors) | 5 / 5 | 5 / 5 |
| Unanswerable | 3 / 5 | 3 / 5 |
| **Total** | **16 / 20** | **16 / 20** |

In v1.2, N2 (“Is there a free table tonight?”) gets the booking answer instead of a refusal. It scores 1 because it
points to the booking system and doesn't make up availability. N4 and N5 are now refused by the refusal intent
rather than by luck.

After the benchmark, the 20 questions became a development set, so improvements were measured on new questions
written before each change:

| Test set | v1.0 | v1.1 | v1.2 |
|---|---|---|---|
| 20 new questions (written before v1.1) | 9 / 20 | **14 / 20** | 17 / 20 |
| 4 questions that failed in a live demo | 1 / 4 | 4 / 4 | 4 / 4 |
| 10 fresh questions (written before v1.2) | – | 7 / 10 | **10 / 10** |

These counts are automatic intent matches. **Bold** = the first time that version met that set, so a clean result.

**Known limitations**
* Naive Bayes only knows words seen in training: synonyms still fail (“settle the bill” ≠ pay, “shut” ≠ close).
* Holiday questions (“open on Christmas Eve?”) get regular opening hours, because *open* and *day* point strongly
  to opening hours.
* The typo corrector can change a correctly spelled but unknown word (`waiter → weather`).
* Next step: a date/holiday detector in front of the classifier, or sentence embeddings in place of word counts.

## Version history

* **v1.0** – 16 intents, Naive Bayes, typo correction, threshold fallback. Graded benchmark: 16/20.
* **v1.1** – menu, desserts, drinks, accessibility, terrace and help intents; `not_in_knowledge_base` refusal
  intent; one-word queries; same-first-letter typo rule.
* **v1.2** – item keywords from the answers; `help` command; training self-check.
* **v1.3** – adjustable threshold (web sliders, CLI flags, in-chat commands); top-3 intents and decision reason
  shown; threshold sweep; pytest tests; improved web interface. Model and scores unchanged from v1.2.
