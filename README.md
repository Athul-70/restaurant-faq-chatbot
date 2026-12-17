# Restaurant FAQ Chatbot – Naive Bayes intent detection

A FAQ chatbot for **Trattoria Verde**, a *fictional* Italian restaurant in Vilnius.
It is built from scratch (no DialogFlow / Rasa / Bot Framework). The user's question is
classified into an intent with a **Multinomial Naive Bayes** classifier (scikit-learn), and the
answer for that intent is returned from the knowledge base. Questions the knowledge base cannot
answer get a refusal instead of a guess.

```
question ─► normalise ─► bag of words ─► Naive Bayes ─► intent + probability ─► answer
            (lower-case,   (unigrams +                    │
             typo fix,      bigrams)                      ├─ intent = not_in_knowledge_base ─► refusal
             stemming)                                    └─ p < 0.40 or < 50 % known words ─► fallback
```

## How to run

Requires Python 3.10+.

**Windows (PowerShell)**
```powershell
git clone https://github.com/<your-username>/restaurant-faq-chatbot.git
cd restaurant-faq-chatbot
python -m venv .venv
.venv\Scripts\activate             # if blocked: Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
pip install -r requirements.txt
```

**macOS / Linux**
```bash
git clone https://github.com/<your-username>/restaurant-faq-chatbot.git
cd restaurant-faq-chatbot
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

**Run**
```bash
python app.py                      # console chatbot (type 'help' for topics, 'quit' to exit)
python app.py --debug              # also shows intent, probability and typo corrections
streamlit run streamlit_app.py     # web interface at http://localhost:8501
python evaluate.py                 # self-check, validation and all test sets
```

## Example session

```
You: menu
Bot: We serve Italian food: antipasti, fresh pasta, wood-fired pizza, meat and fish main courses, and desserts. ...
You: ice cream available
Bot: Our desserts are tiramisu, panna cotta, cannoli and homemade gelato (Italian ice cream) in vanilla, pistachio and chocolate. ...
You: how do i reserv a tabel
Bot: You can book a table online on our website (trattoria-verde.example/booking) or by phone at +370 600 00000. ...
You: What payment methods do you accept?
Bot: We accept cash, Visa and Mastercard bank cards, Apple Pay and Google Pay. We do not accept cheques.
You: is it wheelchair accessible?
Bot: Yes. The restaurant has a step-free entrance, an accessible toilet and space for wheelchairs. ...
You: What is the head chef's home phone number?
Bot: I'm sorry, I don't have that information. Things like holiday opening hours, today's specials, live table availability and staff details are not in my knowledge base. ...
You: Who won the football match last night?
Bot: Sorry, I don't have that information. Type 'help' to see what I can answer, or call us at +370 600 00000.
```

A full recorded session is in `demo_transcript.txt`.

**Topics:** opening hours, reservations, menu, desserts, drinks, vegetarian/vegan food, allergens and
gluten-free food, prices, payment, delivery/takeaway, location, parking, accessibility, terrace, children,
pets, private events, Wi-Fi, plus greetings, thanks, goodbye and `help`.

## Project structure

| Path | Contents |
|---|---|
| `data/faq.json` | Knowledge base: 23 intents, each with an answer, training phrasings and (for some) item keywords; 331 training examples in total |
| `data/validation.csv` | 22 held-out phrasings (18 in-domain + 4 out-of-domain), used only to choose hyper-parameters |
| `chatbot/preprocess.py` | Tokenisation, chat-slang expansion (`u`→`you`), typo correction against the training vocabulary, light stemming |
| `chatbot/bot.py` | `FAQChatbot`: CountVectorizer + MultinomialNB, refusal intent, confidence threshold, out-of-scope check, `help` command |
| `app.py` | Console chat |
| `streamlit_app.py` | Web chat interface |
| `evaluate.py` | Training self-check, validation set and all test sets; writes `tests/results_*.csv` |
| `tests/benchmark.csv` | The graded 20-question benchmark (5 direct, 5 paraphrased, 5 noisy, 5 unanswerable) |
| `tests/new_questions_v1_1.csv` | 20 new questions written before the v1.1 changes + 4 questions that failed in a live demo |
| `tests/new_questions_v1_2.csv` | 10 fresh questions written before the v1.2 changes |
| `tests/results_*.csv` | Saved outputs per test set and version |

**Data source:** self-created teaching data. All restaurant facts, the address, phone number and
e-mail are invented; the dataset contains no personal information.

## Method details

* **Features:** bag of words of stemmed content words + word bigrams (`CountVectorizer` with a custom analyser).
* **Classifier:** `MultinomialNB(alpha=0.05)`.
* **Training data:** example questions per intent, plus short item keywords taken from the answer
  (e.g. *tiramisu*, *gelato*, *Aperol Spritz*), so a question about a single menu item is recognised.
* **Typo handling:** an unknown word of 3+ letters is replaced by the closest training word that starts with
  the same letter (`difflib`, similarity ≥ 0.75), e.g. `vegeterian → vegetarian`, `crad → card`. The
  same-first-letter rule stops real words being "corrected" into something else (`flat → late`).
* **Refusals:** a `not_in_knowledge_base` intent is trained on restaurant-like questions the FAQ cannot
  answer (holiday hours, specials, live availability, staff details, general chit-chat) and answers with a refusal.
* **Fallback:** if the top probability is below **0.40**, or fewer than **50 %** of the content words are known.
* **Fair testing:** hyper-parameters are chosen on `data/validation.csv` only; every test set was written
  before the version it tests; `evaluate.py` asserts no test phrasing is in the training data.

## Results

The graded benchmark was run once on **v1.0** (scores assigned by hand after reading each answer):

| Group | v1.0 (graded) | v1.2 |
|---|---|---|
| Direct | 5 / 5 | 5 / 5 |
| Paraphrased | 3 / 5 | 3 / 5 |
| Noisy (spelling errors) | 5 / 5 | 5 / 5 |
| Unanswerable | 3 / 5 | 3 / 5 |
| **Total** | **16 / 20** | **16 / 20** |

In v1.2, N2 ("Is there a free table tonight?") gets the booking answer instead of a refusal. It scores 1 because it points to the booking system and doesn't make up availability. N4 and N5 are now refused by the refusal intent rather than by luck.

After the benchmark the 20 questions became a development set, so improvements were measured on new questions
written before each change:

| Test set | v1.0 | v1.1 | v1.2 |
|---|---|---|---|
| 20 new questions (written before v1.1) | 9 / 20 | **14 / 20** | 17 / 20 |
| 4 questions that failed in a live demo | 1 / 4 | 4 / 4 | 4 / 4 |
| 10 fresh questions (written before v1.2) | – | 7 / 10 | **10 / 10** |

These counts are automatic intent matches. **Bold** = the first time that version met that set, so a clean, unbiased result.

**Known limitations:** Naive Bayes only knows words seen in training. Synonyms it never saw still fail
("settle the bill" ≠ "pay", "shut" ≠ "close"). Holiday questions ("open on Christmas Eve?") are answered with
regular hours, because *open* and *day* point strongly to opening hours. A date/holiday detector or sentence
embeddings would be the next step.

## Version history

* **v1.0** – 16 intents, Naive Bayes, typo correction, threshold fallback. Graded benchmark: 16/20.
* **v1.1** – new intents: menu, desserts, drinks, accessibility, terrace, help; `not_in_knowledge_base`
  refusal intent; one-word queries (`menu`, `hours`, …); same-first-letter typo rule.
* **v1.2** – item keywords from the answers; `help` command; fixed training phrases that could never match;
  training self-check in `evaluate.py`.
