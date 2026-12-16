# Restaurant FAQ Chatbot – Naive Bayes intent detection

A small FAQ chatbot for **Trattoria Verde**, a *fictional* Italian restaurant in Vilnius.
It is built from scratch (no DialogFlow / Rasa / Bot Framework): the user's question is
classified into an intent with a **Multinomial Naive Bayes** classifier (scikit-learn), and the
answer for that intent is returned from the knowledge base. Questions that look out of scope get
a fallback answer instead of a guess.

```
question ─► normalise ─► bag of words ─► Naive Bayes ─► intent + probability ─► answer
            (lower-case,   (unigrams +                    │
             typo fix,      bigrams)                      └─ p < 0.40 or < 50 % known words ─► fallback
             stemming)
```

## Project structure

| Path | Contents |
|---|---|
| `data/faq.json` | Knowledge base: 16 intents, one answer each, 5–14 training phrasings per intent (148 in total), fallback answer, data source |
| `data/validation.csv` | 22 held-out phrasings (18 in-domain + 4 out-of-domain), used only to choose the hyper-parameters |
| `chatbot/preprocess.py` | Tokenisation, slang expansion (`u`→`you`), typo correction against the training vocabulary (`difflib`), light stemming |
| `chatbot/bot.py` | `FAQChatbot`: CountVectorizer + MultinomialNB, confidence threshold, out-of-scope check |
| `app.py` | Console chat (`--debug` shows intent, probability and typo corrections) |
| `streamlit_app.py` | Optional web chat interface |
| `evaluate.py` | Runs the validation set and the 20-question benchmark, writes `tests/benchmark_results.csv` |
| `tests/benchmark.csv` | 20 test questions (5 direct, 5 paraphrased, 5 noisy, 5 unanswerable) with expected answers written before testing |
| `demo_transcript.txt` | Recorded console session |

**Data source:** self-created teaching data. All restaurant facts, the address, phone number and
e-mail are invented; the dataset contains no personal information.

## How to run

Requires Python 3.10+.

```bash
git clone https://github.com/<your-username>/restaurant-faq-chatbot.git
cd restaurant-faq-chatbot
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python app.py                      # console chatbot
python app.py --debug              # same, with intent / probability shown
streamlit run streamlit_app.py     # optional web interface (http://localhost:8501)
python evaluate.py                 # validation + 20-question benchmark
```

## Example session

```
You: What are your opening hours?
Bot: We are open Tuesday to Sunday from 12:00 to 22:00. The kitchen takes last orders at 21:30. We are closed on Mondays.
You: how do i reserv a tabel
Bot: You can book a table online on our website (trattoria-verde.example/booking) or by phone at +370 600 00000. ...
You: any vegeterian or vegn food?
Bot: Yes! Our menu has several vegetarian dishes (marked V) and vegan dishes (marked VG), ...
You: What payment methods do you accept?
Bot: We accept cash, Visa and Mastercard bank cards, Apple Pay and Google Pay. We do not accept cheques.
You: Do you offer delivery?
Bot: Yes. We deliver through Wolt within 5 km of the restaurant, and you can order takeaway by phone ...
You: Who won the football match last night?
Bot: Sorry, I don't have that information. I can answer questions about opening hours, reservations, ...
```

Topics the bot covers: opening hours, reservations, vegetarian/vegan food, allergens and gluten-free food,
payment, delivery/takeaway, location, parking, children, pets, private events, Wi-Fi, prices, plus greetings,
thanks and goodbye.

## Method details

* **Features:** bag of words of stemmed content words + word bigrams (`CountVectorizer` with a custom analyser).
* **Classifier:** `MultinomialNB(alpha=0.1)`.
* **Typo handling:** each unknown token of 3+ letters is replaced by the closest training-vocabulary word
  (`difflib`, similarity ≥ 0.75), e.g. `vegeterian → vegetarian`, `crad → card`.
* **Out-of-scope rejection:** fallback if the top class probability is below **0.40**, or fewer than **50 %**
  of the content words are known to the model.
* **Hyper-parameters** (alpha, threshold, known-word ratio) were chosen on `data/validation.csv` only
  (18/22 correct) and frozen **before** running the benchmark. `evaluate.py` asserts that no test phrasing
  appears in the training data.

## Benchmark results (version 1.0)

| Group | Score |
|---|---|
| Direct | 5 / 5 |
| Paraphrased | 3 / 5 |
| Noisy (spelling errors) | 5 / 5 |
| Unanswerable | 3 / 5 |
| **Total** | **16 / 20** |

Main failures: paraphrases with words the model never saw ("settle the bill with my phone" was classified as
*reservation* because "phone" only appears in a booking phrase), and near-domain unanswerable questions
("Will you be open on New Year's Day?") that get a confident but unsupported regular-hours answer. Full results
are in `tests/benchmark_results.csv`; the error analysis is in the report.

**Planned improvement:** add a `not_in_knowledge_base` intent trained on near-domain questions the restaurant
FAQ cannot answer (holidays, daily specials, live table availability, staff details), so Naive Bayes learns to
send them to the fallback instead of the closest real intent.
