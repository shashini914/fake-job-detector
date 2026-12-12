# Fake Job Posting Detector

A small web app where a user pastes the text of a job ad and gets a prediction of
**"likely legitimate"** or **"likely fraudulent"**, with a confidence score and the
words that most influenced the result. It is a support tool for job seekers and job-board
moderators, not a final verdict.

**DPS970 – AI for Software Developers · Group project**
Shashini Ranasinghe · Ramandeep Kaur · Jeeya Patel

---

## Results (test set, fraud class)

| Model | Precision | Recall | F1 |
|---|---|---|---|
| Always "legitimate" | 0.00 | 0.00 | 0.00 |
| Keyword rule (3+ red flags) | 0.24 | 0.19 | 0.21 |
| Naive Bayes | 0.86 | 0.86 | 0.86 |
| **Logistic Regression (used in the app)** | **0.95** | **0.80** | **0.87** |
| Random Forest | 0.91 | 0.50 | 0.64 |

- The best model was chosen by **5-fold cross-validation F1 on the training set**, not by the test set.
- Logistic Regression is about **4× better than the keyword rule** (F1 0.87 vs 0.21) and wrongly
  flagged only 6 of 2,998 real ads in the test set.
- A model that calls every ad legitimate gets 95.5% accuracy but catches no scams, which is why
  we judge models by precision, recall and F1 on the fraud class.

---

## Dataset

**EMSCAD (Employment Scam Aegean Dataset)**: 17,880 real job ads from 2012–2014, 866 labelled fraudulent.
After removing empty and duplicate ads: **15,691 ads, 707 fake (4.5%)**.

Download: <https://www.kaggle.com/datasets/shivamb/real-or-fake-fake-jobposting-prediction>
Put `fake_job_postings.csv` in `data/raw/`. (The data is not stored in this repository.)

---

## Setup

Requires Python 3.10 or newer.

```bash
git clone <this-repo-url>
cd fake-job-detector

python -m venv .venv
# Windows (PowerShell):
.venv\Scripts\Activate.ps1
# Mac / Linux:
source .venv/bin/activate

pip install -r requirements.txt
```

---

## How to run

Run these from the project folder, in this order:

| Step | Command | What it does | Time |
|---|---|---|---|
| 1 | `python src/clean.py` | Cleans and combines the text fields, removes duplicates, makes the stratified 80/20 split | seconds |
| 2 | `python src/eda.py` | Saves 4 exploration charts to `reports/figures/` | seconds |
| 3 | `python src/baseline.py` | Keyword-rule baseline (chooses N on the training set) | seconds |
| 4 | `python src/train.py` | Tunes Naive Bayes, Logistic Regression and Random Forest with grid search + 5-fold CV, compares them, and saves the best model | ~5 min |
| 5 | `streamlit run app.py` | Opens the web app in your browser | – |

To stop the app, press **Ctrl + C** in the terminal.

---

## Project structure

```
fake-job-detector/
├── app.py                  Streamlit app
├── requirements.txt
├── data/
│   ├── raw/                fake_job_postings.csv (download it, not in git)
│   └── processed/          clean.csv, train.csv, test.csv (created by clean.py)
├── models/
│   └── best_model.joblib   TF-IDF + model pipeline (created by train.py)
├── reports/
│   ├── figures/            charts 1–7
│   ├── baseline_results.csv
│   ├── model_comparison.csv
│   ├── top_words.csv
│   ├── errors_false_positives.csv
│   ├── errors_false_negatives.csv
│   └── bias_check.csv
└── src/
    ├── clean.py            cleaning + train/test split
    ├── eda.py              exploratory charts
    ├── baseline.py         keyword baseline
    └── train.py            model training, evaluation, error and bias analysis
```

---

## How it works

1. **Cleaning:** title, company profile, description, requirements and benefits are combined
   into one text. HTML is removed, text is lowercased, and links, emails and phone numbers
   become the tokens `urltoken`, `emailtoken` and `phonetoken`. Negation words like "not" are kept.
2. **Features:** TF-IDF on single words and two-word phrases.
3. **Models:** Multinomial Naive Bayes (tuned smoothing `alpha`), Logistic Regression with
   class weighting for the 4.5% fraud rate (tuned regularization `C`), and Random Forest.
4. **App:** loads the saved pipeline, cleans the pasted ad with the same `clean_text` function,
   and shows the probability and the words that pushed the result towards fake or real.

---

## Limitations and responsible use

- **False positives:** an honest employer can be flagged, so the app always says "likely" and
  shows a confidence score.
- **Outdated data:** the ads are from 2012–2014; newer scam types may look different.
- **Memorizing campaigns:** scammers repost the same ad many times, so the model can learn
  specific names and phrases from one campaign instead of general warning signs.
- **Bias check:** false-positive rates were below 1% in every experience level, job type,
  industry and country group with at least 50 test ads. Some groups had very few fake ads,
  so their recall numbers are uncertain.
- **Privacy:** pasted text is processed in memory and nothing is stored.