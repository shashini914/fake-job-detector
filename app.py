import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
from clean import clean_text 

MODEL_FILE = ROOT / "models" / "best_model.joblib"
RESULTS_FILE = ROOT / "reports" / "model_comparison.csv"
THRESHOLD = 0.5          
SHORT_AD_WORDS = 40      

TOKEN_NAMES = {"urltoken": "(a link)", "emailtoken": "(an email address)",
               "phonetoken": "(a phone number)"}

EXAMPLE_FAKE = (
    "Data Entry Clerk - Work From Home. Earn $500 weekly with no experience needed! "
    "We are looking for administrative assistants to start immediately. Flexible hours, "
    "easy work from home, paid weekly. Training provided. To apply, use the link below "
    "and send your bank details for direct deposit setup."
)
EXAMPLE_REAL = (
    "Software Developer. Our team builds digital tools for healthcare clients across Canada. "
    "You will design, develop and test web applications with our product and QA teams, "
    "take part in code reviews and help improve our development process. Requirements: "
    "3+ years of experience with Python or Java, experience with SQL databases, and good "
    "communication skills. Benefits: health and dental coverage, RRSP matching, "
    "and a hybrid work schedule from our Toronto office."
)


@st.cache_resource           
def load_model():
    return joblib.load(MODEL_FILE)


def word_influence(pipeline, cleaned_text):
    """How much each word/phrase in THIS ad pushed the prediction towards fake (+) or real (-)."""
    tfidf = pipeline.named_steps["tfidf"]
    clf = pipeline.named_steps["clf"]
    if hasattr(clf, "coef_"):                       # Logistic Regression
        weights = clf.coef_[0]
    elif hasattr(clf, "feature_log_prob_"):         # Naive Bayes
        weights = clf.feature_log_prob_[1] - clf.feature_log_prob_[0]
    else:                                           # e.g. Random Forest: no simple per-word weights
        return None
    vec = tfidf.transform([cleaned_text])
    idx = vec.nonzero()[1]
    if len(idx) == 0:
        return None
    names = tfidf.get_feature_names_out()[idx]
    contrib = np.asarray(vec[0, idx].todense()).ravel() * weights[idx]
    df = pd.DataFrame({"word": names, "influence": contrib})
    for token, nice in TOKEN_NAMES.items():
        df["word"] = df["word"].str.replace(token, nice, regex=False)
    return df.sort_values("influence")

st.set_page_config(page_title="Fake Job Posting Detector", page_icon="🔍", layout="centered")
st.title("🔍 Fake Job Posting Detector")
st.write("Paste the text of a job ad below. The model estimates whether it is "
         "**likely legitimate** or **likely fraudulent**, and shows which words "
         "influenced the result.")

if not MODEL_FILE.exists():
    st.error("No trained model found. Run `python src/train.py` first, then reload this page.")
    st.stop()
model = load_model()

with st.sidebar:
    st.header("About")
    st.write(f"**Model:** {type(model.named_steps['clf']).__name__} with TF-IDF "
             "(single words and two-word phrases)")
    st.write("**Trained on:** the EMSCAD dataset of real job ads from 2012–2014.")
    if RESULTS_FILE.exists():
        results = pd.read_csv(RESULTS_FILE)
        st.write("**F1-score on the fake class (test set):**")
        st.markdown("\n".join(f"- {r.model}: **{r.f1:.2f}**" for r in results.itertuples()))
    st.caption("Built for DPS970 by Ramandeep Kaur, Jeeya Patel and Shashini Ranasinghe.")

if "ad_text" not in st.session_state:
    st.session_state.ad_text = ""
col1, col2, _ = st.columns([1, 1, 1])
if col1.button("Example: scam-style ad"):
    st.session_state.ad_text = EXAMPLE_FAKE
if col2.button("Example: normal ad"):
    st.session_state.ad_text = EXAMPLE_REAL

ad_text = st.text_area("Job ad text", key="ad_text", height=230,
                       placeholder="Paste the title, company description, job description, "
                                   "requirements and benefits here...")

if st.button("Check this ad", type="primary"):
    cleaned = clean_text(ad_text or "")
    n_words = len(cleaned.split())

    if n_words == 0:
        st.warning("Please paste the text of a job ad first.")
        st.stop()

    prob_fake = float(model.predict_proba([cleaned])[0, 1])
    is_fake = prob_fake >= THRESHOLD
    confidence = prob_fake if is_fake else 1 - prob_fake
    def pct(p):
        return "over 99%" if p >= 0.995 else ("under 1%" if p < 0.005 else f"{p:.0%}")
    conf_text = pct(confidence)

    st.divider()
    if is_fake:
        st.error(f"### ⚠️ Likely fraudulent\nConfidence: **{conf_text}**")
    else:
        st.success(f"### ✅ Likely legitimate\nConfidence: **{conf_text}**")
    st.progress(prob_fake, text=f"Estimated chance this ad is fake: {pct(prob_fake)}")

    if n_words < SHORT_AD_WORDS:
        st.warning(f"This ad is short ({n_words} words). The model learned from full ads, "
                   "so this result is less reliable. Paste the whole ad if you can.")

    influence = word_influence(model, cleaned)
    if influence is not None:
        st.subheader("Words that influenced the result")
        left, right = st.columns(2)
        towards_fake = influence[influence["influence"] > 0].tail(8).iloc[::-1]
        towards_real = influence[influence["influence"] < 0].head(8)
        left.markdown("**Pushed towards _fraudulent_**")
        left.write("\n".join(f"- {w}" for w in towards_fake["word"]) or "_none_")
        right.markdown("**Pushed towards _legitimate_**")
        right.write("\n".join(f"- {w}" for w in towards_real["word"]) or "_none_")

    st.info(
        "**This is a support tool, not a final verdict.** It can be wrong: it may flag an "
        "honest employer or miss a well-written scam, and it was trained on ads from "
        "2012–2014, so newer scam styles may look different. Never send money or ID "
        "documents to apply for a job.\n\n"
        "🔒 Your text is processed in memory only. Nothing is saved."
    )