import os
import time
import warnings
from pathlib import Path

os.environ["PYTHONWARNINGS"] = "ignore::FutureWarning"
warnings.filterwarnings("ignore", category=FutureWarning)

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score, f1_score,
                             precision_score, recall_score)
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "processed"
REPORT_DIR = ROOT / "reports"
FIG_DIR = REPORT_DIR / "figures"
MODEL_DIR = ROOT / "models"

RANDOM_STATE = 42
RUN_RANDOM_FOREST = True      # stretch goal from the proposal (slowest model)

CV = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

def tfidf(**kwargs):
    """TF-IDF on words AND two-word phrases (bigrams), as in the proposal."""
    settings = dict(ngram_range=(1, 2), min_df=2, max_df=0.9, sublinear_tf=True)
    settings.update(kwargs)
    return TfidfVectorizer(**settings)


def build_models():
    models = {}

    models["Naive Bayes"] = (
        Pipeline([("tfidf", tfidf()), ("clf", MultinomialNB())]),
        {"clf__alpha": [0.01, 0.05, 0.1, 0.5, 1.0],
         "clf__fit_prior": [True, False]},
    )

    models["Logistic Regression"] = (
        Pipeline([("tfidf", tfidf()),
                  ("clf", LogisticRegression(class_weight="balanced", max_iter=2000,
                                             solver="liblinear"))]),
        {"clf__C": [0.1, 1, 10, 100],
         "tfidf__ngram_range": [(1, 1), (1, 2)]},
    )

    if RUN_RANDOM_FOREST:
        models["Random Forest"] = (
            Pipeline([("tfidf", tfidf(max_features=10000)),
                      ("clf", RandomForestClassifier(n_estimators=200,
                                                     class_weight="balanced_subsample",
                                                     n_jobs=-1,
                                                     random_state=RANDOM_STATE))]),
            {"clf__min_samples_leaf": [1, 2]},
        )
    return models

def scores(y_true, y_pred):
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
    }


def top_words(pipeline, n=20):
    """Words that push the Logistic Regression model towards 'fake' or 'real'."""
    names = pipeline.named_steps["tfidf"].get_feature_names_out()
    coefs = pipeline.named_steps["clf"].coef_[0]
    order = np.argsort(coefs)
    fake = pd.DataFrame({"word": names[order[::-1][:n]], "weight": coefs[order[::-1][:n]],
                         "pushes_towards": "fake"})
    real = pd.DataFrame({"word": names[order[:n]], "weight": coefs[order[:n]],
                         "pushes_towards": "real"})
    return pd.concat([fake, real], ignore_index=True)


def bias_check(test, y_pred, min_ads=50):
    """Error rates per group (proposal: 'check errors across these groups')."""
    df = test.copy()
    df["pred"] = y_pred
    df["country"] = df["location"].fillna("Unknown").str.split(",").str[0].str.strip()
    df.loc[df["country"] == "", "country"] = "Unknown"
    rows = []
    for col in ["required_experience", "employment_type", "industry", "country"]:
        df[col] = df[col].fillna("Unknown")
        for group, g in df.groupby(col):
            if len(g) < min_ads:
                continue
            real, fake = g[g["fraudulent"] == 0], g[g["fraudulent"] == 1]
            rows.append({
                "feature": col, "group": group, "ads": len(g), "fake_ads": len(fake),
                # honest ads wrongly flagged as fake
                "false_positive_rate": (real["pred"] == 1).mean() if len(real) else np.nan,
                # share of fake ads that were caught
                "recall": (fake["pred"] == 1).mean() if len(fake) else np.nan,
            })
    return pd.DataFrame(rows)

def main():
    train = pd.read_csv(DATA_DIR / "train.csv")
    test = pd.read_csv(DATA_DIR / "test.csv")
    X_train, y_train = train["text"].fillna(""), train["fraudulent"]
    X_test, y_test = test["text"].fillna(""), test["fraudulent"]
    print(f"Train: {len(train):,} ads ({y_train.sum()} fake)   "
          f"Test: {len(test):,} ads ({y_test.sum()} fake)\n")

    fitted, cv_f1, test_rows = {}, {}, []
    for name, (pipeline, grid) in build_models().items():
        n_combos = int(np.prod([len(v) for v in grid.values()]))
        print(f"{name}: {n_combos} combinations x {CV.get_n_splits()} folds "
              f"= {n_combos * CV.get_n_splits()} fits ...")
        start = time.time()
        search = GridSearchCV(pipeline, grid, scoring="f1", cv=CV, n_jobs=-1)
        search.fit(X_train, y_train)
        fitted[name] = search.best_estimator_
        cv_f1[name] = search.best_score_
        print(f"  best settings: {search.best_params_}")
        print(f"  cross-validation F1 = {search.best_score_:.3f}   "
              f"({time.time() - start:.0f} s)\n")

        pred = search.best_estimator_.predict(X_test)
        test_rows.append({"model": name, "cv_f1": search.best_score_, **scores(y_test, pred)})

    best_name = max(cv_f1, key=cv_f1.get)
    best_model = fitted[best_name]
    print(f"Best model by cross-validation F1: {best_name} ({cv_f1[best_name]:.3f})\n")

    REPORT_DIR.mkdir(exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    baseline_file = REPORT_DIR / "baseline_results.csv"
    baselines = pd.read_csv(baseline_file) if baseline_file.exists() else pd.DataFrame()
    comparison = pd.concat([baselines, pd.DataFrame(test_rows)], ignore_index=True)
    comparison = comparison[["model", "cv_f1", "accuracy", "precision", "recall", "f1"]]
    comparison.to_csv(REPORT_DIR / "model_comparison.csv", index=False)
    print("TEST-SET RESULTS (precision / recall / F1 are for the FAKE class):")
    print(comparison.round(3).to_string(index=False, na_rep="-"))
    print()

    names = list(fitted)
    fig, axes = plt.subplots(1, len(names), figsize=(4.3 * len(names), 4))
    for ax, name in zip(np.atleast_1d(axes), names):
        ConfusionMatrixDisplay.from_predictions(
            y_test, fitted[name].predict(X_test), display_labels=["Real", "Fake"],
            cmap="Blues", colorbar=False, ax=ax, values_format=",d")
        ax.set_title(name, fontweight="bold")
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "6_confusion_matrices.png", dpi=150)
    plt.close(fig)

    plot = comparison.iloc[::-1]
    fig, ax = plt.subplots(figsize=(7, 0.6 * len(plot) + 1.5))
    ax.barh(plot["model"], plot["f1"], color="#6a4ce2", height=0.55)
    for y, v in enumerate(plot["f1"]):
        ax.text(v + 0.01, y, f"{v:.2f}", va="center", color="#191919")
    ax.set_xlim(0, 1.05)
    ax.set_xlabel("F1-score on the fake class (test set)")
    ax.set_title("Model comparison: how well each one catches fake ads", fontweight="bold")
    ax.xaxis.grid(True, color="#e5e5e5")
    ax.set_axisbelow(True)
    for side in ["top", "right"]:
        ax.spines[side].set_visible(False)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "7_model_comparison.png", dpi=150)
    plt.close(fig)
    print("Saved reports/figures/6_confusion_matrices.png and 7_model_comparison.png")

    MODEL_DIR.mkdir(exist_ok=True)
    joblib.dump(best_model, MODEL_DIR / "best_model.joblib")
    print(f"Saved models/best_model.joblib  ({best_name})")

    if "Logistic Regression" in fitted:
        words = top_words(fitted["Logistic Regression"])
        words.to_csv(REPORT_DIR / "top_words.csv", index=False)
        print("\nWords pushing towards FAKE:",
              ", ".join(words.loc[words.pushes_towards == "fake", "word"].head(12)))
        print("Words pushing towards REAL:",
              ", ".join(words.loc[words.pushes_towards == "real", "word"].head(12)))

    proba = best_model.predict_proba(X_test)[:, 1]
    pred = best_model.predict(X_test)
    errors = test[["job_id", "industry", "location"]].copy()
    errors["prob_fake"] = proba.round(3)
    errors["text_start"] = X_test.str[:300]
    fp = errors[(pred == 1) & (y_test == 0)].sort_values("prob_fake", ascending=False)
    fn = errors[(pred == 0) & (y_test == 1)].sort_values("prob_fake")
    fp.head(10).to_csv(REPORT_DIR / "errors_false_positives.csv", index=False)
    fn.head(10).to_csv(REPORT_DIR / "errors_false_negatives.csv", index=False)
    print(f"\nBest model mistakes on the test set: {len(fp)} false positives "
          f"(real ads flagged), {len(fn)} false negatives (scams missed)")
    print("Saved the 10 most confident of each to reports/errors_*.csv")

    bias = bias_check(test, pred)
    bias.to_csv(REPORT_DIR / "bias_check.csv", index=False)
    print("\nBias check (groups with at least 50 test ads), highest false-positive rates:")
    print(bias.sort_values("false_positive_rate", ascending=False).head(8)
          .round(3).to_string(index=False))
    print("\nSaved reports/bias_check.csv")


if __name__ == "__main__":
    main()