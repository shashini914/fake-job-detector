import re
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score, classification_report,
                             f1_score, precision_score, recall_score)

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "processed"
REPORT_DIR = ROOT / "reports"
FIG_DIR = REPORT_DIR / "figures"


RED_FLAGS = [
    "work from home", "from home", "earn", "easy money", "extra income",
    "no experience", "data entry", "weekly pay", "paid weekly", "per week",
    "cash", "immediately", "urgent", "start today", "unlimited",
    "bonus", "bonuses", "wire", "western union", "money order",
    "bank account", "paypal", "investment", "fee", "$",
]


def count_red_flags(text: str) -> int:
    """How many DIFFERENT red-flag phrases appear in the ad."""
    hits = 0
    for phrase in RED_FLAGS:
        if phrase == "$":
            found = "$" in text
        else:
            
            found = re.search(rf"\b{re.escape(phrase)}\b", text) is not None
        hits += found
    return hits


def scores(y_true, y_pred):
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
    }


def main():
    train = pd.read_csv(DATA_DIR / "train.csv")
    test = pd.read_csv(DATA_DIR / "test.csv")
    train["text"] = train["text"].fillna("")
    test["text"] = test["text"].fillna("")
    print(f"Train: {len(train):,} ads   Test: {len(test):,} ads\n")

    train["flags"] = train["text"].apply(count_red_flags)
    test["flags"] = test["text"].apply(count_red_flags)

    print("Choosing N on the training set (fraud class scores):")
    print(f"  {'N':>2}  {'precision':>9}  {'recall':>6}  {'F1':>5}")
    best_n, best_f1 = 1, -1.0
    for n in range(1, 9):
        pred = (train["flags"] >= n).astype(int)
        s = scores(train["fraudulent"], pred)
        print(f"  {n:>2}  {s['precision']:>9.3f}  {s['recall']:>6.3f}  {s['f1']:>5.3f}")
        if s["f1"] > best_f1:
            best_n, best_f1 = n, s["f1"]
    print(f"\nBest rule: an ad is fake if it has at least {best_n} red flags "
          f"(train F1 = {best_f1:.3f})")

    y_test = test["fraudulent"]
    keyword_pred = (test["flags"] >= best_n).astype(int)
    always_real = pd.Series(0, index=test.index)   # the "accuracy trap" from the proposal

    results = pd.DataFrame([
        {"model": "Always 'legitimate'", **scores(y_test, always_real)},
        {"model": f"Keyword rule (N >= {best_n})", **scores(y_test, keyword_pred)},
    ])
    print("\nTest-set results (precision / recall / F1 are for the FAKE class):")
    print(results.round(3).to_string(index=False))

    print("\nFull classification report for the keyword rule:")
    print(classification_report(y_test, keyword_pred, target_names=["Real", "Fake"],
                                digits=3, zero_division=0))

    FIG_DIR.mkdir(parents=True, exist_ok=True)
    results.to_csv(REPORT_DIR / "baseline_results.csv", index=False)
    print("Saved reports/baseline_results.csv")

    fig, ax = plt.subplots(figsize=(5, 4.3))
    ConfusionMatrixDisplay.from_predictions(
        y_test, keyword_pred, display_labels=["Real", "Fake"],
        cmap="Blues", colorbar=False, ax=ax, values_format=",d")
    ax.set_title(f"Keyword rule (N >= {best_n}) on the test set", fontweight="bold")
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "5_baseline_confusion_matrix.png", dpi=150)
    plt.close(fig)
    print("Saved reports/figures/5_baseline_confusion_matrix.png")


if __name__ == "__main__":
    main()