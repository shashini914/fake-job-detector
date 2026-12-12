from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer

ROOT = Path(__file__).resolve().parents[1]
CLEAN_FILE = ROOT / "data" / "processed" / "clean.csv"
FIG_DIR = ROOT / "reports" / "figures"

REAL_COLOR = "#257de0"   # blue  = real ads
FAKE_COLOR = "#f47230"   # orange = fake ads
TEXT_DARK = "#191919"
TEXT_GREY = "#666666"
GRID_GREY = "#e5e5e5"

plt.rcParams.update({
    "font.size": 11,
    "axes.edgecolor": GRID_GREY,
    "axes.labelcolor": TEXT_GREY,
    "xtick.color": TEXT_GREY,
    "ytick.color": TEXT_GREY,
    "axes.titlesize": 13,
    "axes.titleweight": "bold",
    "axes.titlecolor": TEXT_DARK,
    "axes.spines.top": False,
    "axes.spines.right": False,
})


def save(fig, name):
    fig.tight_layout()
    fig.savefig(FIG_DIR / name, dpi=150)
    plt.close(fig)
    print(f"  saved reports/figures/{name}")


def chart_class_balance(df):
    counts = df["fraudulent"].value_counts().sort_index()
    labels = ["Real", "Fake"]
    fig, ax = plt.subplots(figsize=(6, 4))
    bars = ax.bar(labels, counts.values, color=[REAL_COLOR, FAKE_COLOR], width=0.5)
    for bar, n in zip(bars, counts.values):
        ax.text(bar.get_x() + bar.get_width() / 2, n, f"{n:,}\n({n / len(df):.1%})",
                ha="center", va="bottom", color=TEXT_DARK)
    ax.set_title("Only about 5% of the ads are fake")
    ax.set_ylabel("Number of ads")
    ax.set_ylim(0, counts.max() * 1.18)
    ax.yaxis.grid(True, color=GRID_GREY)
    ax.set_axisbelow(True)
    save(fig, "1_class_balance.png")

def chart_text_length(df):
    real = df.loc[df["fraudulent"] == 0, "word_count"]
    fake = df.loc[df["fraudulent"] == 1, "word_count"]
    fig, ax = plt.subplots(figsize=(6, 4))
    box = ax.boxplot([real, fake], tick_labels=["Real", "Fake"], showfliers=False,
                     patch_artist=True, widths=0.45,
                     medianprops={"color": TEXT_DARK, "linewidth": 2})
    for patch, color in zip(box["boxes"], [REAL_COLOR, FAKE_COLOR]):
        patch.set_facecolor(color)
        patch.set_alpha(0.85)
        patch.set_edgecolor(color)
    ax.set_title("How long are real vs fake ads?")
    ax.set_ylabel("Words per ad (outliers hidden)")
    ax.yaxis.grid(True, color=GRID_GREY)
    ax.set_axisbelow(True)
    save(fig, "2_ad_length.png")
    print(f"    median words: real {real.median():.0f}, fake {fake.median():.0f}")


def chart_fraud_rate_by_flag(df):
    overall = df["fraudulent"].mean() * 100
    rows = [
        ("No company logo", df["has_company_logo"] == 0),
        ("Has company logo", df["has_company_logo"] == 1),
        ("Company profile missing", df["company_profile_missing"] == 1),
        ("Company profile given", df["company_profile_missing"] == 0),
        ("Remote (telecommuting)", df["telecommuting"] == 1),
        ("Not remote", df["telecommuting"] == 0),
    ]
    names = [r[0] for r in rows][::-1]
    rates = [df.loc[mask, "fraudulent"].mean() * 100 for _, mask in rows][::-1]

    fig, ax = plt.subplots(figsize=(7, 4.2))
    ax.barh(names, rates, color=FAKE_COLOR, height=0.55)
    for y, r in enumerate(rates):
        ax.text(r + 0.3, y, f"{r:.1f}%", va="center", color=TEXT_DARK)
    ax.axvline(overall, color=TEXT_GREY, linestyle="--", linewidth=1)
    ax.set_title("Share of ads that are fake, by feature")
    ax.set_xlabel(f"% of ads that are fake   (dashed line = all ads, {overall:.1f}%)")
    ax.set_xlim(0, max(rates) * 1.2)
    ax.xaxis.grid(True, color=GRID_GREY)
    ax.set_axisbelow(True)
    save(fig, "3_fraud_rate_by_feature.png")
    for n, r in zip(names[::-1], rates[::-1]):
        print(f"    {n:<26} {r:5.1f}% fake")


def chart_fake_words(df, top_n=15):
    
    vec = CountVectorizer(stop_words="english", binary=True, min_df=20,
                          token_pattern=r"(?u)\b[a-z$][a-z$]+\b")
    X = vec.fit_transform(df["text"])
    words = np.array(vec.get_feature_names_out())
    y = df["fraudulent"].values

    fake_pct = np.asarray(X[y == 1].sum(axis=0)).ravel() / (y == 1).sum() * 100
    real_pct = np.asarray(X[y == 0].sum(axis=0)).ravel() / (y == 0).sum() * 100


    diff = fake_pct - real_pct
    order = np.argsort(diff)[::-1][:top_n]
    order = order[diff[order] > 0][::-1]               # keep only words MORE common in fake ads

    ypos = np.arange(len(order))
    h = 0.36
    fig, ax = plt.subplots(figsize=(7.5, 6))
    ax.barh(ypos + h / 2, fake_pct[order], height=h, color=FAKE_COLOR, label="Fake ads")
    ax.barh(ypos - h / 2, real_pct[order], height=h, color=REAL_COLOR, label="Real ads")
    ax.set_yticks(ypos)
    ax.set_yticklabels(words[order])
    ax.set_title(f"Top {len(order)} words used much more in fake ads")
    ax.set_xlabel("% of ads that contain the word")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=2, frameon=False)
    ax.xaxis.grid(True, color=GRID_GREY)
    ax.set_axisbelow(True)
    save(fig, "4_words_typical_of_fake_ads.png")
    for i in order[::-1]:
        print(f"    {words[i]:<14} fake {fake_pct[i]:5.1f}%   real {real_pct[i]:5.1f}%")


def main():
    df = pd.read_csv(CLEAN_FILE)
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    print(f"Loaded {len(df):,} cleaned ads\n")

    print("Chart 1: class balance")
    chart_class_balance(df)
    print("Chart 2: ad length")
    chart_text_length(df)
    print("Chart 3: fraud rate by feature")
    chart_fraud_rate_by_flag(df)
    print("Chart 4: words typical of fake ads")
    chart_fake_words(df)
    print("\nDone. Open the reports/figures folder to see the charts.")


if __name__ == "__main__":
    main()