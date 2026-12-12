import re
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
RAW_FILE = ROOT / "data" / "raw" / "fake_job_postings.csv"
OUT_DIR = ROOT / "data" / "processed"

RANDOM_STATE = 42      
TEST_SIZE = 0.20       

TEXT_COLS = ["title", "company_profile", "description", "requirements", "benefits"]

META_COLS = [
    "job_id", "location", "industry", "function", "employment_type",
    "required_experience", "required_education",
    "telecommuting", "has_company_logo", "has_questions",
]


def clean_text(text: str) -> str:
    """Make one ad's text clean and consistent."""
    text = re.sub(r"#URL_[^#]*#", " urltoken ", text)
    text = re.sub(r"#EMAIL_[^#]*#", " emailtoken ", text)
    text = re.sub(r"#PHONE_[^#]*#", " phonetoken ", text)

    text = re.sub(r"<[^>]+>", " ", text)                       # remove HTML tags
    text = re.sub(r"(https?://\S+|www\.\S+)", " urltoken ", text)  # real links

    text = re.sub(r"([a-z])([A-Z])", r"\1 \2", text)

    text = text.lower()
    
    text = re.sub(r"[^a-z0-9$\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()                   # collapse extra spaces
    return text


def main() -> None:
    
    df = pd.read_csv(RAW_FILE)
    print(f"Loaded {len(df):,} rows and {df.shape[1]} columns")

    print("\nMissing values in the text fields:")
    for col in TEXT_COLS:
        n = df[col].isna().sum()
        print(f"  {col:<16} {n:>6,} missing ({n / len(df):.1%})")

    dup_rows = df.drop(columns="job_id").duplicated().sum()
    print(f"\nExact duplicate rows (ignoring job_id): {dup_rows:,}")

    counts = df["fraudulent"].value_counts()
    print(f"\nReal ads: {counts[0]:,}   Fake ads: {counts[1]:,} "
          f"({counts[1] / len(df):.1%} fake)")

    df["company_profile_missing"] = df["company_profile"].isna().astype(int)
    df[TEXT_COLS] = df[TEXT_COLS].fillna("")
    df["text_raw"] = df[TEXT_COLS].agg(" ".join, axis=1)

    df["text"] = df["text_raw"].apply(clean_text)
    df["word_count"] = df["text"].str.split().str.len()

    before = len(df)
    df = df[df["text"].str.len() > 0]
    df = df.drop_duplicates(subset=["text", "fraudulent"])

    conflicting = df.duplicated(subset="text", keep=False)
    df = df[~conflicting]
    print(f"\nRemoved {before - len(df):,} empty/duplicate ads -> {len(df):,} ads left")

    keep = META_COLS + ["company_profile_missing", "word_count", "text", "fraudulent"]
    df = df[keep].reset_index(drop=True)

    train, test = train_test_split(
        df,
        test_size=TEST_SIZE,
        stratify=df["fraudulent"], 
        random_state=RANDOM_STATE,
    )

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT_DIR / "clean.csv", index=False)
    train.to_csv(OUT_DIR / "train.csv", index=False)
    test.to_csv(OUT_DIR / "test.csv", index=False)

    print("\nSaved:")
    for name, part in [("clean.csv", df), ("train.csv", train), ("test.csv", test)]:
        print(f"  {name:<10} {len(part):>6,} rows, {part['fraudulent'].mean():.1%} fake")

    print("\nExample cleaned text (first 300 characters):")
    print(" ", df.loc[0, "text"][:300])


if __name__ == "__main__":
    main()