import pandas as pd

df = pd.read_csv("data/raw/fake_job_postings.csv")
print("Shape:", df.shape)
print(df["fraudulent"].value_counts())
print("Columns:", list(df.columns))