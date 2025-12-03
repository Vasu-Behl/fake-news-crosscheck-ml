import pandas as pd

df = pd.read_csv("gdelt_latest_headlines.csv")

# Add REAL label
df["label"] = "REAL"

df.to_csv("real_news_labeled.csv", index=False, encoding="utf-8")

print("Saved real_news_labeled.csv with REAL labels")
