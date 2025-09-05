import pandas as pd
import matplotlib.pyplot as plt

# 读取 CSV
df = pd.read_csv(r"C:\Users\23518\PycharmProjects\pythonProject\game_review_classifier\outputs\KeyBERT_phrases_classified\dimension_phrase_bank.csv")
df = df[df['dimension'] != 'unclassified_keywords']

# === 1. 每个维度的短语数量 ===
dim_counts = df.groupby("dimension")["phrase_lemma"].count().sort_values(ascending=False)

plt.figure(figsize=(8,5))
dim_counts.plot(kind="bar", color="skyblue", edgecolor="black")
plt.title("Number of Phrases per Dimension")
plt.xlabel("Dimension")
plt.ylabel("Phrase Count")
for i, count in enumerate(dim_counts):
    plt.text(i, count + 0.5, str(count), ha="center")
plt.tight_layout()
plt.show()

# === 2. 每个维度的总频率 ===
dim_freqs = df.groupby("dimension")["freq"].sum().sort_values(ascending=False)

plt.figure(figsize=(8,5))
dim_freqs.plot(kind="bar", color="lightgreen", edgecolor="black")
plt.title("Total Phrase Frequency per Dimension")
plt.xlabel("Dimension")
plt.ylabel("Total Frequency")
for i, count in enumerate(dim_freqs):
    plt.text(i, count + 0.5, str(count), ha="center")
plt.tight_layout()
plt.show()

# === 3. 分数 vs 频率 散点图 ===
plt.figure(figsize=(7,5))
plt.scatter(df["freq"], df["score"], alpha=0.6, c="purple")
plt.xlabel("Frequency")
plt.ylabel("Score")
plt.title("Score vs Frequency of Phrases")
plt.tight_layout()
plt.show()
