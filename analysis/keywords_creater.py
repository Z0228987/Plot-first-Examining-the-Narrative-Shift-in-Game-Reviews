import os
import spacy
from sklearn.feature_extraction.text import TfidfVectorizer
from collections import Counter

# Define paths
folder_path = r"C:\Users\23518\PycharmProjects\pythonProject\cgw_txt_crawled"
all_keywords_output = r"C:\Users\23518\PycharmProjects\pythonProject\all_keywords.txt"

# Get list of .txt files
file_list = [f for f in os.listdir(folder_path) if f.endswith('.txt')]

# Load spaCy model
nlp = spacy.load("en_core_web_sm")
nlp.max_length = 2_000_000

def spacy_tokenizer(text):
    doc = nlp(text)
    return [token.lemma_.lower() for token in doc if token.pos_ in ["NOUN", "ADJ"] and not token.is_stop and token.is_alpha]

# Use Counter to track keyword frequencies
all_keywords_counter = Counter()

# Loop through all files and extract keywords
for filename in file_list:
    file_path = os.path.join(folder_path, filename)
    with open(file_path, 'r', encoding='utf-8') as f:
        text = f.read().strip()
        if not text:
            continue
    print(f"✅ Extracting keywords from: {filename}")

    vectorizer = TfidfVectorizer(tokenizer=spacy_tokenizer, max_features=30)
    tfidf_matrix = vectorizer.fit_transform([text])
    keywords = vectorizer.get_feature_names_out()

    all_keywords_counter.update(keywords)

# Save all keywords and frequencies to txt file
with open(all_keywords_output, 'w', encoding='utf-8') as out:
    out.write("Keyword\tFrequency\n")
    for word, freq in all_keywords_counter.most_common():
        out.write(f"{word}\t{freq}\n")

print(f"\n✅ All keywords written to: {all_keywords_output}")

