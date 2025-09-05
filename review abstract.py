import os

import spacy
from sklearn.feature_extraction.text import TfidfVectorizer

# Set the input and output directories
input_folder = r"C:\Users\23518\PycharmProjects\pythonProject\cgw_txt_crawled"
output_folder = r"C:\Users\23518\PycharmProjects\pythonProject\comments_output"

# Create the output folder if it doesn't exist
os.makedirs(output_folder, exist_ok=True)

# Read all .txt files from the input folder
file_list = [f for f in os.listdir(input_folder) if f.endswith('.txt')]

# Load spaCy English model
nlp = spacy.load("en_core_web_sm")
nlp.max_length = 2_000_000

# Custom tokenizer: extract lemmatized nouns/adjectives, remove stopwords and non-alphabetic tokens
def spacy_tokenizer(text):
    doc = nlp(text)
    return [token.lemma_.lower() for token in doc if
            token.pos_ in ["NOUN", "ADJ"] and not token.is_stop and token.is_alpha]

# Function to extract paragraphs containing at least a threshold number of keywords
def extract_comment_paragraphs(text, keywords, threshold=2):
    paragraphs = [p.strip() for p in text.split('\n') if p.strip()]
    selected = []
    for para in paragraphs:
        count = sum(1 for kw in keywords if kw in para.lower())
        if count >= threshold:
            selected.append(para)
    return selected

# Iterate over each file and process
for filename in file_list:
    file_path = os.path.join(input_folder, filename)

    with open(file_path, 'r', encoding='utf-8') as f:
        raw_text = f.read().strip()
        if not raw_text:
            print(f"⚠️ Skipping empty file: {filename}")
            continue

    print(f"🔍 Processing file: {filename}")

    # Extract top 30 keywords using TF-IDF
    vectorizer = TfidfVectorizer(tokenizer=spacy_tokenizer, max_features=30)
    tfidf_matrix = vectorizer.fit_transform([raw_text])
    keywords = vectorizer.get_feature_names_out( )

    # Extract paragraphs containing relevant comments
    comment_paragraphs = extract_comment_paragraphs(raw_text, keywords, threshold=2)

    # Save results to output file
    output_path = os.path.join(output_folder, filename)
    with open(output_path, 'w', encoding='utf-8') as out:
        out.write("【Extracted Keywords】\n")
        for kw in keywords:
            count = raw_text.lower().count(kw)
            out.write(f"{kw}: {count}\n")

        out.write("\n【Relevant Comment Paragraphs】\n\n")
        for para in comment_paragraphs:
            out.write(para + "\n\n")

    print(f"✅ Finished processing: {filename}, number of extracted paragraphs: {len(comment_paragraphs)}")


