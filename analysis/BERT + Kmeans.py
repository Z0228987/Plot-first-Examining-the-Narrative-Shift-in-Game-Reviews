# -*- coding: utf-8 -*-
"""
This script analyzes the content migration of game reviews over time.
It uses a pre-trained BERT model to convert review texts into semantic vectors (embeddings),
then applies the K-Means algorithm to cluster these reviews based on their content.
Finally, it visualizes the distribution of these clusters over the years to reveal
how the focus of reviews has evolved.
"""

import os
import pandas as pd
import numpy as np
from tqdm import tqdm
import torch
from transformers import BertTokenizer, BertModel
from sklearn.cluster import KMeans
from sklearn.feature_extraction.text import TfidfVectorizer
import matplotlib.pyplot as plt
import seaborn as sns

# --- Step 1: Configuration & Data Loading (段落处理版) ---

# --- IMPORTANT: PLEASE CONCONFIGURE THESE VARIABLES ---
# Path to your metadata CSV file
METADATA_CSV_PATH = r"C:\Users\23518\Desktop\论文2\meta_filename_year.csv"
# Path to the folder containing your .txt review files
TEXT_FILES_FOLDER = r"C:\Users\23518\PycharmProjects\pythonProject\game_review_classifier\filtered_reviews"
# The name of the column in your CSV that contains the filenames
FILENAME_COLUMN = 'filename'
# The name of the column in your CSV that contains the publication year
YEAR_COLUMN = 'year'
# --- END OF CONFIGURATION ---

print("--- Step 1: Loading Data and Splitting into Paragraphs ---")

try:
    df_meta = pd.read_csv(METADATA_CSV_PATH)
    print(f"Successfully loaded metadata from '{METADATA_CSV_PATH}'.")
except FileNotFoundError:
    print(f"FATAL ERROR: The metadata file was not found at '{METADATA_CSV_PATH}'. Please check the path.")
    exit()

data_records = []
print(f"Reading text files from folder: '{TEXT_FILES_FOLDER}'...")

# 循环遍历元数据文件中的每一行
for _, row in tqdm(df_meta.iterrows(), total=df_meta.shape[0], desc="Loading and splitting files"):
    filename = row[FILENAME_COLUMN]
    year = row[YEAR_COLUMN]
    file_path = os.path.join(TEXT_FILES_FOLDER, filename)

    try:
        with open(file_path, 'r', encoding='utf-8', errors='ignore') as f:
            full_text = f.read()

        # 按空行分割文本，这通常是划分段落的有效方法
        paragraphs = full_text.split('\n\n')

        # 为每个段落创建一个单独的数据记录
        for i, para_text in enumerate(paragraphs):
            # 清理段落文本，去除首尾多余的空白符
            cleaned_para = para_text.strip()

            # 确保段落不是空的
            if cleaned_para:
                data_records.append({
                    'filename': filename,
                    'year': year,
                    'paragraph_id': i,  # 新增：段落编号，方便追溯
                    'text': cleaned_para  # 这里的text现在是段落内容
                })

    except FileNotFoundError:
        print(f"\nWarning: File '{filename}' listed in CSV but not found in folder. Skipping.")

# 从加载的数据创建最终的DataFrame
df = pd.DataFrame(data_records)

if df.empty:
    print("\nFATAL ERROR: No data was loaded. Please check your file paths and CSV content.")
    exit()

# 注意：现在的行数会远大于文件数，因为每个文件都被分成了多个段落
print(f"\nSuccessfully loaded and split {df_meta.shape[0]} files into {len(df)} paragraphs.")
print("Data preview (each row is now a paragraph):")
print(df.head())

# --- Step 2: Feature Extraction with SentenceTransformer (Faster & Simpler) ---

print("\n--- Step 2: Extracting Features with all-mpnet-base-v2 ---")

# Import the necessary library
# Make sure you have installed it: pip install -U sentence-transformers
from sentence_transformers import SentenceTransformer
import torch
import numpy as np
from tqdm import tqdm

# Check for CUDA availability and set device
device = 'cuda' if torch.cuda.is_available() else 'cpu'
print(f"Using device: '{device}'")

# --- MODEL LOADING ---
# Load the pre-trained 'all-MiniLM-L6-v2' model.
# The library will handle downloading it the first time.
print("Loading 'all-MiniLM-L6-v2' model...")
model = SentenceTransformer('all-MiniLM-L6-v2', device=device)
print("Model loaded successfully.")


# --- BATCH EMBEDDING GENERATION ---
print("Generating embeddings for all reviews. This will be much faster now!")

# Convert the 'text' column to a list for efficient processing
all_texts = df['text'].tolist()

# Define the batch size. You can adjust this based on your GPU's VRAM.
# For this model, 64 or 128 is usually a good starting point.
batch_size = 64

# Generate embeddings. The .encode() method handles everything:
# tokenization, padding, running the model, and pooling.
# It also shows a progress bar by default.
embeddings = model.encode(
    all_texts,
    batch_size=batch_size,
    show_progress_bar=True
)

print(
    f"\nFeature extraction complete! Generated {embeddings.shape[0]} vectors with {embeddings.shape[1]} dimensions each."
)

# --- Step 3: K-Means Clustering ---

print("\n--- Step 3: Performing K-Means Clustering ---")
# 3.1 (Optional but recommended) Find the optimal k using the Elbow Method
print("Calculating SSE for a range of k values (Elbow Method)...")
sse = []  # Sum of Squared Errors
k_range = range(1, 11)
for k in tqdm(k_range, desc="Testing k values"):
    kmeans = KMeans(n_clusters=k, random_state=42, n_init='auto')
    kmeans.fit(embeddings)
    sse.append(kmeans.inertia_)  # .inertia_ is the SSE for the fitted model

# Plot and save the Elbow Method graph
plt.figure(figsize=(10, 6))
plt.plot(k_range, sse, marker='o', linestyle='--')
plt.title('Elbow Method for Optimal k', fontsize=15)
plt.xlabel('Number of Clusters (k)', fontsize=12)
plt.ylabel('Sum of Squared Errors (SSE)', fontsize=12)
plt.xticks(k_range)
plt.grid(True)
plt.savefig("elbow_method.png")
print("Elbow Method graph saved as 'elbow_method.png'. Use the 'elbow' point to determine the best k.")

# 3.2 Run the final K-Means clustering
# Based on your research design, k=5 is a logical starting point.
k_optimal = 5
print(f"\nProceeding with k={k_optimal} for final clustering...")
kmeans = KMeans(n_clusters=k_optimal, random_state=42, n_init='auto')
df['cluster'] = kmeans.fit_predict(embeddings)
print("Clustering complete! Each review has been assigned a cluster label.")
print("Data preview with cluster labels:")
print(df[['year', 'filename', 'cluster']].head())

# --- Step 4: Analysis and Visualization ---

print("\n--- Step 4: Analyzing and Visualizing Results ---")
# 4.1 Interpret the meaning of each cluster
print("Analyzing top keywords for each cluster to understand their meaning...")
for i in range(k_optimal):
    cluster_texts = df[df['cluster'] == i]['text'].tolist()

    if cluster_texts:
        # Use TF-IDF to find the most representative words and bigrams for each cluster
        vectorizer = TfidfVectorizer(stop_words='english', max_features=15, ngram_range=(1, 2))
        vectorizer.fit_transform(cluster_texts)
        top_words = vectorizer.get_feature_names_out()

        print(f"\n- - - - - - - - - - Cluster {i} ({len(cluster_texts)} reviews) - - - - - - - - - -")
        print(f"  Top Keywords: {', '.join(top_words)}")
        print("  Representative Review Snippet(s):")
        for text in pd.Series(cluster_texts).sample(min(len(cluster_texts), 2)).tolist():
            print(f"    -> \"{text[:120].strip()}...\"")

# 4.2 Visualize cluster distribution over time
print("\nGenerating time-series plot of cluster distribution...")
# Group by year and cluster, then count the number of reviews
yearly_distribution = df.groupby(['year', 'cluster']).size().unstack(fill_value=0)

# Calculate the percentage of each cluster per year to normalize for varying numbers of reviews
yearly_percentage = yearly_distribution.divide(yearly_distribution.sum(axis=1), axis=0) * 100

# (After calculating 'yearly_percentage')

plt.figure(figsize=(16, 9))
colors = plt.cm.viridis(np.linspace(0, 1, k_optimal))

# --- CHANGE IS HERE ---
# Create a line plot instead of a stackplot
for i, color in enumerate(colors):
    plt.plot(yearly_percentage.index, yearly_percentage[i], label=f'Cluster {i}', color=color, linewidth=2.5)
# --- END OF CHANGE ---

plt.title('Evolution of Review Content Focus Over Time (1981-2006)', fontsize=18, pad=20)
plt.xlabel('Year', fontsize=14)
plt.ylabel('Percentage of Reviews (%)', fontsize=14)
plt.legend(title='Content Cluster', loc='upper left')
plt.xlim(df['year'].min(), df['year'].max())
plt.grid(True, linestyle='--', alpha=0.5)
plt.tight_layout()
plt.savefig('cluster_distribution_over_time_linechart.png', dpi=300) # Save as a new file

# --- Step 5: Save Final Results ---

print("\n--- Step 5: Save Final Results ---")

# Create an empty list to store the sampled DataFrames from each cluster
sampled_reviews_list = []
num_samples_per_cluster = 5  # The number of reviews you want to save per cluster

print(f"Sampling {num_samples_per_cluster} reviews from each cluster for the output file...")

# Loop through each unique cluster number
for i in range(k_optimal):
    # Filter the main DataFrame to get only the reviews for the current cluster
    cluster_df = df[df['cluster'] == i]

    # Check if the cluster has enough reviews to sample from
    # If not, just take all the reviews in that cluster
    num_to_sample = min(num_samples_per_cluster, len(cluster_df))

    if num_to_sample > 0:
        # Take a random sample of reviews from this cluster
        # Using a fixed random_state ensures you get the same sample if you run the script again
        sample_df = cluster_df.sample(n=num_to_sample, random_state=42)

        # Add the sampled DataFrame to our list
        sampled_reviews_list.append(sample_df)

# Combine all the small, sampled DataFrames into one final DataFrame
final_samples_df = pd.concat(sampled_reviews_list)

# Clean up newline characters from the 'text' column to make the CSV cleaner
print("Cleaning up newline characters from the text before saving...")
final_samples_df['text'] = final_samples_df['text'].str.replace('\r', ' ').str.replace('\n', ' ')

# Define the output filename
output_filename = 'sampled_reviews_per_cluster.csv'

# Save only the relevant columns to the new CSV file
# We drop 'embedding' as it's very large and not human-readable
final_samples_df[['filename', 'year', 'cluster', 'text']].to_csv(
    output_filename,
    index=False,
    encoding='utf-8-sig'
)

print(f"\nSuccessfully saved a sample of {len(final_samples_df)} reviews to '{output_filename}'.")
print("Each review in the file is marked with its corresponding cluster number.")
print("\n--- Analysis pipeline finished successfully! ---")