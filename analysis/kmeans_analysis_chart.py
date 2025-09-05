# -*- coding: utf-8 -*-
"""
脚本功能：分析游戏评测内容随时间迁移的演变趋势。
实现方法：
1.  加载评测文本数据，并按段落切分。
2.  使用高效的 Sentence-Transformers 模型将段落文本转换为语义向量。
3.  对部分向量样本进行 K-Means 聚类，以定义出核心主题（如玩法、画面等）。
4.  为数据集中的所有段落打上定义好的主题标签。
5.  聚合每个文档的主题构成比例。
6.  可视化主题构成比例随年份的变化。
"""
import os
import pandas as pd
import numpy as np
from tqdm import tqdm
import torch
from sklearn.cluster import KMeans
from sentence_transformers import SentenceTransformer
import matplotlib.pyplot as plt

# --- 步骤 0: 配置 (请务必修改以下路径!) ---
print("--- Step 0: Configuration ---")
# Path to your metadata CSV file (元数据CSV文件路径)
METADATA_CSV_PATH = r"C:\Users\23518\Desktop\论文2\meta_filename_year.csv"
# Path to the folder containing your .txt review files (评测文本.txt文件所在文件夹路径)
TEXT_FILES_FOLDER = r"C:\Users\23518\PycharmProjects\pythonProject\game_review_classifier\filtered_reviews"
# The name of the column in your CSV that contains the filenames (CSV中包含文件名的列名)
FILENAME_COLUMN = 'filename'
# The name of the column in your CSV that contains the publication year (CSV中包含年份的列名)
YEAR_COLUMN = 'year'
print("Configuration loaded.")

# --- 步骤 1: 加载数据并切分段落 ---
print("\n--- Step 1: Loading data and splitting into paragraphs ---")
try:
    df_meta = pd.read_csv(METADATA_CSV_PATH)
except FileNotFoundError:
    print(f"FATAL ERROR: The metadata file was not found at '{METADATA_CSV_PATH}'.")
    exit()

data_records = []
for _, row in tqdm(df_meta.iterrows(), total=df_meta.shape[0], desc="Reading and splitting files"):
    filename = row[FILENAME_COLUMN]
    year = row[YEAR_COLUMN]
    file_path = os.path.join(TEXT_FILES_FOLDER, filename)

    try:
        with open(file_path, 'r', encoding='utf-8', errors='ignore') as f:
            full_text = f.read()

        # 按空行切分段落，并清除每个段落首尾的空白
        paragraphs = [p.strip() for p in full_text.split('\n\n') if p.strip()]

        for i, para_text in enumerate(paragraphs):
            data_records.append({
                'filename': filename,
                'year': year,
                'paragraph_id': i,
                'text': para_text
            })
    except FileNotFoundError:
        print(f"\nWarning: File '{filename}' not found. Skipping.")

df = pd.DataFrame(data_records)

if df.empty:
    print("\nFATAL ERROR: No data was loaded. Check your paths and CSV content.")
    exit()

print(f"\nSuccessfully loaded and split {df_meta.shape[0]} files into {len(df)} paragraphs.")

# 创建用于主题定义的样本
NUM_SAMPLES_FOR_CLUSTERING = 20000
if len(df) > NUM_SAMPLES_FOR_CLUSTERING:
    print(f"Sampling {NUM_SAMPLES_FOR_CLUSTERING} paragraphs for K-Means training.")
    df_sample = df.sample(n=NUM_SAMPLES_FOR_CLUSTERING, random_state=42)
else:
    df_sample = df.copy()

# --- 步骤 2 & 3: 使用高速模型定义主题并为所有段落打标签 ---
print("\n--- Step 2 & 3: Defining topics and tagging all paragraphs ---")

# 检查是否有可用的GPU，并设置设备
device = 'cuda' if torch.cuda.is_available() else 'cpu'
print(f"Using device: {device}")

# 加载一个预训练好的、速度极快的句子嵌入模型
print("Loading Sentence-Transformer model ('all-MiniLM-L6-v2')...")
model = SentenceTransformer('all-MiniLM-L6-v2', device=device)

# --- 2a: 为样本段落生成嵌入向量并训练K-Means ---
print("\nGenerating embeddings for the sample paragraphs to define topics...")
sample_texts = df_sample['text'].tolist()
sample_embeddings = model.encode(sample_texts, show_progress_bar=True, device=device)

# 训练K-Means模型以定义主题
k_optimal = 5  # 您可以根据需要调整主题数量
print(f"\nTraining K-Means on {len(df_sample)} samples to define {k_optimal} topics...")
kmeans_model = KMeans(n_clusters=k_optimal, random_state=42, n_init='auto')
kmeans_model.fit(sample_embeddings)
print("Topic definition complete. K-Means model is trained.")

# --- 2b: (可选) 解释每个主题的含义 ---
print("\n--- Analyzing keywords for each topic cluster ---")
for i in range(k_optimal):
    # 找到属于当前簇的示例文本
    cluster_texts = df_sample[kmeans_model.labels_ == i]['text'].tolist()
    # 打印前几个示例文本的片段以帮助理解主题
    print(f"\n--- Topic Cluster {i} ---")
    for text in cluster_texts[:3]:  # 显示最多3个例子
        print(f"  -> \"{text[:100].strip()}...\"")

# --- 步骤 2c: 使用 t-SNE 可视化主题聚类效果 ---
print("\n--- Visualizing topic clusters with t-SNE ---")
from sklearn.manifold import TSNE
import seaborn as sns

# We already have 'sample_embeddings' and 'kmeans_model.labels_' from the previous step

# Initialize t-SNE. n_components=2 means we are projecting to 2D.
# Perplexity is related to the number of nearest neighbors considered for each point.
# A value between 5 and 50 is common.
tsne = TSNE(n_components=2, perplexity=30, random_state=42, max_iter=300, init='pca', learning_rate='auto')

print("Running t-SNE... (this may take a few minutes)")
# Fit and transform the high-dimensional embedding data to 2D
embeddings_2d = tsne.fit_transform(sample_embeddings)

# Create a new DataFrame for easy plotting
df_plot = pd.DataFrame(embeddings_2d, columns=['x', 'y'])
df_plot['topic'] = kmeans_model.labels_

# Use the topic names you defined earlier
topic_names = {
    0: 'Aesthetic',
    1: 'Technical',
    2: 'Playability',
    3: 'Design & Genre',
    4: 'Narrative'
}
df_plot['topic_name'] = df_plot['topic'].map(topic_names)

# Create the scatterplot
plt.figure(figsize=(14, 10))
sns.scatterplot(
    data=df_plot,
    x='x',
    y='y',
    hue='topic_name',
    palette=sns.color_palette("viridis", n_colors=k_optimal),
    s=50, # size of the points
    alpha=0.6 # transparency of the points
)

plt.title('t-SNE Visualization of Game Review Topic Clusters', fontsize=18)
plt.xlabel('t-SNE Dimension 1', fontsize=12)
plt.ylabel('t-SNE Dimension 2', fontsize=12)
plt.legend(title='Topics', loc='best')
plt.grid(True, linestyle='--', alpha=0.5)

tsne_filename = 'topic_clusters_tsne2.png'
plt.savefig(tsne_filename, dpi=300)
print(f"t-SNE visualization saved to '{tsne_filename}'")

# --- 3: 为数据集中的所有段落打上主题标签 ---
print("\nTagging all paragraphs in the full dataset...")
all_texts = df['text'].tolist()
# model.encode 方法内部已实现高效的批处理，会自动利用GPU
all_embeddings = model.encode(all_texts, show_progress_bar=True, device=device)
all_labels = kmeans_model.predict(all_embeddings)

df['topic'] = all_labels
print("Tagging complete.")

# --- 步骤 4: 聚合主题到文档，并进行年度趋势分析 ---
print("\n--- Step 4: Aggregating topics and analyzing trends ---")

# 核心聚合操作：按文件名和年份分组，然后统计每个主题标签出现的次数
topic_counts = df.groupby(['year', 'filename'])['topic'].value_counts().unstack(fill_value=0)

# 计算每个文档的主题构成百分比
topic_distribution = topic_counts.divide(topic_counts.sum(axis=1), axis=0)

# 按年份计算所有文档的平均主题分布
yearly_avg_distribution = topic_distribution.groupby('year').mean() * 100

print("\nYearly average topic distribution (%):")
print(yearly_avg_distribution.head())

# --- 步骤 5: 可视化结果 ---
print("\n--- Step 5: Visualizing results ---")

# 您可以根据步骤2b中对主题的理解，为它们命名
topic_names = {
    0: 'Aesthetic',
    1: 'Technical',
    2: 'Playability',
    3: 'Design & Genre',
    4: 'Narrative'
}
yearly_avg_distribution = yearly_avg_distribution.rename(columns=topic_names)

plt.figure(figsize=(18, 10))
plt.style.use('seaborn-v0_8-whitegrid')  # 使用一个美观的绘图风格

plt.stackplot(yearly_avg_distribution.index, yearly_avg_distribution.T,
              labels=yearly_avg_distribution.columns, alpha=0.8)

plt.title('Evolution of Game Review Focus Over Time', fontsize=20, pad=20)
plt.xlabel('Year', fontsize=14)
plt.ylabel('Proportion of Content (%)', fontsize=14)
plt.legend(title='Topics', loc='upper left', fontsize=12)
plt.xlim(yearly_avg_distribution.index.min(), yearly_avg_distribution.index.max())
plt.yticks(fontsize=12)
plt.xticks(fontsize=12)
plt.tight_layout()

output_filename = 'topic_proportion_evolution_over_time2.png'
plt.savefig(output_filename, dpi=300)

print(f"\nAnalysis complete! Chart saved to '{output_filename}'")
print("\n--- Script finished successfully! ---")

# --- 步骤 6: 可视化主题构成比例随时间的变化 ---
print("\n--- Step 6: Visualizing Thematic Changes Over Time ---")

# 1. 准备数据: 按年份和主题计算每个主题的评论数量
# 假设 df 已经包含 'year' 和 'topic' 列
yearly_distribution = df.groupby(['year', 'topic']).size().unstack(fill_value=0)

# 2. 将数量转换为百分比，以便进行归一化比较
yearly_percentage = yearly_distribution.divide(yearly_distribution.sum(axis=1), axis=0)

# 3. 绘制线形图
import matplotlib.pyplot as plt

plt.figure(figsize=(12, 8))

# 绘制每个主题的线性变化图
# 定义一个字典，将主题 ID 映射到对应的维度名称
topic_names_map = {
    0: 'Aesthetic',
    1: 'Technical',
    2: 'Playability',
    3: 'Design&Genre',
    4: 'Narrative'
}

for topic_id in yearly_percentage.columns:
    # 确保 topic_id 是整数，以便于字典查找
    topic_id_int = int(topic_id)
    # 使用字典中的维度名称作为图例标签
    label_name = topic_names_map.get(topic_id_int, f'Topic {topic_id_int}')
    plt.plot(yearly_percentage.index, yearly_percentage[topic_id], label=label_name)

# 设置图表标题和坐标轴标签
plt.title('Percentage of Each Topic Over Time', fontsize=16)
plt.xlabel('Year', fontsize=12)
plt.ylabel('Percentage of Reviews', fontsize=12)
# 更新图例标题以匹配新的标签
plt.legend(title='Dimension')
plt.grid(True, linestyle='--', alpha=0.6)

# 设置 x 轴刻度，使其只显示整数年份
plt.xticks(yearly_percentage.index)

# 设置 y 轴范围
plt.ylim(0, 0.4)

# 保存图形到文件
plt.savefig('topic_trend.png')
print("Time-series plot saved as 'topic_trend.png'")

# 显示图表
plt.show()


