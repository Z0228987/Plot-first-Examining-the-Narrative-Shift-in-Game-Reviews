import os
import pandas as pd
import re

input_folder = r"C:/Users/23518/PycharmProjects/pythonProject/comments_output"
output_path = "data/all_paragraphs.csv"
sample_path = "data/to_annotate_batch_1.csv"
min_paragraph_length = 200  # 你说的段落长度
max_paragraph_length = 1000
sample_size = 500

def split_into_sentences(text):
    # 使用正则拆句，保留标点符号
    sentence_endings = re.compile(r'(?<=[.!?]) +')
    sentences = sentence_endings.split(text)
    return [s.strip() for s in sentences if s.strip()]

def merge_sentences_to_paragraphs(sentences, min_len=200, max_len=1000):
    paragraphs = []
    buffer = ""

    for sentence in sentences:
        if buffer:
            new_buffer = buffer + " " + sentence
        else:
            new_buffer = sentence

        if len(new_buffer) >= min_len:
            paragraphs.append(new_buffer.strip())
            buffer = ""
        else:
            buffer = new_buffer

    # 如果最后还有内容，放入段落
    if buffer:
        paragraphs.append(buffer.strip())

    # 如果段落超长，切分一下
    final_paragraphs = []
    for p in paragraphs:
        if len(p) > max_len:
            # 按句号断开为更小段
            smaller_sentences = split_into_sentences(p)
            temp = ""
            for s in smaller_sentences:
                if len(temp) + len(s) + 1 < max_len:
                    temp += " " + s if temp else s
                else:
                    final_paragraphs.append(temp.strip())
                    temp = s
            if temp:
                final_paragraphs.append(temp.strip())
        else:
            final_paragraphs.append(p)
    return final_paragraphs

rows = []
for filename in os.listdir(input_folder):
    if filename.endswith(".txt"):
        with open(os.path.join(input_folder, filename), "r", encoding="utf-8", errors="ignore") as f:
            text = f.read()
            # 先把换行全替换为空格，拼成一段连续文本
            text = text.replace("\n", " ")
            sentences = split_into_sentences(text)
            paragraphs = merge_sentences_to_paragraphs(sentences, min_paragraph_length, max_paragraph_length)
            for p in paragraphs:
                rows.append({
                    "file": filename,
                    "text": p
                })

os.makedirs("data", exist_ok=True)
df_all = pd.DataFrame(rows)
df_all.to_csv(output_path, index=False, encoding="utf-8-sig")
print(f"✅ Saved {len(df_all)} paragraphs to: {output_path}")

df_sample = df_all.sample(n=min(sample_size, len(df_all)), random_state=42).reset_index(drop=True)
df_sample.to_csv(sample_path, index=False, encoding="utf-8-sig")
print(f"✅ Saved sample of {len(df_sample)} paragraphs to: {sample_path}")




