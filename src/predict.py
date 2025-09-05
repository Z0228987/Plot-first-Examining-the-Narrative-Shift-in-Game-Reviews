import os
import torch
from transformers import BertTokenizerFast, BertForSequenceClassification
from tqdm import tqdm

# --------------------- 路径设置 ---------------------
model_path = r"C:\Users\23518\PycharmProjects\pythonProject\game_review_classifier\src\results"
input_folder = r"C:\Users\23518\PycharmProjects\pythonProject\cgw_txt_crawled"
output_folder = r"C:\Users\23518\PycharmProjects\pythonProject\game_review_classifier\filtered_reviews"

# --------------------- 初始化 ---------------------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
tokenizer = BertTokenizerFast.from_pretrained(model_path)
model = BertForSequenceClassification.from_pretrained(model_path).to(device)
model.eval()

# --------------------- 创建输出文件夹 ---------------------
os.makedirs(output_folder, exist_ok=True)

# --------------------- 处理每个文件 ---------------------
for filename in tqdm(os.listdir(input_folder)):
    if not filename.endswith(".txt"):
        continue

    input_path = os.path.join(input_folder, filename)
    output_path = os.path.join(output_folder, filename)

    with open(input_path, "r", encoding="utf-8") as f:
        text = f.read()

    # 你可以根据需要用 "\n\n", "." 或其他规则分段
    paragraphs = [p.strip() for p in text.split("\n\n") if len(p.strip()) > 10]

    predictions = []
    for paragraph in paragraphs:
        inputs = tokenizer(paragraph, return_tensors="pt", truncation=True, padding=True, max_length=512)
        inputs = {k: v.to(device) for k, v in inputs.items()}

        with torch.no_grad():
            outputs = model(**inputs)
            probs = torch.softmax(outputs.logits, dim=1)
            pred = torch.argmax(probs, dim=1).item()
            confidence = probs[0][1].item()  # 类别1：游戏评论

        # 你可以根据需要设置阈值，比如 >0.8
        if pred == 1 and confidence > 0.8:
            predictions.append(paragraph)

    # 保存预测的评论段落
    if predictions:
        with open(output_path, "w", encoding="utf-8") as out_f:
            for p in predictions:
                out_f.write(p + "\n\n")


