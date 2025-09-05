import pandas as pd
from datasets import Dataset
from transformers import (
    BertTokenizerFast,
    BertForSequenceClassification,
    Trainer,
    TrainingArguments
)

# Debug: Check module source
print("TrainingArguments loaded from:", TrainingArguments.__module__)
assert TrainingArguments.__module__.startswith("transformers"), "❌ Wrong TrainingArguments source!"

# Step 1: Load labeled data
data_path = "C:/Users/23518/PycharmProjects/pythonProject/game_review_classifier/data/data/to_annotate_batch_1.csv"
df = pd.read_csv(data_path, encoding="gbk")

# Step 2: Convert to HuggingFace Dataset
dataset = Dataset.from_pandas(df)

# Step 3: Load tokenizer and model
model_name = "bert-base-uncased"
tokenizer = BertTokenizerFast.from_pretrained(model_name)
model = BertForSequenceClassification.from_pretrained(model_name, num_labels=2)

# Step 4: Tokenize
def tokenize_function(example):
    return tokenizer(example["text"], padding="max_length", truncation=True, max_length=256)

tokenized_dataset = dataset.map(tokenize_function, batched=True)
tokenized_dataset.set_format("torch", columns=["input_ids", "attention_mask", "label"])

# Step 5: TrainingArguments
training_args = TrainingArguments(
    output_dir="./results",
    num_train_epochs=3,
    per_device_train_batch_size=8,
    per_device_eval_batch_size=8,
    save_steps=500,          # 每 500 步保存模型
    logging_steps=100,       # 每 100 步记录日志
    eval_steps=500,          # 每 500 步评估
)


# Step 6: Trainer
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=tokenized_dataset,
    tokenizer=tokenizer,
)

# Step 7: Train
trainer.train()
# Save tokenizer explicitly
tokenizer.save_pretrained("./results")
model.save_pretrained("./results")





