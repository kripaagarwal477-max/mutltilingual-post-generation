# sentiment_train.py
import os
import pandas as pd
from datasets import Dataset
import evaluate
from transformers import AutoTokenizer, AutoModelForSequenceClassification, TrainingArguments, Trainer
import numpy as np

MODEL_NAME = "distilbert-base-uncased"  # lightweight; replace with xlm-roberta-base for multilingual
OUTPUT_DIR = "models/sentiment_model"

label2id = {"positive": 0, "negative": 1, "feedback": 2}
id2label = {v:k for k,v in label2id.items()}

def load_csv_to_dataset(path):
    df = pd.read_csv(path)
    df = df.dropna(subset=["text","label"])
    df["label_id"] = df["label"].map(label2id)
    return Dataset.from_pandas(df[["text","label_id"]])

def preprocess(examples, tokenizer):
    return tokenizer(examples["text"], truncation=True, padding="max_length", max_length=128)

def compute_metrics(pred):
    metric = evaluate.load("accuracy")
    logits, labels = pred
    preds = np.argmax(logits, axis=-1)
    acc = metric.compute(predictions=preds, references=labels)
    return {"accuracy": acc["accuracy"]}

def train():
    train_ds = load_csv_to_dataset("data/comments_train.csv")
    val_ds = load_csv_to_dataset("data/comments_test.csv")

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    train_ds = train_ds.map(lambda x: preprocess(x, tokenizer), batched=True)
    val_ds = val_ds.map(lambda x: preprocess(x, tokenizer), batched=True)
    train_ds = train_ds.rename_column("label_id", "labels")
    val_ds = val_ds.rename_column("label_id", "labels")
    train_ds.set_format(type="torch", columns=["input_ids","attention_mask","labels"])
    val_ds.set_format(type="torch", columns=["input_ids","attention_mask","labels"])

    model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME, num_labels=3)
    training_args = TrainingArguments(
        output_dir=OUTPUT_DIR,
        num_train_epochs=3,
        per_device_train_batch_size=4,
        per_device_eval_batch_size=8,
        evaluation_strategy="epoch",
        save_strategy="epoch",
        logging_steps=10,
        load_best_model_at_end=True,
        metric_for_best_model="accuracy",
        greater_is_better=True
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        compute_metrics=compute_metrics
    )

    trainer.train()
    trainer.save_model(OUTPUT_DIR)
    tokenizer.save_pretrained(OUTPUT_DIR)
    print(f"Model saved to {OUTPUT_DIR}")

if __name__ == "__main__":
    train()
