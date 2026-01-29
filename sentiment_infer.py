# sentiment_infer.py
from transformers import AutoTokenizer, AutoModelForSequenceClassification
import torch
import numpy as np

MODEL_DIR = "models/sentiment_model"
id2label = {0:"positive", 1:"negative", 2:"feedback"}

class SentimentClassifier:
    def __init__(self, model_dir=MODEL_DIR, device=None):
        self.device = device if device else ("cuda" if torch.cuda.is_available() else "cpu")
        self.tokenizer = AutoTokenizer.from_pretrained(model_dir)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_dir).to(self.device)

    def predict(self, texts):
        if isinstance(texts, str):
            texts = [texts]
        enc = self.tokenizer(texts, return_tensors="pt", padding=True, truncation=True, max_length=128).to(self.device)
        with torch.no_grad():
            logits = self.model(**enc).logits.cpu().numpy()
        probs = torch.softmax(torch.tensor(logits), dim=1).numpy()
        preds = np.argmax(logits, axis=1)
        return [{"text":t, "label": id2label[int(preds[i])], "probs": probs[i].tolist()} for i,t in enumerate(texts)]
