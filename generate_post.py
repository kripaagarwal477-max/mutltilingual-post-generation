# generate_post.py
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
import torch

class LinkedInGenerator:
    def __init__(self, model_name="google/flan-t5-small", device=None):
        self.device = device if device else ("cuda" if torch.cuda.is_available() else "cpu")
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForSeq2SeqLM.from_pretrained(model_name).to(self.device)

    def generate(self, idea_text, max_length=120):
        prompt = (
            "Write a professional LinkedIn post from the following idea. "
            "Keep it concise (2-4 lines), include 1-3 relevant hashtags and one call-to-action.\n\n"
            f"Idea: {idea_text}\n\nPost:"
        )
        inputs = self.tokenizer(prompt, return_tensors="pt", truncation=True).to(self.device)
        outputs = self.model.generate(
            **inputs,
            max_length=max_length,
            do_sample=True,
            top_p=0.95,
            temperature=0.8,
            num_return_sequences=1
        )
        post = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
        return post
