# app.py
from stt_simulate import transcribe_from_text_input, transcribe_from_audio_file
from translate import TranslatorHI2EN
from generate_post import LinkedInGenerator
from sentiment_infer import SentimentClassifier
import pandas as pd
import os

def demo_pipeline():
    # 1) STT (simulated)
    user_input = transcribe_from_text_input()  # returns string (possibly Hindi)
    print("\n[1] Raw input (as transcribed):")
    print(user_input)

    # 2) Translate to English
    print("\n[2] Translating (Hi -> En)...")
    tr = TranslatorHI2EN()
    english_text = tr.translate(user_input)
    print("Translated:", english_text)

    # 3) Generate LinkedIn post
    print("\n[3] Generating LinkedIn-style post...")
    gen = LinkedInGenerator()
    post = gen.generate(english_text)
    print("\n=== Generated Post ===")
    print(post)
    print("======================\n")

    # 4) Load sample comments and run sentiment classification
    print("[4] Sentiment classification of sample comments (data/comments_test.csv).")
    if not os.path.exists("models/sentiment_model"):
        print("No sentiment model found. Run sentiment_train.py first to create 'models/sentiment_model'.")
        return

    clf = SentimentClassifier()
    comments_df = pd.read_csv("data/comments_test.csv")
    results = clf.predict(comments_df["text"].tolist())
    for r in results:
        print(f"- {r['text']}\n  -> {r['label']} (probs: {r['probs']})\n")

if __name__ == "__main__":
    demo_pipeline()
