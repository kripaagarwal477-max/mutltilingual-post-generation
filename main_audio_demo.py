# main_audio_demo.py
from audio_record import record_audio
from asr_whisper import load_whisper, transcribe_audio_whisper
from generate_post import LinkedInGenerator
from sentiment_infer import SentimentClassifier
import os
import pandas as pd

def main():
    # 1) Record audio
    audio_file = record_audio(filename="demo.wav", duration=15, fs=16000)  # adjust duration
    
    # 2) Load whisper and translate to English
    model = load_whisper("small")  # change to "base" or "medium" if you have the GPU/time
    # use task="translate" so Whisper outputs English directly
    english_text = transcribe_audio_whisper(model, audio_file, task="translate", language=None)
    print("\n[ASR -> English Translation]:")
    print(english_text)
    
    # 3) Generate LinkedIn post from English text
    # print("\n[Generating LinkedIn-style post...]")
    # gen = LinkedInGenerator()
    # post = gen.generate(english_text)
    # print("\n=== Generated Post ===\n")
    # print(post)
    # print("\n======================\n")
    
    # 4) Sentiment demo: load comments from data/comments_test.csv (if model exists)
    # if os.path.exists("models/sentiment_model"):
    #     clf = SentimentClassifier()
    #     comments_df = pd.read_csv("data/comments_test.csv")
    #     print("[Sentiment Analysis on sample comments:]")
    #     res = clf.predict(comments_df["text"].tolist())
    #     for r in res:
    #         print(f"- {r['text']}\n  -> {r['label']} (probs: {r['probs']})\n")
    # else:
    #     print("Sentiment model not found. Run sentiment_train.py to create 'models/sentiment_model' or use prebuilt pipeline for demo.")

if __name__ == "__main__":
    main()
