# asr_whisper.py
import whisper
import os

def load_whisper(model_name="small"):
    """
    Load whisper model. small or base are good trade-offs.
    """
    print(f"Loading Whisper model '{model_name}' (this may take a moment)...")
    model = whisper.load_model(model_name)
    return model

def transcribe_audio_whisper(model, audio_path, task="transcribe", language=None):
    """
    task: "transcribe" (same-language text) or "translate" (to English)
    language: e.g., "hi" for Hindi if you want to force it (optional)
    """
    options = {}
    if language:
        options["language"] = language
    # whisper automatically uses ffmpeg to load the audio
    print(f"Running whisper {task} on {audio_path} ...")
    res = model.transcribe(audio_path, task=task, **options)
    # res contains 'text' (and segments if requested)
    return res.get("text", "").strip()
