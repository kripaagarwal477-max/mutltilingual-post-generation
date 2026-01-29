# audio_record.py
import sounddevice as sd
import soundfile as sf

def record_audio(filename="recorded.wav", duration=10, fs=16000):
    """
    Record audio from default microphone and save to filename.
    duration: seconds (set 3-7 for a short phrase)
    fs: sampling rate (Whisper works fine with 16k or 16k+)
    """
    print(f"Recording for {duration} seconds... Speak now.")
    audio = sd.rec(int(duration * fs), samplerate=fs, channels=1, dtype='float32')
    sd.wait()
    sf.write(filename, audio, fs)
    print(f"Saved recording to {filename}")
    return filename
