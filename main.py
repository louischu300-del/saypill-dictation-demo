"""saypill demo — on-device macOS dictation: hotkey -> record -> local transcribe -> paste."""
import sys, wave, tempfile, threading
import numpy as np
try:
    import sounddevice as sd
    from faster_whisper import WhisperModel
    import pyperclip, keyboard
except ImportError:
    sys.exit("pip install sounddevice numpy faster-whisper pyperclip keyboard")

RATE = 16000
# 模型下载一次后全程离线运行，音频不会离开本机
MODEL = WhisperModel("base.en", device="cpu", compute_type="int8")

def record_until_enter():
    frames = []
    def cb(indata, n, t, status):
        frames.append(indata.copy())
    with sd.InputStream(samplerate=RATE, channels=1, dtype="float32", callback=cb):
        input("🎙  Recording... press Enter to stop\n")
    return np.concatenate(frames).flatten()

def transcribe(audio):
    tmp = tempfile.NamedTemporaryFile(suffix=".wav", delete=False).name
    with wave.open(tmp, "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(RATE)
        w.writeframes((audio * 32767).astype("int16").tobytes())
    segments, _ = MODEL.transcribe(tmp, language="en")
    return " ".join(s.text.strip() for s in segments)

def run_once():
    audio = record_until_enter()
    text = transcribe(audio).strip()
    if text:
        pyperclip.copy(text)
        print(f"\n📋 Copied to clipboard: {text}\n")

def main():
    print("saypill demo — hotkey: Ctrl+Shift+Space")
    keyboard.add_hotkey("ctrl+shift+space", lambda: threading.Thread(target=run_once).start())
    keyboard.wait()

if __name__ == "__main__":
    run_once() if "--once" in sys.argv else main()
