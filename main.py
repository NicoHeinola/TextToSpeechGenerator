import torch
from TTS.api import TTS

# Device
device = "cuda" if torch.cuda.is_available() else "cpu"

# OPTIONAL: list models once
print(TTS().list_models())

tts = TTS(
    model_name="tts_models/en/ljspeech/fast_pitch",
    vocoder_path="vocoder_models/en/ljspeech/hifigan_v2",
    progress_bar=False,
)

with open("text.txt", "r", encoding="utf-8") as f:
    text = f.read()

# Generate wav in memory
wav = tts.tts(text)

# Or directly to file
tts.tts_to_file(text=text, file_path="output.wav")
