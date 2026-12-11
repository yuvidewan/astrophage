import os
import re
import json
import numpy as np
import sounddevice as sd
import soundfile as sf
import librosa

AUDIO_DIR = "hindi_audio"
MAPPING_PATH = os.path.join(AUDIO_DIR,"mapping.json")
EMBEDDINGS_PATH = "embeddings.npy"
SAMPLE_RATE = 24000
DURATION = 3 # seconds

def get_sample():
    files = [f for f in os.listdir(AUDIO_DIR) if f.startswith("sample_") and f.endswith(".wav")]
    if not files:
        return 0

    numbers = [
        int(re.search(r"\d+",f).group())
        for f in files
        if re.search(r"\d+",f)
    ]

    return max(numbers) + 1

def extract_mfcc(wav_path):
    y, sr = librosa.load(wav_path,sr=None)
    y, _ = librosa.effects.trim(y, top_db=30)
    y = librosa.util.normalize(y)
    mfcc = librosa.feature.mfcc(y=y,sr=sr,n_mfcc=13)
    mfcc = mfcc[1:]

    # mfcc = (mfcc - mfcc.mean(axis=1, keepdims=True)) / (mfcc.std(axis=1, keepdims=True) + 1e-8)
    features = np.concatenate([mfcc.mean(axis=1), mfcc.std(axis=1)])
    return np.array(features).astype("float32")

os.makedirs(AUDIO_DIR,exist_ok=True)

text = input("enter text :")

next_num = get_sample()
filename = f"sample_{next_num}.wav"
wav_path = os.path.join(AUDIO_DIR,filename)

print("Recording...")
recording = sd.rec(
    int(DURATION * SAMPLE_RATE),
    samplerate=SAMPLE_RATE,
    channels=1,
    dtype="float32"
)
sd.wait()

# UPDATE HINDI_AUDIO
sf.write(wav_path, recording, SAMPLE_RATE)
print(f"Saved audio: {wav_path}")

# UPDATE EMBEDDINGS
new_embedding = extract_mfcc(wav_path).reshape(1, -1)

if os.path.exists(EMBEDDINGS_PATH):
    embeddings = np.load(EMBEDDINGS_PATH).astype("float32")
    embeddings = np.vstack([embeddings, new_embedding])
else:
    embeddings = new_embedding

np.save(EMBEDDINGS_PATH, embeddings)

# UPDATE JSON
with open(MAPPING_PATH, "r", encoding="utf-8") as f:
    mapping = json.load(f)

mapping[filename] = text

with open(MAPPING_PATH, "w", encoding="utf-8") as f:
    json.dump(mapping, f, ensure_ascii=False, indent=2)

print("Updated mapping.json")
print("Updated embeddings.npy")
print(f"Added entry: {filename} -> {text}")
