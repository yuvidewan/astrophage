import numpy as np
import faiss
import librosa
import json
import sounddevice as sd
import os
import re

samples = np.load("embeddings.npy").astype("float32") 
# for i in samples:
#     print(i)
#     print("\n")

d = samples.shape[1] # dimension = 13

index = faiss.IndexFlatL2(d) # L2 is euclidean distance
index.add(samples)
sample_files = [f for f in os.listdir("hindi_audio") if f.startswith("sample_") and f.endswith(".wav")]
sample_files.sort(key=lambda x: int(re.search(r'\d+', x).group()))


# # ---- LOAD NEW AUDIO ----
# y, sr = librosa.load("test.wav", sr=None)
# ---- RECORD NEW AUDIO ----
DURATION = 3
SAMPLE_RATE = 24000

print("Recording...")
recording = sd.rec(
    int(DURATION * SAMPLE_RATE),
    samplerate=SAMPLE_RATE,
    channels=1,
    dtype="float32"
)
sd.wait()
print("Recording done.")

y = recording.squeeze()
y = librosa.util.normalize(y)
sr = SAMPLE_RATE


# ---- CREATE QUERY VECTOR ----
#query = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13).mean(axis=1)
query = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13)
# query = (query - query.mean(axis=1, keepdims=True)) / (query.std(axis=1, keepdims=True) + 1e-8)
query = query.mean(axis=1)


# convert to correct shape/type
query = np.array(query).astype("float32").reshape(1, -1)

# ---- SEARCH ----
D, I = index.search(query, k=1)

predicted_index = I[0][0]
# predicted_file = f"sample_{predicted_index}.wav"
predicted_file = sample_files[predicted_index]

with open("hindi_audio/mapping.json", "r", encoding="utf-8") as f:
    mapping = json.load(f)

predicted_text = mapping[predicted_file]

print("Match index:", predicted_index)
print("Predicted file:", predicted_file)
print("Predicted text:", predicted_text)
print("Distance:", D[0][0])


