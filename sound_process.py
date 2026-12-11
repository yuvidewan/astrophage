import librosa
import soundfile as sf
import os
import re
import numpy as np


def sort_samples():
    dir = "hindi_audio/"
    data = [f for f in os.listdir(dir) if f.endswith(".wav")]
    data.sort(key=lambda x: int(re.search(r'\d+', x).group()))
    # print(data)
    return data

sorted_samples = sort_samples()


def merge_sample(sorted_samples):
    samples = []
    for sample in sorted_samples:
        y, sr = librosa.load(f"hindi_audio/{sample}", sr=None)
        y, _ = librosa.effects.trim(y, top_db=30)
        y = librosa.util.normalize(y)

        mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13)
        mfcc = mfcc[1:]
        # mfcc = (mfcc - mfcc.mean(axis=1,keepdims=True)) / (mfcc.std(axis=1,keepdims=True)+ 1e-8)
        features = np.concatenate([mfcc.mean(axis=1), mfcc.std(axis=1)])
        samples.append(features)

    return samples
    
embedded_data = merge_sample(sorted_samples)

embedded_data = np.array(embedded_data).astype("float32")
np.save("embeddings.npy",embedded_data)
