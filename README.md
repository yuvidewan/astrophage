# Astrophage

Astrophage is a small Hindi speech-matching prototype. It stores short Hindi audio samples, extracts MFCC feature vectors from them, and uses FAISS to find the closest matching sample for recorded microphone input.

## Files

- `audio_maker.py` creates Hindi TTS samples and updates `hindi_audio/mapping.json`.
- `sound_process.py` rebuilds `embeddings.npy` from all WAV files in `hindi_audio/`.
- `add_data.py` records a new microphone sample, saves it as the next `sample_*.wav`, updates `mapping.json`, and appends its MFCC embedding.
- `main.py` records microphone input and predicts the closest stored Hindi phrase.
- `hindi_audio/mapping.json` maps sample filenames to text.
- `embeddings.npy` stores the FAISS-ready MFCC vectors.

## Setup

```bash
pip install -r requirements.txt
```

Run commands from the `astrophage` directory.

## Usage

Create or extend TTS samples:

```bash
python audio_maker.py
```

Rebuild all embeddings after changing audio files:

```bash
python sound_process.py
```

Add a new spoken sample from the microphone:

```bash
python add_data.py
```

Predict from microphone input:

```bash
python main.py
```

## Notes

All audio is normalized before MFCC extraction so loudness differences matter less. The same MFCC logic should stay consistent across `sound_process.py`, `add_data.py`, and `main.py`.

