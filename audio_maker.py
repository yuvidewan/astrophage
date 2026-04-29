from gtts import gTTS
from pydub import AudioSegment
import os
import json
import re

# create folder
os.makedirs("hindi_audio", exist_ok=True)

words = [
    "नमस्ते", "कैसे हो", "धन्यवाद", "मेरा नाम", "आप कैसे हैं",
    "हाँ", "नहीं", "ठीक है", "शुभ प्रभात", "शुभ रात्रि",
    "पानी", "खाना", "चलो", "रुको", "कहाँ जा रहे हो",
    "मदद करो", "समझ गया", "फिर मिलेंगे", "ध्यान रखना",
    "कितना समय हुआ", "क्या कर रहे हो", "बहुत अच्छा",
    "मुझे नहीं पता", "कोई बात नहीं", "जल्दी आओ"
]

files = [f for f in os.listdir("hindi_audio") if f.startswith("sample_") and f.endswith(".wav")]
next_num = max([int(re.search(r"\d+", f).group()) for f in files], default=-1) + 1

# mapping = {}
if os.path.exists("hindi_audio/mapping.json"):
    with open("hindi_audio/mapping.json", "r", encoding="utf-8") as f:
        mapping = json.load(f)
else:
    mapping = {}

for i, word in enumerate(words, start=next_num):
    mp3_file = f"hindi_audio/temp_{i}.mp3"
    wav_file = f"hindi_audio/sample_{i}.wav"
    
    # generate mp3
    tts = gTTS(text=word, lang='hi')
    tts.save(mp3_file)
    
    # convert to wav
    sound = AudioSegment.from_mp3(mp3_file)
    sound.export(wav_file, format="wav")
    
    # delete temp mp3
    os.remove(mp3_file)
    
    # store mapping
    mapping[f"sample_{i}.wav"] = word

    print(f"Saved: {wav_file}")

# save mapping file
with open("hindi_audio/mapping.json", "w", encoding="utf-8") as f:
    json.dump(mapping, f, ensure_ascii=False, indent=2)

print("All done!")
