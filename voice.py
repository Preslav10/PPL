import sounddevice as sd
import soundfile as sf
import tempfile
import os
import requests
import uuid
import threading
import numpy as np
import cv2
import webrtcvad
import time
import json

from faster_whisper import WhisperModel
from sentence_transformers import SentenceTransformer
import chromadb
from TTS.api import TTS

# ================= CONFIG =================
SAMPLE_RATE = 16000
OLLAMA_MODEL = "llama3"
MAX_HISTORY = 6
MAX_MEMORY = 500
MEMORY_FILE = "long_term_memory.json"

# ================= TTS =================
print("🔊 Зареждам TTS модел...")
tts = TTS(model_name="tts_models/multilingual/multi-dataset/xtts_v2")

# ================= ЛИЧНОСТ =================
CHARACTER_PROMPT = """
Ти си Алекс – интелигентен, закачлив асистент.

Характер:
- говориш естествено като човек
- лек сарказъм 😏
- винаги полезен

Правила:
- винаги на български
- не казвай че си AI
"""

# ================= ДИАЛОГ =================
conversation_history = []

def update_history(user, bot):
    conversation_history.append(f"Потребител: {user}")
    conversation_history.append(f"Алекс: {bot}")

    if len(conversation_history) > MAX_HISTORY:
        del conversation_history[:2]

# ================= LONG TERM MEMORY =================
def load_long_memory():
    if not os.path.exists(MEMORY_FILE):
        return {}
    with open(MEMORY_FILE, "r", encoding="utf-8") as f:
        return json.load(f)

def save_long_memory(data):
    with open(MEMORY_FILE, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)

def extract_facts(text):
    facts = {}
    t = text.lower()

    if "казвам се" in t:
        facts["име"] = text.split("казвам се")[-1].strip()

    if "работя като" in t:
        facts["работа"] = text.split("работя като")[-1].strip()

    if "харесвам" in t:
        facts["интереси"] = text.split("харесвам")[-1].strip()

    return facts

def update_long_memory(user_text):
    memory = load_long_memory()
    facts = extract_facts(user_text)

    if facts:
        memory.update(facts)
        save_long_memory(memory)

def format_long_memory():
    memory = load_long_memory()
    if not memory:
        return ""
    return "\n".join([f"{k}: {v}" for k, v in memory.items()])

# ================= EMBEDDINGS =================
embedding_model = SentenceTransformer("all-MiniLM-L6-v2")

chroma = chromadb.Client()
collection = chroma.get_or_create_collection(name="rag_memory")

def embed(text):
    return embedding_model.encode(text).tolist()

def is_important(text):
    keywords = ["казвам се", "харесвам", "работя", "искам", "план"]
    return any(k in text.lower() for k in keywords)

def save_memory(text):
    try:
        existing = collection.get()

        if len(existing["ids"]) >= MAX_MEMORY:
            collection.delete(ids=[existing["ids"][0]])

        collection.add(
            documents=[text],
            embeddings=[embed(text)],
            ids=[str(uuid.uuid4())]
        )
    except Exception as e:
        print("⚠️ Memory error:", e)

def search_memory(query):
    try:
        results = collection.query(
            query_embeddings=[embed(query)],
            n_results=5
        )

        docs = results.get("documents", [[]])[0]

        if not docs:
            return ""

        filtered = [d for d in docs if len(d) > 20]
        return "\n".join(filtered[:3])
    except:
        return ""

# ================= ЕМОЦИИ =================
def detect_emotion(text):
    text = text.lower()
    if any(w in text for w in ["ядосан", "бесен"]):
        return "angry"
    if any(w in text for w in ["тъжен", "сам"]):
        return "sad"
    if any(w in text for w in ["яко", "супер", "хаха"]):
        return "happy"
    return "neutral"

# ================= STT =================
stt_model = WhisperModel("base")

def speech_to_text(path):
    segments, _ = stt_model.transcribe(path)
    return " ".join([s.text for s in segments]).strip()

# ================= VAD =================
vad = webrtcvad.Vad(2)

def record_until_silence():
    print("🎤 Слушам...")

    frame_ms = 30
    frame_size = int(SAMPLE_RATE * frame_ms / 1000)

    stream = sd.InputStream(samplerate=SAMPLE_RATE, channels=1, dtype="int16")
    stream.start()

    frames = []
    silence = 0

    while True:
        frame, _ = stream.read(frame_size)
        is_speech = vad.is_speech(frame.tobytes(), SAMPLE_RATE)

        if is_speech:
            frames.append(frame)
            silence = 0
        else:
            silence += 1
            if silence > 20:
                break

    stream.stop()

    if len(frames) == 0:
        return None

    audio = np.concatenate(frames, axis=0)

    tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".wav")
    sf.write(tmp.name, audio, SAMPLE_RATE)

    return tmp.name

# ================= TTS =================
def speak(text):
    try:
        print("🔊 Алекс говори...")
        output_path = "output.wav"

        tts.tts_to_file(
            text=text,
            file_path=output_path,
            language="bg"
        )

        os.system(f"start {output_path}")

    except Exception as e:
        print("⚠️ TTS error:", e)

# ================= SAFE OLLAMA =================
def safe_ollama_request(payload, retries=3):
    for attempt in range(retries):
        try:
            res = requests.post(
                "http://localhost:11434/api/generate",
                json=payload,
                timeout=60
            )
            res.raise_for_status()
            return res.json()
        except Exception as e:
            print(f"⚠️ Грешка (опит {attempt+1}):", e)
            time.sleep(2)

    return {"response": "Имам технически проблем... дай ми секунда 😅"}

# ================= RESPONSE =================
def get_response(user_text):
    emotion = detect_emotion(user_text)

    history_context = "\n".join(conversation_history)
    memory_context = search_memory(user_text)
    long_memory = format_long_memory()

    prompt = f"""
{CHARACTER_PROMPT}

🧠 ДЪЛГОСРОЧНА ПАМЕТ:
{long_memory}

📚 КРАТКА ПАМЕТ:
{memory_context}

🧠 ДИАЛОГ:
{history_context}

💬 ЕМОЦИЯ: {emotion}

💬 ПОТРЕБИТЕЛ:
{user_text}

Отговор:
"""

    res = safe_ollama_request({
        "model": OLLAMA_MODEL,
        "prompt": prompt,
        "stream": False
    })

    answer = res.get("response", "").strip()

    update_history(user_text, answer)
    update_long_memory(user_text)

    if is_important(user_text):
        save_memory(user_text)

    if is_important(answer):
        save_memory(answer)

    return answer

# ================= CAMERA =================
def camera_loop():
    cap = cv2.VideoCapture(0)

    face = cv2.CascadeClassifier(
        cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    )

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face.detectMultiScale(gray, 1.3, 5)

        for (x, y, w, h) in faces:
            cv2.rectangle(frame, (x,y), (x+w,y+h), (0,255,0), 2)

        cv2.imshow("👁️ Алекс вижда", frame)

        if cv2.waitKey(1) & 0xFF == 27:
            break

    cap.release()
    cv2.destroyAllWindows()

# ================= MAIN =================
def main():
    print("=== 🤖 Алекс AI (FULL VERSION) ===")

    threading.Thread(target=camera_loop, daemon=True).start()

    while True:
        audio = record_until_silence()

        if not audio:
            continue

        text = speech_to_text(audio)
        os.remove(audio)

        if not text:
            continue

        print("👤:", text)

        response = get_response(text)

        print("🤖:", response)

        speak(response)

# ================= RUN =================
if __name__ == "__main__":
    main()