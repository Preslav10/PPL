import cv2
import numpy as np
import os
from insightface.app import FaceAnalysis
from sklearn.metrics.pairwise import cosine_similarity

# === Настройки ===
DATASET_PATH = "dataset"
THRESHOLD = 0.5

# === Функция за директории ===
def ensure_directory(path):
    try:
        os.makedirs(path, exist_ok=True)
    except Exception as e:
        print(f"Грешка при създаване на директория: {e}")

# === Зареждане на модел (CPU) ===
app = FaceAnalysis(providers=['CPUExecutionProvider'])
app.prepare(ctx_id=0)

# === База (в паметта) ===
database = {}

# === Зареждане на dataset ===
def load_dataset():
    global database
    database = {}

    print("Зареждане на dataset...")

    ensure_directory(DATASET_PATH)

    for person_name in os.listdir(DATASET_PATH):
        person_path = os.path.join(DATASET_PATH, person_name)

        if not os.path.isdir(person_path):
            continue

        database[person_name] = []

        for file in os.listdir(person_path):
            img_path = os.path.join(person_path, file)
            img = cv2.imread(img_path)

            if img is None:
                continue

            faces = app.get(img)

            if len(faces) > 0:
                embedding = faces[0].embedding
                database[person_name].append(embedding)

    print("Dataset зареден!")

# === Разпознаване ===
def recognize(face_embedding):
    best_match = None
    best_score = 0

    for name, embeddings in database.items():
        for emb in embeddings:
            score = cosine_similarity([face_embedding], [emb])[0][0]

            if score > best_score:
                best_score = score
                best_match = name

    if best_score > THRESHOLD:
        return best_match

    return None

# === Добавяне на нов човек ===
def add_new_person(frame, face_bbox):
    name = input("Ново лице! Въведи име: ")

    person_path = os.path.join(DATASET_PATH, name)
    ensure_directory(person_path)

    count = len(os.listdir(person_path))

    x1, y1, x2, y2 = face_bbox
    face_img = frame[y1:y2, x1:x2]

    img_path = os.path.join(person_path, f"{count+1}.jpg")
    cv2.imwrite(img_path, face_img)

    print(f"Записана снимка: {img_path}")

# === Старт ===
ensure_directory(DATASET_PATH)
load_dataset()

cap = cv2.VideoCapture(0)

print("Натисни 'q' за изход | 's' за запис на нов човек")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    faces = app.get(frame)

    for face in faces:
        bbox = face.bbox.astype(int)
        embedding = face.embedding

        name = recognize(embedding)

        if name is None:
            name = "Unknown"

        # Рисуване
        cv2.rectangle(frame, (bbox[0], bbox[1]), (bbox[2], bbox[3]), (0,255,0), 2)
        cv2.putText(frame, name, (bbox[0], bbox[1]-10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0,255,0), 2)

        # Ако е непознат → натисни S за запис
        if name == "Unknown":
            key = cv2.waitKey(1)

            if key == ord('s'):
                add_new_person(frame, bbox)

                # Презареждане на dataset
                load_dataset()

    cv2.imshow("Frame", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()