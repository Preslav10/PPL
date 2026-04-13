import cv2
import numpy as np
import mediapipe as mp
import onnxruntime as ort
from huggingface_hub import hf_hub_download
from collections import deque

# ================= CONFIG =================

RESIZE = 480
BUFFER_SIZE = 20  # повече рамки за стабилност

EMOTIONS = ['angry', 'disgust', 'fear', 'happy', 'sad', 'surprise', 'neutral']

COLOR_MAP = {
    'angry': (0, 0, 255),
    'disgust': (0, 128, 0),
    'fear': (128, 0, 128),
    'happy': (0, 255, 255),
    'sad': (255, 0, 0),
    'surprise': (0, 165, 255),
    'neutral': (200, 200, 200)
}

# ================= MODEL =================

model_path = hf_hub_download(
    repo_id="dwest1507/emotion-detection-model",
    filename="emotion_classifier.onnx"
)

hf_hub_download(
    repo_id="dwest1507/emotion-detection-model",
    filename="emotion_classifier.onnx.data"
)

session = ort.InferenceSession(model_path)
input_name = session.get_inputs()[0].name

# ================= MEDIAPIPE =================

mp_face = mp.solutions.face_detection
face_detector = mp_face.FaceDetection(model_selection=0, min_detection_confidence=0.7)

mp_face_mesh = mp.solutions.face_mesh
face_mesh = mp_face_mesh.FaceMesh(static_image_mode=False, max_num_faces=1)

# ================= MEMORY =================

emotion_buffer = deque(maxlen=BUFFER_SIZE)
confidence_buffer = deque(maxlen=BUFFER_SIZE)

# За стабилен bbox
last_bbox = None
last_emotion = None
last_confidence = 0.0

# ================= QUALITY =================

def is_valid_face(face):
    if face is None or face.size == 0:
        return False
    h, w = face.shape[:2]
    if h < 50 or w < 50:
        return False
    gray = cv2.cvtColor(face, cv2.COLOR_BGR2GRAY)
    blur = cv2.Laplacian(gray, cv2.CV_64F).var()
    return blur > 40  # леко намален праг

# ================= PREPROCESS =================

def preprocess(face):
    face = cv2.resize(face, (224, 224))
    face = cv2.cvtColor(face, cv2.COLOR_BGR2RGB)
    # CLAHE за контраст
    lab = cv2.cvtColor(face, cv2.COLOR_RGB2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
    l = clahe.apply(l)
    lab = cv2.merge((l,a,b))
    face = cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)
    face = face.astype(np.float32) / 255.0
    face = np.transpose(face, (2, 0, 1))
    return np.expand_dims(face, axis=0)

# ================= ENSEMBLE =================

def predict_ensemble(face):
    sizes = [224, 260]
    probs = []
    for s in sizes:
        img = cv2.resize(face, (s, s))
        img = preprocess(img)
        p = session.run(None, {input_name: img})[0][0]
        probs.append(p)
    return np.mean(probs, axis=0)

# ================= ALIGN =================

def align_face(face, landmarks):
    h, w = face.shape[:2]
    left_eye = np.mean([(landmarks[i].x * w, landmarks[i].y * h) for i in [33, 133]], axis=0)
    right_eye = np.mean([(landmarks[i].x * w, landmarks[i].y * h) for i in [362, 263]], axis=0)
    dx = right_eye[0] - left_eye[0]
    dy = right_eye[1] - left_eye[1]
    angle = np.degrees(np.arctan2(dy, dx))
    center = (w // 2, h // 2)
    M = cv2.getRotationMatrix2D(center, angle, 1.0)
    return cv2.warpAffine(face, M, (w, h))

# ================= REGIONS =================

def extract_regions(face):
    h, w, _ = face.shape
    rgb = cv2.cvtColor(face, cv2.COLOR_BGR2RGB)
    results = face_mesh.process(rgb)
    if not results.multi_face_landmarks:
        return None, None, face
    landmarks = results.multi_face_landmarks[0].landmark
    face = align_face(face, landmarks)
    # Eyes
    eye_indices = [33, 133, 362, 263]
    eye_coords = np.array([(landmarks[i].x * w, landmarks[i].y * h) for i in eye_indices])
    x_min, y_min = eye_coords.min(axis=0).astype(int)
    x_max, y_max = eye_coords.max(axis=0).astype(int)
    eyes = face[y_min:y_max, x_min:x_max]
    # Mouth
    mouth_indices = [78, 308, 13, 14]
    mouth_coords = np.array([(landmarks[i].x * w, landmarks[i].y * h) for i in mouth_indices])
    x_min, y_min = mouth_coords.min(axis=0).astype(int)
    x_max, y_max = mouth_coords.max(axis=0).astype(int)
    mouth = face[y_min:y_max, x_min:x_max]
    return eyes, mouth, face

# ================= ATTENTION =================

def predict_attention(face):
    eyes, mouth, full = extract_regions(face)
    p_full = predict_ensemble(full)
    p_eyes = predict_ensemble(eyes) if eyes is not None and eyes.size > 0 else p_full
    p_mouth = predict_ensemble(mouth) if mouth is not None and mouth.size > 0 else p_full
    # Адаптивни тежести
    total_conf = np.array([np.max(p_full), np.max(p_mouth), np.max(p_eyes)])
    weights = total_conf / total_conf.sum()
    probs = weights[0]*p_full + weights[1]*p_mouth + weights[2]*p_eyes
    return probs

# ================= DYNAMIC THRESHOLD =================

def get_dynamic_threshold():
    if len(confidence_buffer) < 5:
        return 0.3
    avg_conf = np.mean(confidence_buffer)
    std_conf = np.std(confidence_buffer)
    threshold = avg_conf - 0.5 * std_conf
    threshold = max(0.25, min(threshold, 0.7))
    return threshold

def is_confident(probs):
    confidence = np.max(probs)
    confidence_buffer.append(confidence)
    threshold = get_dynamic_threshold()
    return confidence > threshold

# ================= SOFTMAX =================

def softmax(x, temperature=1.0):
    e_x = np.exp((x - np.max(x)) / temperature)
    return e_x / e_x.sum()

# ================= DRAW =================

def draw_box(frame, x1, y1, x2, y2, emotion, confidence):
    color = COLOR_MAP.get(emotion, (0, 255, 0))
    label = f"{emotion} ({confidence:.2f})"
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
    (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
    cv2.rectangle(frame, (x1, y1 - th - 10), (x1 + tw, y1), color, -1)
    cv2.putText(frame, label, (x1, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)

# ================= MAIN =================

def main():
    global last_bbox, last_emotion, last_confidence
    cap = cv2.VideoCapture(0)
    while True:
        ret, frame = cap.read()
        if not ret:
            continue
        h, w = frame.shape[:2]
        scale = RESIZE / max(h, w)
        frame_small = cv2.resize(frame, (int(w * scale), int(h * scale)))
        rgb = cv2.cvtColor(frame_small, cv2.COLOR_BGR2RGB)
        results = face_detector.process(rgb)
        if results.detections:
            detection = results.detections[0]  # само първо лице
            bbox = detection.location_data.relative_bounding_box
            x1 = int(bbox.xmin * frame_small.shape[1])
            y1 = int(bbox.ymin * frame_small.shape[0])
            w_box = int(bbox.width * frame_small.shape[1])
            h_box = int(bbox.height * frame_small.shape[0])
            pad = 20
            x1 = max(0, x1 - pad)
            y1 = max(0, y1 - pad)
            x2 = min(frame_small.shape[1], x1 + w_box + pad)
            y2 = min(frame_small.shape[0], y1 + h_box + pad)
            face = frame_small[y1:y2, x1:x2]
            if is_valid_face(face):
                probs = predict_attention(face)
                if is_confident(probs):
                    emotion_buffer.append(probs)
                    avg_probs = softmax(np.mean(emotion_buffer, axis=0), temperature=1.2)
                    idx = np.argmax(avg_probs)
                    emotion = EMOTIONS[idx]
                    confidence = avg_probs[idx]
                    # обновяваме само при промяна
                    if last_emotion != emotion or confidence > last_confidence:
                        last_emotion = emotion
                        last_confidence = confidence
                        last_bbox = (x1, y1, x2, y2)
        # Рисуваме стабилен bbox
        if last_bbox is not None:
            x1, y1, x2, y2 = last_bbox
            draw_box(frame_small, x1, y1, x2, y2, last_emotion, last_confidence)
        # DEBUG overlay
        threshold = get_dynamic_threshold()
        cv2.putText(frame_small, f"conf: {last_confidence:.2f} thr: {threshold:.2f}",
                    (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,255), 2)
        cv2.imshow("Emotion AI Stable Box", frame_small)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()