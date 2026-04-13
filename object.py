# ================= IMPORTS =================
import cv2
import torch
import numpy as np
import time
import threading
import queue
import logging
from PIL import Image
from ultralytics import YOLO
from transformers import CLIPProcessor, CLIPModel, BlipProcessor, BlipForConditionalGeneration
from deep_sort_realtime.deepsort_tracker import DeepSort

# ================= CONFIG =================
class Config:
    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
    RESIZE = 480
    SIM_THRESHOLD = 0.85
    CAPTION_COOLDOWN = 3
    FRAME_SKIP = 2
    MAX_MEMORY = 200
    DETECTION_CONF = 0.5
    EMBEDDING_SKIP = 4
    MAX_QUEUE = 5

# ================= LOGGING =================
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("AI_VISION")

# ================= MODELS =================
def load_models():
    clip_model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32").to(Config.DEVICE)
    clip_proc = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")

    blip_model = BlipForConditionalGeneration.from_pretrained(
        "Salesforce/blip-image-captioning-base"
    ).to(Config.DEVICE)
    blip_proc = BlipProcessor.from_pretrained("Salesforce/blip-image-captioning-base")

    yolo = YOLO("yolov8n.pt")

    clip_model.eval()
    blip_model.eval()

    if Config.DEVICE == "cuda":
        clip_model.half()
        blip_model.half()

    return clip_model, clip_proc, blip_model, blip_proc, yolo

clip_model, clip_proc, blip_model, blip_proc, yolo = load_models()
class_names = yolo.model.names

# ================= TRACKER =================
tracker = DeepSort(max_age=30)

# ================= MEMORY + LOCK =================
track_memory = {}
caption_results = {}
lock = threading.Lock()

# ================= CAPTION THREAD =================
caption_queue = queue.Queue()

def caption_worker():
    while True:
        item = caption_queue.get()
        if item is None:
            break

        track_id, image = item

        try:
            img = Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
            inputs = blip_proc(images=img, return_tensors="pt").to(Config.DEVICE)

            with torch.no_grad():
                out = blip_model.generate(**inputs, max_length=20)

            caption = blip_proc.decode(out[0], skip_special_tokens=True)
        except Exception as e:
            logger.error(f"Caption error: {e}")
            caption = "unknown"

        with lock:
            caption_results[track_id] = caption

        caption_queue.task_done()

threading.Thread(target=caption_worker, daemon=True).start()

# ================= UTILS =================
def safe_crop(frame, x1, y1, x2, y2):
    h, w = frame.shape[:2]
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(w, x2), min(h, y2)
    if x2 <= x1 or y2 <= y1:
        return None
    return frame[y1:y2, x1:x2]


def batch_embeddings(images):
    pil_images = [Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB)) for img in images]
    inputs = clip_proc(images=pil_images, return_tensors="pt", padding=True).to(Config.DEVICE)

    with torch.no_grad():
        emb = clip_model.get_image_features(**inputs)
        emb = emb / emb.norm(p=2, dim=-1, keepdim=True)

    return emb.cpu().numpy()


def cosine_sim(a, b):
    return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))


def iou(boxA, boxB):
    xA = max(boxA[0], boxB[0])
    yA = max(boxA[1], boxB[1])
    xB = min(boxA[2], boxB[2])
    yB = min(boxA[3], boxB[3])

    interArea = max(0, xB - xA) * max(0, yB - yA)
    boxAArea = (boxA[2] - boxA[0]) * (boxA[3] - boxA[1])
    boxBArea = (boxB[2] - boxB[0]) * (boxB[3] - boxB[1])

    return interArea / float(boxAArea + boxBArea - interArea + 1e-6)

# ================= CORE FUNCTIONS =================
def detect(frame):
    results = yolo(frame, verbose=False, imgsz=480)[0]

    detections, crops, boxes = [], [], []

    for box in results.boxes:
        if box.conf[0] < Config.DETECTION_CONF:
            continue

        x1, y1, x2, y2 = map(int, box.xyxy[0])
        cls_id = int(box.cls[0])
        conf = float(box.conf[0])
        label_name = class_names[cls_id]

        crop = safe_crop(frame, x1, y1, x2, y2)
        if crop is None:
            continue

        detections.append(([x1, y1, x2 - x1, y2 - y1], conf, label_name))
        crops.append(crop)
        boxes.append((x1, y1, x2, y2))

    return detections, crops, boxes


def process_tracks(tracks, boxes, crops, embeddings, current_time):
    active_ids = set()

    for track in tracks:
        if not track.is_confirmed():
            continue

        track_id = track.track_id
        active_ids.add(track_id)

        l, t, w_box, h_box = map(int, track.to_ltrb())
        tbox = (l, t, l + w_box, t + h_box)

        best_iou, best_idx = 0, -1

        for i, dbox in enumerate(boxes):
            score = iou(tbox, dbox)
            if score > best_iou:
                best_iou = score
                best_idx = i

        if best_idx == -1:
            continue

        emb = embeddings[best_idx]
        label = "Analyzing..."

        with lock:
            if emb is not None and track_id in track_memory:
                obj = track_memory[track_id]
                sim = cosine_sim(emb, obj['emb'])

                if sim > Config.SIM_THRESHOLD:
                    label = obj['label']
                    obj['emb'] = emb

        if label == "Analyzing...":
            if caption_queue.qsize() < Config.MAX_QUEUE:
                caption_queue.put((track_id, crops[best_idx]))

            with lock:
                if track_id in caption_results:
                    caption = caption_results.pop(track_id)

                    track_memory[track_id] = {
                        'emb': emb if emb is not None else np.zeros(512),
                        'label': caption,
                        'last_caption': current_time
                    }
                    label = caption

        yield track_id, tbox, label

    return active_ids

# ================= MAIN =================
def main():
    cap = cv2.VideoCapture(0)
    frame_count = 0
    fps, fps_time = 0, time.time()

    while True:
        try:
            ret, frame = cap.read()
            if not ret:
                continue

            frame_count += 1
            if frame_count % Config.FRAME_SKIP != 0:
                continue

            h, w = frame.shape[:2]
            scale = Config.RESIZE / max(h, w)
            frame_small = cv2.resize(frame, (int(w * scale), int(h * scale)))

            detections, crops, boxes = detect(frame_small)
            tracks = tracker.update_tracks(detections, frame=frame_small)

            if frame_count % Config.EMBEDDING_SKIP == 0 and crops:
                embeddings = batch_embeddings(crops)
            else:
                embeddings = [None] * len(crops)

            current_time = time.time()

            for track_id, tbox, label in process_tracks(tracks, boxes, crops, embeddings, current_time):
                cv2.rectangle(frame_small, (tbox[0], tbox[1]), (tbox[2], tbox[3]), (0, 255, 0), 2)
                cv2.putText(frame_small, f"{label} | ID {track_id}",
                            (tbox[0], tbox[1] - 5),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)

            # FPS
            new_fps = 1 / (time.time() - fps_time)
            fps = 0.9 * fps + 0.1 * new_fps if frame_count > 1 else new_fps
            fps_time = time.time()

            cv2.putText(frame_small, f"FPS: {int(fps)}", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

            cv2.imshow("AI Vision PRO V2", frame_small)

            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

        except Exception as e:
            logger.error(f"Main loop error: {e}")

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
