import os, base64, numpy as np, cv2, easyocr
from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS
from ultralytics import RTDETR

# ── Configuration ────────────────────────────────────────────────────────────
BASE_DIR   = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "..", "model", "best.pt")
CLIENT_DIR = os.path.join(BASE_DIR, "..", "client")
CONF_THRESH = 0.50
PORT        = 5001
BOX_COLOR   = (0, 180, 255)   # Orange néon (BGR)

# ── Init ─────────────────────────────────────────────────────────────────────
app = Flask(__name__, static_folder=CLIENT_DIR, static_url_path="")
CORS(app)

print("[RT-DETR] Chargement du modèle…")
model = RTDETR(MODEL_PATH)
print("[RT-DETR] Modèle prêt.")

print("[OCR]     Initialisation EasyOCR…")
reader = easyocr.Reader(["en"], gpu=False, verbose=False)
print("[OCR]     Prêt.")

# ── Utilitaires ───────────────────────────────────────────────────────────────
def to_base64(img: np.ndarray) -> str:
    _, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 92])
    return "data:image/jpeg;base64," + base64.b64encode(buf).decode()

def crop_plate(img: np.ndarray, box) -> np.ndarray | None:
    x1, y1, x2, y2 = [int(v) for v in box]
    h, w = img.shape[:2]
    pad = 8
    crop = img[max(0,y1-pad):min(h,y2+pad), max(0,x1-pad):min(w,x2+pad)]
    if crop.size == 0:
        return None
    crop = cv2.resize(crop, None, fx=2.5, fy=2.5, interpolation=cv2.INTER_CUBIC)
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    return cv2.equalizeHist(gray)

def read_plate(plate_img) -> str:
    if plate_img is None:
        return "Non lisible"
    res = reader.readtext(plate_img, detail=0,
                          allowlist="ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-")
    text = " ".join(res).strip().upper()
    return text or "Non lisible"

def draw_box(img: np.ndarray, box, label: str):
    x1, y1, x2, y2 = [int(v) for v in box]
    cv2.rectangle(img, (x1, y1), (x2, y2), BOX_COLOR, 3)
    cl = 18
    for (cx, cy), (dx, dy) in [
        ((x1,y1),(1,1)), ((x2,y1),(-1,1)),
        ((x1,y2),(1,-1)), ((x2,y2),(-1,-1))
    ]:
        cv2.line(img, (cx,cy), (cx+dx*cl, cy), BOX_COLOR, 4)
        cv2.line(img, (cx,cy), (cx, cy+dy*cl), BOX_COLOR, 4)
    font = cv2.FONT_HERSHEY_SIMPLEX
    (lw, lh), _ = cv2.getTextSize(label, font, 0.72, 2)
    ly = y1 - 10 if y1 > lh + 20 else y2 + lh + 10
    cv2.rectangle(img, (x1, ly-lh-8), (x1+lw+10, ly+4), BOX_COLOR, -1)
    cv2.putText(img, label, (x1+5, ly-2), font, 0.72, (0,0,0), 2)

# ── Routes ────────────────────────────────────────────────────────────────────
@app.route("/")
def index():
    return send_from_directory(CLIENT_DIR, "index.html")

@app.route("/detect", methods=["POST"])
def detect():
    if "image" not in request.files:
        return jsonify({"error": "Champ 'image' manquant."}), 400

    file = request.files["image"]
    img = cv2.imdecode(np.frombuffer(file.read(), np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        return jsonify({"error": "Image illisible."}), 400

    annotated  = img.copy()
    results    = model(img, conf=CONF_THRESH, verbose=False)
    detections = []

    for result in results:
        if result.boxes is None:
            continue
        for box in result.boxes:
            xyxy = box.xyxy[0].cpu().numpy()
            conf = float(box.conf[0].cpu().numpy())
            text = read_plate(crop_plate(img, xyxy))
            draw_box(annotated, xyxy, f" {text}  {conf*100:.0f}% ")
            detections.append({
                "plate_text" : text,
                "confidence" : round(conf * 100, 1),
                "box"        : [int(v) for v in xyxy],
            })

    if not detections:
        return jsonify({
            "detected": False,
            "message" : "Aucune plaque d'immatriculation détectée.",
            "image"   : to_base64(img),
        })

    return jsonify({
        "detected"  : True,
        "count"     : len(detections),
        "detections": detections,
        "image"     : to_base64(annotated),
    })

if __name__ == "__main__":
    print(f"\n→ RT-DETR Server : http://localhost:{PORT}\n")
    app.run(host="0.0.0.0", port=PORT, debug=False)