import os
import urllib.request

import cv2
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision
import numpy as np
import onnxruntime as ort

# =====================================================================
# AYARLAR
# =====================================================================
FOLDER = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(FOLDER)
MODELS_DIR = os.path.join(PROJECT_ROOT, "models")
EMOTION_URL = "https://github.com/av-savchenko/face-emotion-recognition/raw/main/models/affectnet_emotions/onnx/enet_b0_8_best_vgaf.onnx"
LANDMARKER_URL = "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task"
MODEL_SAVE_PATH = os.path.join(MODELS_DIR, "personal_emotion_model.npz")
CAMERA_INDEX = 0

EMOTIONS = [
    "Ofke",        # 0
    "Kucumseme",   # 1
    "Igrenme",     # 2
    "Korku",       # 3
    "Mutluluk",    # 4
    "Notr",        # 5
    "Uzuntu",      # 6
    "Saskinlik",   # 7
]

# Klavye tusu -> EMOTIONS indeksi
KEY_TO_CLASS = {
    ord("1"): 5,  # 1: Notr
    ord("2"): 4,  # 2: Mutluluk
    ord("3"): 0,  # 3: Ofke
    ord("4"): 6,  # 4: Uzuntu
    ord("5"): 7,  # 5: Saskinlik
    ord("6"): 3,  # 6: Korku
}


def download(url):
    os.makedirs(MODELS_DIR, exist_ok=True)
    path = os.path.join(MODELS_DIR, url.split("/")[-1])
    if not os.path.exists(path):
        print("Indiriliyor:", os.path.basename(path))
        urllib.request.urlretrieve(url, path + ".part")
        os.replace(path + ".part", path)
    return path


def isik_dengele(face_bgr):
    lab = cv2.cvtColor(face_bgr, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    if float(np.mean(l)) < 115.0:
        clahe = cv2.createCLAHE(clipLimit=1.2, tileGridSize=(8, 8))
        l = clahe.apply(l)
    return cv2.cvtColor(cv2.merge((l, a, b)), cv2.COLOR_LAB2BGR)


def align_and_crop_from_landmarks(frame, landmarks, output_size=224):
    height, width = frame.shape[:2]
    xs = [pt.x * width for pt in landmarks]
    ys = [pt.y * height for pt in landmarks]
    min_x, max_x = min(xs), max(xs)
    min_y, max_y = min(ys), max(ys)

    g1 = (landmarks[33].x * width, landmarks[33].y * height)
    g2 = (landmarks[263].x * width, landmarks[263].y * height)
    if g1[0] > g2[0]:
        g1, g2 = g2, g1

    angle = np.degrees(np.arctan2(g2[1] - g1[1], g2[0] - g1[0]))
    eye_center = ((g1[0] + g2[0]) / 2.0, (g1[1] + g2[1]) / 2.0)

    rot_mat = cv2.getRotationMatrix2D(eye_center, angle, 1.0)
    aligned = cv2.warpAffine(frame, rot_mat, (width, height), flags=cv2.INTER_CUBIC)

    cx, cy = (min_x + max_x) / 2.0, (min_y + max_y) / 2.0
    new_cx = int(rot_mat[0, 0] * cx + rot_mat[0, 1] * cy + rot_mat[0, 2])
    new_cy = int(rot_mat[1, 0] * cx + rot_mat[1, 1] * cy + rot_mat[1, 2])

    side = int(max(max_x - min_x, max_y - min_y) * 1.05)
    x1 = max(new_cx - side // 2, 0)
    y1 = max(new_cy - side // 2, 0)
    x2 = min(new_cx + side // 2, width)
    y2 = min(new_cy + side // 2, height)

    cropped = aligned[y1:y2, x1:x2]
    if cropped.size == 0:
        return None, (int(min_x), int(min_y), int(max_x), int(max_y))

    face_resized = cv2.resize(cropped, (output_size, output_size))
    face_balanced = isik_dengele(face_resized)
    bbox = (
        max(int(min_x) - 10, 0),
        max(int(min_y) - 10, 0),
        min(int(max_x) + 10, width),
        min(int(max_y) + 10, height),
    )
    return face_balanced, bbox


def preprocess_face(face_bgr):
    img = cv2.cvtColor(face_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
    img = (img - mean) / std
    img = np.transpose(img, (2, 0, 1))
    return np.expand_dims(img, axis=0)


def ozellik_vektoru_cikar(bs_dict, bs_names, onnx_probs):
    """52 MediaPipe blendshape + 8 ONNX olasiligi = 60 boyutlu ozellik vektoru."""
    au_vec = np.array([bs_dict.get(name, 0.0) for name in bs_names], dtype=np.float32)
    return np.concatenate([au_vec, onnx_probs.astype(np.float32)])


def fit_softmax(X, y, n_classes, reg=0.05, lr=0.2, epochs=600):
    """Saf NumPy L2-duzenli Cok Sinifli Lojistik Regresyon (sinif dengeli)."""
    mu = X.mean(axis=0)
    sd = X.std(axis=0) + 1e-6
    Xs = (X - mu) / sd
    N, D = Xs.shape

    counts = np.bincount(y, minlength=n_classes).astype(np.float64)
    sw = np.zeros(N, dtype=np.float64)
    active = np.where(counts > 0)[0]
    for c in active:
        sw[y == c] = 1.0 / (len(active) * counts[c])

    Y_oh = np.zeros((N, n_classes), dtype=np.float64)
    Y_oh[np.arange(N), y] = 1.0

    W = np.zeros((D, n_classes), dtype=np.float64)
    b = np.zeros(n_classes, dtype=np.float64)
    vW = np.zeros_like(W)
    vb = np.zeros_like(b)

    for _ in range(epochs):
        logits = Xs @ W + b
        logits -= logits.max(axis=1, keepdims=True)
        P = np.exp(logits)
        P /= P.sum(axis=1, keepdims=True)

        diff = (P - Y_oh) * sw[:, None]
        dW = Xs.T @ diff + reg * W
        db = diff.sum(axis=0)

        vW = 0.9 * vW - lr * dW
        vb = 0.9 * vb - lr * db
        W += vW
        b += vb

    return mu.astype(np.float32), sd.astype(np.float32), W.astype(np.float32), b.astype(np.float32)


def modeli_egit_ve_kaydet(samples_by_class, bs_names):
    active_classes = sorted([c for c, rows in samples_by_class.items() if len(rows) >= 10])
    if len(active_classes) < 2:
        print("UYARI: En az 2 farkli duygu icin en az 10'ar kare ornek topla!")
        return None

    X_all, y_all = [], []
    for local_idx, cls_id in enumerate(active_classes):
        arr = np.array(samples_by_class[cls_id], dtype=np.float32)
        X_all.append(arr)
        y_all.append(np.full(len(arr), local_idx, dtype=np.int64))

    X = np.vstack(X_all)
    y = np.concatenate(y_all)

    # Hizli %80/%20 dogrulama puani hesapla
    rng = np.random.default_rng(42)
    tr_idx, va_idx = [], []
    for c in range(len(active_classes)):
        idxs = np.where(y == c)[0]
        rng.shuffle(idxs)
        split = max(1, int(len(idxs) * 0.8))
        tr_idx.extend(idxs[:split])
        va_idx.extend(idxs[split:])

    if va_idx:
        mu_v, sd_v, W_v, b_v = fit_softmax(X[tr_idx], y[tr_idx], len(active_classes))
        val_logits = ((X[va_idx] - mu_v) / sd_v) @ W_v + b_v
        val_acc = float((np.argmax(val_logits, axis=1) == y[va_idx]).mean()) * 100.0
    else:
        val_acc = 0.0

    # Tum veriyle final modeli egit ve kaydet
    mu, sd, W, b = fit_softmax(X, y, len(active_classes))
    np.savez(
        MODEL_SAVE_PATH,
        mu=mu,
        sd=sd,
        W=W,
        b=b,
        active_classes=np.array(active_classes, dtype=np.int64),
        bs_names=np.array(bs_names),
    )

    print("\n" + "=" * 55)
    print(f"MODEL EGITILDI VE KAYDEDILDI: {MODEL_SAVE_PATH}")
    print(f"Toplam ornek: {len(X)} kare | Dogrulama basarisi: %{val_acc:.1f}")
    for cls_id in active_classes:
        print(f"  - {EMOTIONS[cls_id]}: {len(samples_by_class[cls_id])} kare")
    print("=" * 55 + "\n")

    return {
        "mu": mu,
        "sd": sd,
        "W": W,
        "b": b,
        "active_classes": np.array(active_classes, dtype=np.int64),
        "bs_names": bs_names,
    }


def kisisel_tahmin(model, feat_vec):
    xs = (feat_vec - model["mu"]) / model["sd"]
    logits = xs @ model["W"] + model["b"]
    logits = logits - np.max(logits)
    p_local = np.exp(logits)
    p_local /= np.sum(p_local)

    full_probs = np.zeros(8, dtype=np.float32)
    for local_idx, cls_id in enumerate(model["active_classes"]):
        full_probs[int(cls_id)] = float(p_local[local_idx])
    return full_probs


# =====================================================================
# ANA DONGU
# =====================================================================
emotion_session = ort.InferenceSession(
    download(EMOTION_URL), providers=["CPUExecutionProvider"]
)
input_name = emotion_session.get_inputs()[0].name

lm_options = vision.FaceLandmarkerOptions(
    base_options=mp_python.BaseOptions(model_asset_path=download(LANDMARKER_URL)),
    output_face_blendshapes=True,
    num_faces=1,
)
landmarker = vision.FaceLandmarker.create_from_options(lm_options)

cap = cv2.VideoCapture(CAMERA_INDEX)
samples_by_class = {c: [] for c in KEY_TO_CLASS.values()}
active_record_class = None
last_recorded_class = None
bs_names = None
trained_model = None

print("KULLANIM:")
print("  1: Notr | 2: Mutluluk | 3: Ofke | 4: Uzuntu | 5: Saskinlik | 6: Korku")
print("  Tusa basinca kayit baslar, ayni tusa veya BOSLUK tusuna basinca durur.")
print("  't': Modeli egit ve canli test et | 's': Son sinifi sil | 'r': Sifirla | 'q': Cikis")

try:
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame = cv2.flip(frame, 1)
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        res = landmarker.detect(mp_img)

        if res.face_landmarks and res.face_blendshapes:
            lms = res.face_landmarks[0]
            bs_dict = {b.category_name: b.score for b in res.face_blendshapes[0]}
            if bs_names is None:
                bs_names = sorted(bs_dict.keys())

            face_img, (x1, y1, x2, y2) = align_and_crop_from_landmarks(frame, lms)
            if face_img is not None:
                scores = emotion_session.run(None, {input_name: preprocess_face(face_img)})[0][0]
                onnx_probs = np.exp(scores - np.max(scores))
                onnx_probs /= onnx_probs.sum()

                feat = ozellik_vektoru_cikar(bs_dict, bs_names, onnx_probs)

                # Kayit aktifse ozellik vektorunu ekle
                if active_record_class is not None:
                    samples_by_class[active_record_class].append(feat)
                    last_recorded_class = active_record_class

                # Egitilmis model varsa canli test sonucunu goster
                box_col = (0, 0, 255) if active_record_class is not None else (0, 255, 0)
                cv2.rectangle(frame, (x1, y1), (x2, y2), box_col, 2)

                if trained_model is not None and active_record_class is None:
                    p = kisisel_tahmin(trained_model, feat)
                    best = int(np.argmax(p))
                    cv2.putText(
                        frame,
                        f"TEST: {EMOTIONS[best]} ({p[best]:.0%})",
                        (x1, max(y1 - 10, 30)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.75,
                        (0, 255, 0),
                        2,
                    )

        # Ust durum cubugu
        if active_record_class is not None:
            durum = f"KAYIT AKTIF: {EMOTIONS[active_record_class]} (Durdur: BOSLUK)"
            d_col = (0, 0, 255)
        elif trained_model is not None:
            durum = "CANLI TEST MODU (Yeni ornek ekle veya 'q' ile cik)"
            d_col = (0, 255, 0)
        else:
            durum = "Hazir: 1-Notr 2-Mutlu 3-Ofke 4-Uzuntu | Egit: 't'"
            d_col = (0, 255, 255)

        cv2.putText(frame, durum, (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.60, d_col, 2)

        # Sol tarafta sinif sayaclari
        y_pos = 62
        for k, cls_id in KEY_TO_CLASS.items():
            cnt = len(samples_by_class[cls_id])
            is_rec = (active_record_class == cls_id)
            col = (0, 0, 255) if is_rec else ((0, 255, 0) if cnt >= 50 else (220, 220, 220))
            cv2.putText(
                frame,
                f"[{chr(k)}] {EMOTIONS[cls_id]}: {cnt} kare",
                (10, y_pos),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.56,
                col,
                2,
            )
            y_pos += 25

        cv2.putText(
            frame,
            "[t] Egit & Kaydet | [s] Son sinifi sil | [r] Sifirla | [q] Cikis",
            (10, frame.shape[0] - 15),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.50,
            (255, 255, 180),
            1,
        )

        cv2.imshow("ModCam - Kisisel Duygu Egitici", frame)
        key = cv2.waitKey(1) & 0xFF

        if key in KEY_TO_CLASS:
            secilen = KEY_TO_CLASS[key]
            active_record_class = None if active_record_class == secilen else secilen
        elif key == ord(" "):
            active_record_class = None
        elif key == ord("t"):
            active_record_class = None
            if bs_names is not None:
                trained_model = modeli_egit_ve_kaydet(samples_by_class, bs_names)
        elif key == ord("s") and last_recorded_class is not None:
            active_record_class = None
            samples_by_class[last_recorded_class].clear()
            print(f"Temizlendi: {EMOTIONS[last_recorded_class]}")
        elif key == ord("r"):
            active_record_class = None
            trained_model = None
            for c in samples_by_class:
                samples_by_class[c].clear()
            print("Tum ornekler sifirlandi.")
        elif key == ord("q"):
            break

finally:
    landmarker.close()
    cap.release()
    cv2.destroyAllWindows()