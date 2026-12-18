from collections import Counter, deque
import csv
from datetime import datetime
import os
import time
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
DATA_DIR = os.path.join(PROJECT_ROOT, "data")
EMOTION_URL = "https://github.com/av-savchenko/face-emotion-recognition/raw/main/models/affectnet_emotions/onnx/enet_b0_8_best_vgaf.onnx"
LANDMARKER_URL = "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task"
CSV_PATH = os.path.join(DATA_DIR, "live_desktop_logs.csv")

NORMAL_KAMERA_INDEX = 0
TERMAL_KAMERA_AKTIF = False   # Termal kamerayi USB'ye taktiginda True yap
TERMAL_KAMERA_INDEX = 1       # Windows'ta termal kameranin indeks numarasi (1 veya 2)

WINDOW_SECONDS = 5.0          # Mimik ve termal analiz penceresi (sn)
RPPG_WINDOW_SEC = 10.0        # Nabiz (BPM) hesaplama penceresi (en az 8-10 sn)
LOG_INTERVAL = 5.0            # CSV kayit araligi (sn)

# Termal kamera icin 4 kritik yuz noktasi (MediaPipe indeksleri):
THERMAL_POINTS = {
    "alin": 151,
    "burun": 1,
    "sol_goz_pinari": 133,
    "sag_goz_pinari": 362,
}

EMOTIONS = [
    "Ofke",        # 0 - Anger
    "Kucumseme",   # 1 - Contempt
    "Igrenme",     # 2 - Disgust
    "Korku",       # 3 - Fear
    "Mutluluk",    # 4 - Happiness
    "Notr",        # 5 - Neutral
    "Uzuntu",      # 6 - Sadness
    "Saskinlik",   # 7 - Surprise
]


def download(url):
    os.makedirs(MODELS_DIR, exist_ok=True)
    path = os.path.join(MODELS_DIR, url.split("/")[-1])
    if not os.path.exists(path):
        print("Indiriliyor:", os.path.basename(path), "... lutfen bekleyin")
        urllib.request.urlretrieve(url, path + ".part")
        os.replace(path + ".part", path)
    return path


def isik_dengele(face_bgr):
    """Yalnizca los isikta hafif CLAHE uygular; kas alti golgesini sertlestirmez."""
    lab = cv2.cvtColor(face_bgr, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    if float(np.mean(l)) < 115.0:
        clahe = cv2.createCLAHE(clipLimit=1.2, tileGridSize=(8, 8))
        l = clahe.apply(l)
    return cv2.cvtColor(cv2.merge((l, a, b)), cv2.COLOR_LAB2BGR)


def align_and_crop_from_landmarks(frame, landmarks, output_size=224):
    """MediaPipe 478 noktasi ile yuzu goz hizasina gore dondurur ve kirpar."""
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

    cx = (min_x + max_x) / 2.0
    cy = (min_y + max_y) / 2.0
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


def kafa_kameraya_donuk_mu(landmarks):
    sol_mesafe = abs(landmarks[1].x - landmarks[234].x)
    sag_mesafe = abs(landmarks[454].x - landmarks[1].x)
    oran = sol_mesafe / (sag_mesafe + 1e-6)
    return 0.60 < oran < 1.65


def uzuntu_kas_skoru_hesapla(bs):
    """Dudak dusmesi (AU15), ic kas (AU1), asagi bakis ve goz kapagi dusuklugunu (AU43) olcer."""
    dudak_dusmesi = (bs.get("mouthFrownLeft", 0.0) + bs.get("mouthFrownRight", 0.0)) / 2.0
    ic_kas_kalkma = bs.get("browInnerUp", 0.0)
    asagi_bakis = (bs.get("eyeLookDownLeft", 0.0) + bs.get("eyeLookDownRight", 0.0)) / 2.0
    goz_kapagi_dusuk = (bs.get("eyeBlinkLeft", 0.0) + bs.get("eyeBlinkRight", 0.0)) / 2.0
    return (
        (dudak_dusmesi * 0.35)
        + (ic_kas_kalkma * 0.20)
        + (asagi_bakis * 0.25)
        + (goz_kapagi_dusuk * 0.20)
    )


def ofke_kas_skoru_hesapla(bs):
    """Kas catma (AU4), dudak sikma (AU24) ve burun kiristirma (AU9) ile gercek ofkeyi olcer."""
    kas_catma = (bs.get("browDownLeft", 0.0) + bs.get("browDownRight", 0.0)) / 2.0
    dudak_sikma = (bs.get("mouthPressLeft", 0.0) + bs.get("mouthPressRight", 0.0)) / 2.0
    burun_kiristirma = (bs.get("noseSneerLeft", 0.0) + bs.get("noseSneerRight", 0.0)) / 2.0
    return (kas_catma * 0.50) + (dudak_sikma * 0.25) + (burun_kiristirma * 0.25)


def kalibrasyon_uygula(avg_probs, baseline_probs):
    """Her duyguyu kisinin notr tabanina gore normalize eder; dogal yuz egilimini dengeler."""
    delta = np.maximum(avg_probs - baseline_probs, 0.0)
    headroom = np.maximum(1.0 - baseline_probs, 0.25)
    norm_gain = delta / headroom

    scores = np.full(8, 0.02, dtype=np.float32)
    scores += norm_gain * 1.5
    non_neutral_activity = float(np.sum(norm_gain[[0, 1, 2, 3, 4, 6, 7]]))
    scores[5] = max(0.35 - non_neutral_activity * 0.5, 0.05) + delta[5]
    return scores / scores.sum()


class LandmarkPt:
    """Tam kare koordinatlarina geri donusturulmus hafif landmark noktasi."""

    __slots__ = ("x", "y", "z")

    def __init__(self, x, y, z=0.0):
        self.x = float(x)
        self.y = float(y)
        self.z = float(z)


def _crop_detect_and_project(frame, landmarker, x1, y1, x2, y2):
    """Alt bolgede MediaPipe calistirip noktalari tam kare normalize koordinatlarina tasir."""
    h, w = frame.shape[:2]
    x1, y1 = max(0, int(x1)), max(0, int(y1))
    x2, y2 = min(w, int(x2)), min(h, int(y2))
    cw, ch = x2 - x1, y2 - y1
    if cw < 40 or ch < 40:
        return None, None, None

    crop = frame[y1:y2, x1:x2]
    rgb_crop = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
    mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_crop)
    res = landmarker.detect(mp_img)
    if not (res.face_landmarks and res.face_blendshapes):
        return None, None, None

    projected = [
        LandmarkPt(
            (x1 + pt.x * cw) / w,
            (y1 + pt.y * ch) / h,
            pt.z * (cw / float(w)),
        )
        for pt in res.face_landmarks[0]
    ]
    xs = [pt.x * w for pt in projected]
    ys = [pt.y * h for pt in projected]
    bbox = (int(min(xs)), int(min(ys)), int(max(xs)), int(max(ys)))
    return projected, res.face_blendshapes[0], bbox


def yuz_tespit_et_uyarlamali(frame, landmarker, haar_cascade, prev_bbox=None):
    """
    Mesafeye uyarlamali cok olcekli yuz tespiti ve izleme:
    1) Onceki karedeki sinirlayici kutunun genisletilmis bolgesi (tracked)
    2) Tam kare MediaPipe (full)
    3) Haar Cascade ile aday yuz bolgesi (haar)
    4) Cok olcekli ust/orta kadraj kesitleri (crop)
    """
    h, w = frame.shape[:2]

    # Oncelik 1: Takip edilen ROI (prev_bbox)
    if prev_bbox is not None:
        bx1, by1, bx2, by2 = prev_bbox
        bw, bh = bx2 - bx1, by2 - by1
        cx, cy = (bx1 + bx2) / 2.0, (by1 + by2) / 2.0
        side = max(320.0, max(bw, bh) * 2.2)
        lms, bs, bbox = _crop_detect_and_project(
            frame,
            landmarker,
            cx - side / 2.0,
            cy - side / 2.0,
            cx + side / 2.0,
            cy + side / 2.0,
        )
        if lms is not None:
            return lms, bs, bbox, "tracked"

    # Oncelik 2: Tam kare MediaPipe
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
    lm_result = landmarker.detect(mp_image)
    if lm_result.face_landmarks and lm_result.face_blendshapes:
        lms = lm_result.face_landmarks[0]
        xs = [pt.x * w for pt in lms]
        ys = [pt.y * h for pt in lms]
        bbox = (int(min(xs)), int(min(ys)), int(max(xs)), int(max(ys)))
        return lms, lm_result.face_blendshapes[0], bbox, "full"

    # Oncelik 3: Haar Cascade ROI (1.5 - 2.0 m uzak yuzler icin)
    if haar_cascade is not None and not haar_cascade.empty():
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = haar_cascade.detectMultiScale(
            gray, scaleFactor=1.1, minNeighbors=4, minSize=(50, 50)
        )
        if len(faces) > 0:
            candidates = sorted(faces, key=lambda b: b[2] * b[3], reverse=True)[:2]
            for fx, fy, fw, fh in candidates:
                pad = int(max(fw, fh) * 0.75)
                lms, bs, bbox = _crop_detect_and_project(
                    frame,
                    landmarker,
                    fx - pad,
                    fy - pad,
                    fx + fw + pad,
                    fy + fh + pad,
                )
                if lms is not None:
                    return lms, bs, bbox, "haar"

    # Oncelik 4: Cok olcekli ust/orta kadraj kesitleri
    for fy1, fy2, fx1, fx2 in [
        (0.05, 0.65, 0.15, 0.85),
        (0.0, 0.55, 0.0, 1.0),
        (0.20, 0.80, 0.15, 0.85),
    ]:
        lms, bs, bbox = _crop_detect_and_project(
            frame, landmarker, fx1 * w, fy1 * h, fx2 * w, fy2 * h
        )
        if lms is not None:
            return lms, bs, bbox, "crop"

    return None, None, None, "none"


# =====================================================================
# 1. KAYNAK: GOZ VE TEMASSIZ NABIZ (rPPG + IRIS ORANI)
# =====================================================================
def goz_iris_orani_hesapla(landmarks, width, height):
    """Iris capinin goz acikligina oranini hesaplar (uyarilma / odak gostergesi)."""
    if len(landmarks) < 478:
        return 0.0
    iris_r = np.hypot(
        (landmarks[469].x - landmarks[468].x) * width,
        (landmarks[469].y - landmarks[468].y) * height,
    )
    goz_w = np.hypot(
        (landmarks[133].x - landmarks[33].x) * width,
        (landmarks[133].y - landmarks[33].y) * height,
    )
    return float((iris_r * 2.0) / (goz_w + 1e-6))


def nabiz_icin_yesil_deger_oku(frame, landmarks):
    """Alin ve yanak derisindeki mikro kan akisi renk degisimini (yesil kanal) okur."""
    h, w = frame.shape[:2]
    xs = [pt.x * w for pt in landmarks]
    face_w = max(xs) - min(xs)
    r = max(3, min(10, int(face_w * 0.035)))
    if w <= 2 * r + 2 or h <= 2 * r + 2:
        return None
    bolgeler = [10, 50, 280]  # 10: Alin ortasi, 50: Sol yanak, 280: Sag yanak
    degerler = []
    for idx in bolgeler:
        cx = int(np.clip(landmarks[idx].x * w, r + 1, w - r - 2))
        cy = int(np.clip(landmarks[idx].y * h, r + 1, h - r - 2))
        yama = frame[cy - r : cy + r + 1, cx - r : cx + r + 1]
        if yama.size > 0:
            degerler.append(float(np.mean(yama[:, :, 1])))
    return float(np.mean(degerler)) if degerler else None


def nabiz_bpm_hesapla(rppg_buffer):
    """Toplanan yesil kanal zaman serisinden sifir dolgulu FFT ile kalp atis hizini (BPM) bulur."""
    if len(rppg_buffer) < 90:
        return None
    zamanlar = np.array([item[0] for item in rppg_buffer])
    sinyaller = np.array([item[1] for item in rppg_buffer])

    sure = zamanlar[-1] - zamanlar[0]
    if sure < 6.0:
        return None

    fs = len(zamanlar) / sure
    t_uniform = np.linspace(zamanlar[0], zamanlar[-1], len(zamanlar))
    s_interp = np.interp(t_uniform, zamanlar, sinyaller)
    s_detrend = s_interp - np.mean(s_interp)
    s_windowed = s_detrend * np.hanning(len(s_detrend))

    n_fft = max(2048, int(2 ** np.ceil(np.log2(len(s_windowed) * 8))))
    fft_vals = np.abs(np.fft.rfft(s_windowed, n=n_fft))
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / fs)

    mask = (freqs >= 0.85) & (freqs <= 2.30)  # 51 - 138 BPM araligi
    if not np.any(mask):
        return None

    baskin_frekans = freqs[mask][int(np.argmax(fft_vals[mask]))]
    return int(round(baskin_frekans * 60.0))


# =====================================================================
# 3. KAYNAK: TERMAL KAMERA SICAKLIK DAGILIMI OKUMA
# =====================================================================
def termal_dagilim_analiz_et(termal_frame, termal_noktalar_rgb, homografi_H):
    """
    Alin, burun ucu ve goz pinarlari arasindaki goreceli sicaklik farkini okur.
    Stres/heyecan aninda burun ucu sogurken goz pinarlari ve alin isinir.
    """
    if termal_frame is None:
        return None

    gri_termal = (
        cv2.cvtColor(termal_frame, cv2.COLOR_BGR2GRAY).astype(np.float32)
        if len(termal_frame.shape) == 3
        else termal_frame.astype(np.float32)
    )
    th, tw = gri_termal.shape[:2]

    okumalar = {}
    for ad, (rx, ry) in termal_noktalar_rgb.items():
        nokta = np.array([[[float(rx), float(ry)]]], dtype=np.float32)
        t_pt = cv2.perspectiveTransform(nokta, homografi_H)[0][0]
        tx = int(np.clip(t_pt[0], 2, tw - 3))
        ty = int(np.clip(t_pt[1], 2, th - 3))
        okumalar[ad] = float(np.mean(gri_termal[ty - 2 : ty + 3, tx - 2 : tx + 3]))

    goz_pinari_ort = (okumalar["sol_goz_pinari"] + okumalar["sag_goz_pinari"]) / 2.0
    termal_stres_indeksi = (goz_pinari_ort - okumalar["burun"]) + (
        okumalar["alin"] - okumalar["burun"]
    ) * 0.5
    return termal_stres_indeksi


# =====================================================================
# 3 KAYNAGI BIRLESTIREN KARAR MOTORU
# =====================================================================
def durum_belirle(
    baskin_duygu,
    gulus_tipi,
    gerginlik_farki,
    kas_catma,
    kalp_bpm,
    normal_kalp_bpm,
    termal_fark,
):
    nabiz_yuksek = kalp_bpm is not None and kalp_bpm > normal_kalp_bpm + 12
    termal_stres = termal_fark is not None and termal_fark > 12.0

    # 1. Yuz sakin/gulumsuyor ama nabiz veya termal isi yukselmis -> Bastirilmis Heyecan/Stres
    if (nabiz_yuksek or termal_stres) and (
        baskin_duygu == "Notr" or gulus_tipi == "Sosyal"
    ):
        return "Bastirilmis Stres / Heyecan"

    # 2. Hem mimik pozitif hem fizyoloji sakin -> Gercek Rahatlik
    if baskin_duygu == "Mutluluk" and gulus_tipi == "Gercek" and not nabiz_yuksek:
        return "Rahat / Pozitif"

    # 3. Kas/dudak mikro gerginligi yuksek ama yuz notr -> Maskeli / Gergin
    if gerginlik_farki > 0.12 and (baskin_duygu == "Notr" or gulus_tipi == "Sosyal"):
        return "Maskeli / Gergin"

    # 4. Kas catma belirgin ama nabiz sakin -> Yogun Odaklanma
    if kas_catma > 0.25 and not nabiz_yuksek:
        return "Yogun Odaklanma"

    # 5. Acik negatif mimik
    if baskin_duygu in ("Ofke", "Korku", "Uzuntu"):
        return f"Negatif ({baskin_duygu})"

    return "Sakin / Notr"


def oturum_ozeti_yazdir(csv_yolu, baslangic_str, baslangic_ts):
    toplam_sn = int(round(time.time() - baslangic_ts))
    dakika, saniye = divmod(toplam_sn, 60)
    sure_metni = f"{dakika} dk {saniye} sn" if dakika > 0 else f"{saniye} sn"

    kararlar, duygular, nabizlar = [], [], []
    if os.path.exists(csv_yolu):
        with open(csv_yolu, "r", encoding="utf-8", newline="") as f:
            for satir in csv.DictReader(f):
                if satir.get("Zaman", "") >= baslangic_str:
                    kararlar.append(satir["Karar"])
                    duygular.append(satir["BaskinDuygu"])
                    if satir.get("Nabiz_BPM", "").isdigit():
                        nabizlar.append(int(satir["Nabiz_BPM"]))

    print("\n" + "=" * 58)
    print("OTURUM SONU 3-KAYNAKLI ANALIZ OZETI")
    print("=" * 58)
    if not kararlar:
        print(f"Toplam {sure_metni} calisti. Henuz 5 sn kayit olusmadi.")
        print("=" * 58 + "\n")
        return

    sayim = Counter(kararlar)
    parcalar = [
        f"%{round(adet / len(kararlar) * 100)} {durum}"
        for durum, adet in sayim.most_common()
    ]
    ort_bpm = f"{round(sum(nabizlar)/len(nabizlar))} BPM" if nabizlar else "Olculmedi"

    print(f"Toplam {sure_metni} analiz : {', '.join(parcalar)}")
    print(f"En sik yuz ifadesi  : {Counter(duygular).most_common(1)[0][0]}")
    print(f"Ortalama nabiz      : {ort_bpm}")
    print(f"CSV kayit dosyasi   : {csv_yolu}")
    print("=" * 58 + "\n")


# =====================================================================
# BASLATMA VE ANA DONGU
# =====================================================================
def main():
    emotion_session = ort.InferenceSession(
        download(EMOTION_URL), providers=["CPUExecutionProvider"]
    )
    input_name = emotion_session.get_inputs()[0].name

    lm_options = vision.FaceLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=download(LANDMARKER_URL)),
        output_face_blendshapes=True,
        num_faces=1,
        min_face_detection_confidence=0.3,
        min_face_presence_confidence=0.3,
    )
    landmarker = vision.FaceLandmarker.create_from_options(lm_options)
    haar_cascade = cv2.CascadeClassifier(
        cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    )

    csv_dosya = open(CSV_PATH, "a", newline="", encoding="utf-8")
    csv_yazici = csv.writer(csv_dosya)
    if csv_dosya.tell() == 0:
        csv_yazici.writerow(
            [
                "Zaman",
                "BaskinDuygu",
                "Gulus",
                "Gerginlik",
                "Nabiz_BPM",
                "Iris_Orani",
                "Termal_Indeks",
                "Karar",
            ]
        )

    cap = cv2.VideoCapture(NORMAL_KAMERA_INDEX)
    termal_cap = (
        cv2.VideoCapture(TERMAL_KAMERA_INDEX) if TERMAL_KAMERA_AKTIF else None
    )

    HOMOGRAFI_H = np.eye(3, dtype=np.float32)

    oturum_baslangic_ts = time.time()
    oturum_baslangic_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    emotion_buffer = deque()
    smile_buffer = deque()
    tension_buffer = deque()
    sad_muscle_buffer = deque()
    anger_muscle_buffer = deque()
    rppg_buffer = deque()
    bpm_history = deque(maxlen=15)

    avg_probs = None
    avg_tension = 0.0
    avg_brow = 0.0
    avg_sad_muscle = 0.0
    avg_anger_muscle = 0.0

    baseline_probs = None
    baseline_tension = 0.0
    baseline_sad_muscle = 0.0
    baseline_anger_muscle = 0.0
    baseline_kalp_bpm = 75
    baseline_termal = 0.0

    last_face_time = 0.0
    last_log_time = 0.0
    prev_bbox = None

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                print("Normal kameradan goruntu alinamadi.")
                break

            termal_frame = None
            if termal_cap is not None and termal_cap.isOpened():
                t_ret, t_frm = termal_cap.read()
                if t_ret:
                    termal_frame = t_frm

            now = time.time()
            frame = cv2.flip(frame, 1)
            height, width = frame.shape[:2]

            landmarks, raw_bs, prev_bbox, _ = yuz_tespit_et_uyarlamali(
                frame, landmarker, haar_cascade, prev_bbox
            )

            gulus_tipi = "Yok"
            gulus_color = (200, 200, 200)
            karar = "Veri toplaniyor..."
            karar_color = (0, 200, 255)
            kalp_bpm = None
            iris_orani = 0.0
            termal_fark = None

            if landmarks is not None and raw_bs is not None:
                last_face_time = now
                bs = {b.category_name: b.score for b in raw_bs}

                # --- KAYNAK 1: GOZ BEBEGI (IRIS) + TEMASSIZ NABIZ (rPPG) ---
                iris_orani = goz_iris_orani_hesapla(landmarks, width, height)
                yesil_val = nabiz_icin_yesil_deger_oku(frame, landmarks)
                if yesil_val is not None:
                    rppg_buffer.append((now, yesil_val))
                while rppg_buffer and (now - rppg_buffer[0][0] > RPPG_WINDOW_SEC):
                    rppg_buffer.popleft()
                ham_bpm = nabiz_bpm_hesapla(rppg_buffer)
                if ham_bpm is not None:
                    bpm_history.append(ham_bpm)
                    kalp_bpm = int(round(float(np.median(bpm_history))))

                # --- KAYNAK 2: YUZ JEST, MIMIK, UZUNTU VE OFKE KAS SKORU ---
                smile_score = (bs.get("mouthSmileLeft", 0.0) + bs.get("mouthSmileRight", 0.0)) / 2.0
                cheek_score = (bs.get("cheekSquintLeft", 0.0) + bs.get("cheekSquintRight", 0.0)) / 2.0
                smile_buffer.append((now, smile_score, cheek_score))
                while smile_buffer and (now - smile_buffer[0][0] > WINDOW_SECONDS):
                    smile_buffer.popleft()

                avg_smile = float(np.mean([item[1] for item in smile_buffer]))
                avg_cheek = float(np.mean([item[2] for item in smile_buffer]))
                if avg_smile > 0.35:
                    gulus_tipi = "Gercek" if avg_cheek > 0.16 else "Sosyal"
                    gulus_color = (0, 255, 0) if gulus_tipi == "Gercek" else (0, 165, 255)

                kas_catma = (bs.get("browDownLeft", 0.0) + bs.get("browDownRight", 0.0)) / 2.0
                dudak_sikma = (bs.get("mouthPressLeft", 0.0) + bs.get("mouthPressRight", 0.0)) / 2.0
                goz_kisma = (bs.get("eyeSquintLeft", 0.0) + bs.get("eyeSquintRight", 0.0)) / 2.0
                # Gulumseme sirasinda AU6 (goz kisma) gerginlik olarak sayilmaz
                if smile_score > 0.35:
                    gerginlik = (kas_catma + dudak_sikma) / 2.0
                else:
                    gerginlik = (kas_catma + dudak_sikma + goz_kisma) / 3.0

                tension_buffer.append((now, gerginlik, kas_catma))
                while tension_buffer and (now - tension_buffer[0][0] > WINDOW_SECONDS):
                    tension_buffer.popleft()
                avg_tension = float(np.mean([item[1] for item in tension_buffer]))
                avg_brow = float(np.mean([item[2] for item in tension_buffer]))

                # Uzuntu ve Ofke kas hareketi medyanlari (5 sn pencere)
                sad_muscle_buffer.append((now, uzuntu_kas_skoru_hesapla(bs)))
                while sad_muscle_buffer and (now - sad_muscle_buffer[0][0] > WINDOW_SECONDS):
                    sad_muscle_buffer.popleft()
                avg_sad_muscle = float(np.median([item[1] for item in sad_muscle_buffer]))

                anger_muscle_buffer.append((now, ofke_kas_skoru_hesapla(bs)))
                while anger_muscle_buffer and (now - anger_muscle_buffer[0][0] > WINDOW_SECONDS):
                    anger_muscle_buffer.popleft()
                avg_anger_muscle = float(np.median([item[1] for item in anger_muscle_buffer]))

                # --- KAYNAK 3: TERMAL NOKTALAR VE SICAKLIK DAGILIMI ---
                termal_nokta_koordinatlari = {}
                for ad, idx in THERMAL_POINTS.items():
                    pt = landmarks[idx]
                    px, py = int(pt.x * width), int(pt.y * height)
                    termal_nokta_koordinatlari[ad] = (px, py)
                    cv2.circle(frame, (px, py), 4, (255, 255, 0), -1)

                if termal_frame is not None:
                    ham_termal = termal_dagilim_analiz_et(
                        termal_frame, termal_nokta_koordinatlari, HOMOGRAFI_H
                    )
                    if ham_termal is not None:
                        termal_fark = ham_termal - baseline_termal

                # --- DUYGU MODELI (8 SINIF + KALIBRASYON + KAS DOGRULAMA) ---
                kafa_duz = kafa_kameraya_donuk_mu(landmarks)
                face_img, (x1, y1, x2, y2) = align_and_crop_from_landmarks(
                    frame, landmarks, output_size=224
                )

                if kafa_duz and face_img is not None:
                    input_tensor = preprocess_face(face_img)
                    scores = emotion_session.run(None, {input_name: input_tensor})[0][0]
                    probs = np.exp(scores - np.max(scores))
                    probs /= probs.sum()
                    emotion_buffer.append((now, probs))

                while emotion_buffer and (now - emotion_buffer[0][0] > WINDOW_SECONDS):
                    emotion_buffer.popleft()

                if emotion_buffer:
                    all_probs = np.array([item[1] for item in emotion_buffer])
                    avg_probs = np.mean(all_probs, axis=0)

                    if baseline_probs is None:
                        result = avg_probs.copy()
                    else:
                        result = kalibrasyon_uygula(avg_probs, baseline_probs)

                    # Ofke (0) vs Notr (5) kas dogrulama filtresi
                    ofke_farki = (
                        avg_anger_muscle - baseline_anger_muscle
                        if baseline_probs is not None
                        else avg_anger_muscle
                    )
                    ofke_esik = 0.05 if baseline_probs is not None else 0.14
                    if np.argmax(result) == 0 and ofke_farki < ofke_esik and result[0] < 0.72:
                        result[5] += result[0] * 0.70
                        result[0] *= 0.30
                        result /= result.sum()

                    # Uzuntu (6) vs Notr (5) kas + goz dusuklugu dogrulama filtresi
                    uzuntu_farki = avg_sad_muscle - baseline_sad_muscle
                    if np.argmax(result) == 6 and uzuntu_farki < 0.03 and result[6] < 0.55:
                        result[5] += result[6] * 0.40
                        result[6] *= 0.60
                        result /= result.sum()
                    elif np.argmax(result) == 5 and (
                        uzuntu_farki > 0.08 or (result[6] > 0.15 and uzuntu_farki > 0.05)
                    ):
                        result[6] += result[5] * 0.55
                        result[5] *= 0.45
                        result /= result.sum()

                    collected_sec = now - emotion_buffer[0][0]
                    is_ready = collected_sec >= (WINDOW_SECONDS - 0.3)
                    best_idx = int(np.argmax(result))
                    gerginlik_farki = avg_tension - baseline_tension

                    if is_ready:
                        karar = durum_belirle(
                            EMOTIONS[best_idx],
                            gulus_tipi,
                            gerginlik_farki,
                            avg_brow,
                            kalp_bpm,
                            baseline_kalp_bpm,
                            termal_fark,
                        )
                        karar_color = (0, 255, 0)
                        header_text = f"{EMOTIONS[best_idx]}: {result[best_idx]:.0%}"
                        box_color = (0, 255, 0)

                        if now - last_log_time >= LOG_INTERVAL:
                            csv_yazici.writerow(
                                [
                                    datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                                    EMOTIONS[best_idx],
                                    gulus_tipi,
                                    round(avg_tension, 3),
                                    kalp_bpm if kalp_bpm is not None else "Olculuyor",
                                    round(iris_orani, 3),
                                    round(termal_fark, 2) if termal_fark is not None else "Yok",
                                    karar,
                                ]
                            )
                            csv_dosya.flush()
                            last_log_time = now
                    else:
                        header_text = f"Veri toplaniyor ({collected_sec:.1f}/5.0 sn)..."
                        box_color = (0, 200, 255)

                    if not kafa_duz:
                        header_text = "Kafani kameraya cevir"
                        box_color = (0, 165, 255)

                    for i, label in enumerate(EMOTIONS):
                        color = (0, 255, 0) if (i == best_idx and is_ready) else (0, 255, 255)
                        cv2.putText(
                            frame,
                            f"{label}: {result[i]:.0%}",
                            (10, 58 + i * 23),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.58,
                            color,
                            2,
                        )

                    cv2.rectangle(frame, (x1, y1), (x2, y2), box_color, 2)
                    cv2.putText(
                        frame,
                        header_text,
                        (x1, max(y1 - 10, 30)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.68,
                        box_color,
                        2,
                    )
            else:
                if now - last_face_time > 1.0:
                    emotion_buffer.clear()
                    smile_buffer.clear()
                    tension_buffer.clear()
                    sad_muscle_buffer.clear()
                    anger_muscle_buffer.clear()
                    rppg_buffer.clear()
                    bpm_history.clear()
                    avg_probs = None

            # --- EKRAN ALT PANELI (3 KAYNAK DURUMU) ---
            nabiz_metni = (
                f"1. Nabiz (rPPG): {kalp_bpm} BPM | Iris: {iris_orani:.2f}"
                if kalp_bpm
                else f"1. Nabiz (rPPG): Olculuyor... | Iris: {iris_orani:.2f}"
            )
            mimik_metni = f"2. Mimik: Gulus={gulus_tipi} | Gerginlik={avg_tension:.2f}"
            termal_metni = (
                f"3. Termal Fark: {termal_fark:+.1f}"
                if termal_fark is not None
                else "3. Termal Kamera: Bekleniyor (USB)"
            )

            cv2.putText(frame, nabiz_metni, (10, 265), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (255, 220, 100), 2)
            cv2.putText(frame, mimik_metni, (10, 290), cv2.FONT_HERSHEY_SIMPLEX, 0.56, gulus_color, 2)
            cv2.putText(frame, termal_metni, (10, 315), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (100, 255, 255), 2)
            cv2.putText(frame, f"SONUC: {karar}", (10, 348), cv2.FONT_HERSHEY_SIMPLEX, 0.72, karar_color, 2)

            if baseline_probs is None:
                cv2.putText(
                    frame,
                    "5 sn sonra sakin durup 'n' tusuna bas (Kalibrasyon)",
                    (10, 26),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    (0, 0, 255),
                    2,
                )
            else:
                cv2.putText(
                    frame,
                    "3-Kaynak Kalibrasyon Aktif (Sifirla: 'r', Cikis: 'q')",
                    (10, 26),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    (0, 255, 0),
                    2,
                )

            cv2.imshow("Cok Modlu Duygu Analizi (Mimik + Nabiz + Termal)", frame)
            if termal_frame is not None:
                cv2.imshow("Termal Kamera Goruntusu", termal_frame)

            key = cv2.waitKey(1) & 0xFF
            if key == ord("n") and avg_probs is not None:
                baseline_probs = avg_probs.copy()
                baseline_tension = avg_tension
                baseline_sad_muscle = avg_sad_muscle
                baseline_anger_muscle = avg_anger_muscle
                if kalp_bpm is not None:
                    baseline_kalp_bpm = kalp_bpm
            elif key == ord("r"):
                baseline_probs = None
                baseline_tension = 0.0
                baseline_sad_muscle = 0.0
                baseline_anger_muscle = 0.0
                baseline_kalp_bpm = 75
                emotion_buffer.clear()
                smile_buffer.clear()
                tension_buffer.clear()
                sad_muscle_buffer.clear()
                anger_muscle_buffer.clear()
                rppg_buffer.clear()
                bpm_history.clear()
                avg_probs = None
            elif key == ord("q"):
                break

    finally:
        csv_dosya.close()
        landmarker.close()
        cap.release()
        if termal_cap is not None:
            termal_cap.release()
        cv2.destroyAllWindows()
        oturum_ozeti_yazdir(CSV_PATH, oturum_baslangic_str, oturum_baslangic_ts)


if __name__ == "__main__":
    main()