from collections import Counter, deque
import csv
import json
import os
import sys
import time

import cv2
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision
import numpy as np
import onnxruntime as ort

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

import modcam_live as cam

BASE_DIR = os.path.dirname(SCRIPT_DIR)
DATA_DIR = os.path.join(BASE_DIR, "data")
VIDEO_DIR = os.path.join(DATA_DIR, "multi_distance_videos")
OUT_DIR = os.path.join(DATA_DIR, "video_analysis_results")

VIDEOS = [
    ("p1_70cm.MOV", "P1", "70cm"),
    ("p1_150cm.MOV", "P1", "1.5-2m"),
    ("p2_70cm.MOV", "P2", "70cm"),
    ("p2_150cm.MOV", "P2", "1.5-2m"),
    ("p3_70cm.MOV", "P3", "70cm"),
    ("p3_150cm.MOV", "P3", "1.5-2m"),
]


def uygula_kas_filtreleri(
    probs_in,
    avg_anger_muscle,
    baseline_anger_muscle,
    avg_sad_muscle,
    baseline_sad_muscle,
    calibrated,
):
    """CameraV3 ile ayni ofke ve uzuntu kas dogrulama filtrelerini uygular."""
    result = probs_in.copy()
    ofke_farki = (
        avg_anger_muscle - baseline_anger_muscle if calibrated else avg_anger_muscle
    )
    ofke_esik = 0.05 if calibrated else 0.14
    if np.argmax(result) == 0 and ofke_farki < ofke_esik and result[0] < 0.72:
        result[5] += result[0] * 0.70
        result[0] *= 0.30
        result /= result.sum()

    uzuntu_farki = (
        avg_sad_muscle - baseline_sad_muscle if calibrated else avg_sad_muscle
    )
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
    return result


def kareyi_anotasyonla(
    frame,
    participant,
    distance,
    landmarks,
    bbox,
    emotion_label,
    emotion_prob,
    karar,
    kalp_bpm,
    iris_orani,
    detect_mode,
):
    """Dogrulama montaji icin kare uzerine kutu, 4 termal nokta ve ozet bilgileri cizer."""
    vis = frame.copy()
    h, w = vis.shape[:2]
    x1, y1, x2, y2 = bbox
    cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 255, 0), 4)

    for _, idx in cam.THERMAL_POINTS.items():
        pt = landmarks[idx]
        px, py = int(pt.x * w), int(pt.y * h)
        cv2.circle(vis, (px, py), 7, (0, 255, 255), -1)

    cv2.rectangle(vis, (0, 0), (w, 165), (20, 20, 20), -1)
    bpm_str = f"{kalp_bpm} BPM" if kalp_bpm is not None else "N/A"
    line1 = f"{participant} | {distance} | Mode: {detect_mode}"
    line2 = f"{emotion_label} ({emotion_prob:.0%}) | {karar}"
    line3 = f"rPPG: {bpm_str} | Iris: {iris_orani:.3f} | Face: {x2 - x1}x{y2 - y1}px"

    cv2.putText(vis, line1, (24, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.25, (0, 255, 255), 3)
    cv2.putText(vis, line2, (24, 102), cv2.FONT_HERSHEY_SIMPLEX, 1.10, (0, 255, 0), 3)
    cv2.putText(vis, line3, (24, 148), cv2.FONT_HERSHEY_SIMPLEX, 0.95, (255, 220, 120), 2)
    return vis


def videoyu_isle(
    video_name,
    participant,
    distance,
    emotion_session,
    input_name,
    adaptive_landmarker,
    baseline_landmarker,
    haar_cascade,
):
    video_path = os.path.join(VIDEO_DIR, video_name)
    if not os.path.exists(video_path):
        raise FileNotFoundError(f"Video bulunamadi: {video_path}")

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Video acilamadi: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS)
    if fps <= 0:
        raise RuntimeError(f"Gecersiz FPS ({fps}): {video_path}")

    total_frames_meta = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    duration_meta = total_frames_meta / fps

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

    prev_bbox = None
    last_face_time = 0.0
    last_log_time = -1e9
    next_sec_t = 0.0

    frame_idx = 0
    detected_frames = 0
    frontal_frames = 0
    baseline_checked = 0
    baseline_detected = 0
    mode_counts = Counter()

    face_widths = []
    face_heights = []
    det_latencies_ms = []
    onnx_latencies_ms = []
    total_latencies_ms = []

    all_bpm_values = []
    all_iris_values = []
    all_tension_values = []

    win_logs = []
    sec_logs = []

    best_vis_frame = None
    best_vis_score = -1.0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        now = frame_idx / fps
        height, width = frame.shape[:2]

        # Baseline Full-Frame Detection (her 5. karede orijinal CameraV3 davranisi)
        if frame_idx % 5 == 0:
            baseline_checked += 1
            rgb_base = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            res_base = baseline_landmarker.detect(
                mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_base)
            )
            if res_base.face_landmarks:
                baseline_detected += 1

        # Uyarlamali CameraV3 hatti (zaman olcumlu)
        t_start = time.perf_counter()
        t_det0 = t_start
        landmarks, raw_bs, prev_bbox, detect_mode = cam.yuz_tespit_et_uyarlamali(
            frame, adaptive_landmarker, haar_cascade, prev_bbox
        )
        t_det1 = time.perf_counter()
        det_latencies_ms.append((t_det1 - t_det0) * 1000.0)

        mode_counts[detect_mode] += 1

        gulus_tipi = "Yok"
        karar = "Veri toplaniyor..."
        karar_cal = "Veri toplaniyor..."
        baskin_duygu = "Yok"
        baskin_duygu_cal = "Yok"
        baskin_prob = 0.0
        kalp_bpm = None
        iris_orani = 0.0
        face_w = 0.0
        face_h = 0.0
        kafa_duz = False
        result = np.zeros(len(cam.EMOTIONS), dtype=np.float32)

        if landmarks is not None and raw_bs is not None:
            detected_frames += 1
            last_face_time = now
            bs = {b.category_name: b.score for b in raw_bs}

            xs = [pt.x * width for pt in landmarks]
            ys = [pt.y * height for pt in landmarks]
            face_w = float(max(xs) - min(xs))
            face_h = float(max(ys) - min(ys))
            face_widths.append(face_w)
            face_heights.append(face_h)

            # Kaynak 1: Iris + rPPG
            iris_orani = cam.goz_iris_orani_hesapla(landmarks, width, height)
            all_iris_values.append(iris_orani)

            yesil_val = cam.nabiz_icin_yesil_deger_oku(frame, landmarks)
            if yesil_val is not None:
                rppg_buffer.append((now, yesil_val))
            while rppg_buffer and (now - rppg_buffer[0][0] > cam.RPPG_WINDOW_SEC):
                rppg_buffer.popleft()
            ham_bpm = cam.nabiz_bpm_hesapla(rppg_buffer)
            if ham_bpm is not None:
                bpm_history.append(ham_bpm)
                kalp_bpm = int(round(float(np.median(bpm_history))))
                all_bpm_values.append(kalp_bpm)

            # Kaynak 2: Mimik + Gerginlik + Kas Skorlari
            smile_score = (
                bs.get("mouthSmileLeft", 0.0) + bs.get("mouthSmileRight", 0.0)
            ) / 2.0
            cheek_score = (
                bs.get("cheekSquintLeft", 0.0) + bs.get("cheekSquintRight", 0.0)
            ) / 2.0
            smile_buffer.append((now, smile_score, cheek_score))
            while smile_buffer and (now - smile_buffer[0][0] > cam.WINDOW_SECONDS):
                smile_buffer.popleft()

            avg_smile = float(np.mean([item[1] for item in smile_buffer]))
            avg_cheek = float(np.mean([item[2] for item in smile_buffer]))
            if avg_smile > 0.35:
                gulus_tipi = "Gercek" if avg_cheek > 0.16 else "Sosyal"

            kas_catma = (
                bs.get("browDownLeft", 0.0) + bs.get("browDownRight", 0.0)
            ) / 2.0
            dudak_sikma = (
                bs.get("mouthPressLeft", 0.0) + bs.get("mouthPressRight", 0.0)
            ) / 2.0
            goz_kisma = (
                bs.get("eyeSquintLeft", 0.0) + bs.get("eyeSquintRight", 0.0)
            ) / 2.0
            if smile_score > 0.35:
                gerginlik = (kas_catma + dudak_sikma) / 2.0
            else:
                gerginlik = (kas_catma + dudak_sikma + goz_kisma) / 3.0

            tension_buffer.append((now, gerginlik, kas_catma))
            while tension_buffer and (now - tension_buffer[0][0] > cam.WINDOW_SECONDS):
                tension_buffer.popleft()
            avg_tension = float(np.mean([item[1] for item in tension_buffer]))
            avg_brow = float(np.mean([item[2] for item in tension_buffer]))
            all_tension_values.append(avg_tension)

            sad_muscle_buffer.append((now, cam.uzuntu_kas_skoru_hesapla(bs)))
            while sad_muscle_buffer and (
                now - sad_muscle_buffer[0][0] > cam.WINDOW_SECONDS
            ):
                sad_muscle_buffer.popleft()
            avg_sad_muscle = float(np.median([item[1] for item in sad_muscle_buffer]))

            anger_muscle_buffer.append((now, cam.ofke_kas_skoru_hesapla(bs)))
            while anger_muscle_buffer and (
                now - anger_muscle_buffer[0][0] > cam.WINDOW_SECONDS
            ):
                anger_muscle_buffer.popleft()
            avg_anger_muscle = float(
                np.median([item[1] for item in anger_muscle_buffer])
            )

            # Duygu Modeli
            kafa_duz = cam.kafa_kameraya_donuk_mu(landmarks)
            if kafa_duz:
                frontal_frames += 1
            face_img, bbox_crop = cam.align_and_crop_from_landmarks(
                frame, landmarks, output_size=224
            )
            if kafa_duz and face_img is not None:
                t_onnx0 = time.perf_counter()
                input_tensor = cam.preprocess_face(face_img)
                scores = emotion_session.run(None, {input_name: input_tensor})[0][0]
                t_onnx1 = time.perf_counter()
                onnx_latencies_ms.append((t_onnx1 - t_onnx0) * 1000.0)

                probs = np.exp(scores - np.max(scores))
                probs /= probs.sum()
                emotion_buffer.append((now, probs))

            while emotion_buffer and (now - emotion_buffer[0][0] > cam.WINDOW_SECONDS):
                emotion_buffer.popleft()

            if emotion_buffer:
                all_probs = np.array([item[1] for item in emotion_buffer])
                avg_probs = np.mean(all_probs, axis=0)
                collected_sec = now - emotion_buffer[0][0]
                is_ready = collected_sec >= (cam.WINDOW_SECONDS - 0.3)

                # Kalibrasyonsuz cikti
                result = uygula_kas_filtreleri(
                    avg_probs,
                    avg_anger_muscle,
                    0.0,
                    avg_sad_muscle,
                    0.0,
                    calibrated=False,
                )
                best_idx = int(np.argmax(result))
                baskin_duygu = cam.EMOTIONS[best_idx]
                baskin_prob = float(result[best_idx])

                # Ilk 5 sn tamamlandiginda otomatik kalibrasyon tabani al
                if is_ready and baseline_probs is None:
                    baseline_probs = avg_probs.copy()
                    baseline_tension = avg_tension
                    baseline_sad_muscle = avg_sad_muscle
                    baseline_anger_muscle = avg_anger_muscle
                    if kalp_bpm is not None:
                        baseline_kalp_bpm = kalp_bpm

                if baseline_probs is not None:
                    cal_raw = cam.kalibrasyon_uygula(avg_probs, baseline_probs)
                    result_cal = uygula_kas_filtreleri(
                        cal_raw,
                        avg_anger_muscle,
                        baseline_anger_muscle,
                        avg_sad_muscle,
                        baseline_sad_muscle,
                        calibrated=True,
                    )
                    best_cal_idx = int(np.argmax(result_cal))
                    baskin_duygu_cal = cam.EMOTIONS[best_cal_idx]
                else:
                    result_cal = result
                    baskin_duygu_cal = baskin_duygu

                if is_ready:
                    karar = cam.durum_belirle(
                        baskin_duygu,
                        gulus_tipi,
                        avg_tension,
                        avg_brow,
                        kalp_bpm,
                        baseline_kalp_bpm,
                        None,
                    )
                    karar_cal = cam.durum_belirle(
                        baskin_duygu_cal,
                        gulus_tipi,
                        avg_tension - baseline_tension,
                        avg_brow,
                        kalp_bpm,
                        baseline_kalp_bpm,
                        None,
                    )

                    if now - last_log_time >= cam.LOG_INTERVAL - 1e-6:
                        win_logs.append(
                            {
                                "Katilimci": participant,
                                "Mesafe": distance,
                                "Video": video_name,
                                "Zaman_sn": round(now, 2),
                                "BaskinDuygu": baskin_duygu,
                                "BaskinDuygu_Kalibreli": baskin_duygu_cal,
                                "Gulus": gulus_tipi,
                                "Gerginlik": round(avg_tension, 3),
                                "Nabiz_BPM": kalp_bpm if kalp_bpm is not None else "Olculuyor",
                                "Iris_Orani": round(iris_orani, 3),
                                "Yuz_Genislik_px": round(face_w, 1),
                                "Tespit_Modu": detect_mode,
                                "Karar": karar,
                                "Karar_Kalibreli": karar_cal,
                            }
                        )
                        last_log_time = now

                    # Gorsel dogrulama icin en iyi temsilci kareyi sec
                    vis_score = 0.0
                    if kafa_duz:
                        vis_score += 2.0
                    if kalp_bpm is not None:
                        vis_score += 3.0
                    if 0.35 * duration_meta <= now <= 0.85 * duration_meta:
                        vis_score += 1.0
                    vis_score += baskin_prob
                    if vis_score > best_vis_score:
                        best_vis_score = vis_score
                        best_vis_frame = kareyi_anotasyonla(
                            frame,
                            participant,
                            distance,
                            landmarks,
                            prev_bbox,
                            baskin_duygu,
                            baskin_prob,
                            karar,
                            kalp_bpm,
                            iris_orani,
                            detect_mode,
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

        t_end = time.perf_counter()
        total_latencies_ms.append((t_end - t_start) * 1000.0)

        if now >= next_sec_t - 1e-6:
            sec_logs.append(
                {
                    "Katilimci": participant,
                    "Mesafe": distance,
                    "Video": video_name,
                    "Zaman_sn": int(round(next_sec_t)),
                    "Yuz_Tespit": 1 if landmarks is not None else 0,
                    "Tespit_Modu": detect_mode,
                    "Kafa_Duz": 1 if kafa_duz else 0,
                    "Yuz_Genislik_px": round(face_w, 1),
                    "Yuz_Yukseklik_px": round(face_h, 1),
                    "BaskinDuygu": baskin_duygu,
                    "BaskinDuygu_Olasilik": round(baskin_prob, 3),
                    "BaskinDuygu_Kalibreli": baskin_duygu_cal,
                    "Gulus": gulus_tipi,
                    "Gerginlik": round(avg_tension, 3),
                    "Nabiz_BPM": kalp_bpm if kalp_bpm is not None else "",
                    "Iris_Orani": round(iris_orani, 3),
                    "Karar": karar,
                    "Karar_Kalibreli": karar_cal,
                    "P_Ofke": round(float(result[0]), 3),
                    "P_Kucumseme": round(float(result[1]), 3),
                    "P_Igrenme": round(float(result[2]), 3),
                    "P_Korku": round(float(result[3]), 3),
                    "P_Mutluluk": round(float(result[4]), 3),
                    "P_Notr": round(float(result[5]), 3),
                    "P_Uzuntu": round(float(result[6]), 3),
                    "P_Saskinlik": round(float(result[7]), 3),
                }
            )
            next_sec_t += 1.0

        frame_idx += 1

    cap.release()

    if frame_idx == 0:
        raise RuntimeError(f"Videodan hic kare okunamadi: {video_path}")

    phys_bpms = [b for b in all_bpm_values if 50 <= b <= 105]
    win_valid_bpms = [
        int(r["Nabiz_BPM"]) for r in win_logs if isinstance(r["Nabiz_BPM"], int)
    ]

    summary = {
        "video": video_name,
        "participant": participant,
        "distance": distance,
        "resolution": f"{width}x{height}",
        "fps": round(fps, 2),
        "total_frames": frame_idx,
        "duration_s": round(frame_idx / fps, 2),
        "baseline_fullframe_det_pct": round(
            (baseline_detected / max(1, baseline_checked)) * 100.0, 1
        ),
        "adaptive_det_pct": round((detected_frames / frame_idx) * 100.0, 1),
        "frontal_pose_pct": round(
            (frontal_frames / max(1, detected_frames)) * 100.0, 1
        ),
        "detect_modes": dict(mode_counts),
        "mean_face_w_px": round(float(np.mean(face_widths)), 1) if face_widths else 0.0,
        "mean_face_h_px": round(float(np.mean(face_heights)), 1) if face_heights else 0.0,
        "mean_det_ms": round(float(np.mean(det_latencies_ms)), 2),
        "mean_onnx_ms": round(float(np.mean(onnx_latencies_ms)), 2) if onnx_latencies_ms else 0.0,
        "mean_total_ms": round(float(np.mean(total_latencies_ms)), 2),
        "effective_fps": round(1000.0 / max(0.01, float(np.mean(total_latencies_ms))), 1),
        "windows_n": len(win_logs),
        "mean_tension": round(float(np.mean(all_tension_values)), 3) if all_tension_values else 0.0,
        "mean_iris": round(float(np.mean(all_iris_values)), 3) if all_iris_values else 0.0,
        "std_iris": round(float(np.std(all_iris_values)), 3) if all_iris_values else 0.0,
        "rppg_valid_win_n": len(win_valid_bpms),
        "rppg_mean_bpm": round(float(np.mean(all_bpm_values)), 1) if all_bpm_values else None,
        "rppg_median_bpm": round(float(np.median(all_bpm_values)), 1) if all_bpm_values else None,
        "rppg_phys_pct": round((len(phys_bpms) / max(1, len(all_bpm_values))) * 100.0, 1)
        if all_bpm_values
        else 0.0,
        "emotions_uncal": dict(Counter(r["BaskinDuygu"] for r in win_logs)),
        "emotions_cal": dict(Counter(r["BaskinDuygu_Kalibreli"] for r in win_logs)),
        "decisions_uncal": dict(Counter(r["Karar"] for r in win_logs)),
        "decisions_cal": dict(Counter(r["Karar_Kalibreli"] for r in win_logs)),
        "smiles": dict(Counter(r["Gulus"] for r in win_logs)),
    }

    return summary, win_logs, sec_logs, best_vis_frame


def mesafe_grubu_ozeti(summaries, win_logs, distance):
    grp_s = [s for s in summaries if s["distance"] == distance]
    grp_w = [w for w in win_logs if w["Mesafe"] == distance]
    tot_f = sum(s["total_frames"] for s in grp_s)
    tot_det = sum(round(s["adaptive_det_pct"] * s["total_frames"] / 100.0) for s in grp_s)
    base_avg = float(np.mean([s["baseline_fullframe_det_pct"] for s in grp_s]))
    bpms = [int(w["Nabiz_BPM"]) for w in grp_w if isinstance(w["Nabiz_BPM"], int)]
    iris_vals = [float(w["Iris_Orani"]) for w in grp_w]
    tens_vals = [float(w["Gerginlik"]) for w in grp_w]

    return {
        "distance": distance,
        "videos_n": len(grp_s),
        "total_frames": tot_f,
        "total_duration_s": round(sum(s["duration_s"] for s in grp_s), 2),
        "baseline_det_mean_pct": round(base_avg, 1),
        "adaptive_det_weighted_pct": round((tot_det / max(1, tot_f)) * 100.0, 1),
        "mean_face_w_px": round(float(np.mean([s["mean_face_w_px"] for s in grp_s])), 1),
        "mean_total_ms": round(float(np.mean([s["mean_total_ms"] for s in grp_s])), 2),
        "mean_effective_fps": round(float(np.mean([s["effective_fps"] for s in grp_s])), 1),
        "windows_n": len(grp_w),
        "rppg_win_valid_pct": round((len(bpms) / max(1, len(grp_w))) * 100.0, 1),
        "rppg_win_mean_bpm": round(float(np.mean(bpms)), 1) if bpms else None,
        "iris_mean": round(float(np.mean(iris_vals)), 3) if iris_vals else 0.0,
        "iris_std": round(float(np.std(iris_vals)), 3) if iris_vals else 0.0,
        "tension_mean": round(float(np.mean(tens_vals)), 3) if tens_vals else 0.0,
        "emotions_uncal": dict(Counter(w["BaskinDuygu"] for w in grp_w)),
        "emotions_cal": dict(Counter(w["BaskinDuygu_Kalibreli"] for w in grp_w)),
        "decisions_uncal": dict(Counter(w["Karar"] for w in grp_w)),
        "decisions_cal": dict(Counter(w["Karar_Kalibreli"] for w in grp_w)),
    }


def main():
    os.makedirs(OUT_DIR, exist_ok=True)

    emotion_session = ort.InferenceSession(
        cam.download(cam.EMOTION_URL), providers=["CPUExecutionProvider"]
    )
    input_name = emotion_session.get_inputs()[0].name
    lm_path = cam.download(cam.LANDMARKER_URL)

    adaptive_opts = vision.FaceLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=lm_path),
        output_face_blendshapes=True,
        num_faces=1,
        min_face_detection_confidence=0.3,
        min_face_presence_confidence=0.3,
    )
    baseline_opts = vision.FaceLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=lm_path),
        output_face_blendshapes=True,
        num_faces=1,
        min_face_detection_confidence=0.5,
        min_face_presence_confidence=0.5,
    )

    adaptive_landmarker = vision.FaceLandmarker.create_from_options(adaptive_opts)
    baseline_landmarker = vision.FaceLandmarker.create_from_options(baseline_opts)
    haar_cascade = cv2.CascadeClassifier(
        cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    )

    all_summaries = []
    all_win_logs = []
    all_sec_logs = []
    vis_tiles = {}

    try:
        for video_name, participant, distance in VIDEOS:
            print(f"Isleniyor: {video_name} ({participant}, {distance}) ...")
            summary, win_logs, sec_logs, vis_frame = videoyu_isle(
                video_name,
                participant,
                distance,
                emotion_session,
                input_name,
                adaptive_landmarker,
                baseline_landmarker,
                haar_cascade,
            )
            all_summaries.append(summary)
            all_win_logs.extend(win_logs)
            all_sec_logs.extend(sec_logs)
            vis_tiles[(participant, distance)] = vis_frame
            print(
                f"  -> Tamamlandi | BaseDet: %{summary['baseline_fullframe_det_pct']} | "
                f"AdapDet: %{summary['adaptive_det_pct']} | FaceW: {summary['mean_face_w_px']}px | "
                f"CPU: {summary['mean_total_ms']}ms ({summary['effective_fps']} FPS) | "
                f"Win: {summary['windows_n']}"
            )
    finally:
        adaptive_landmarker.close()
        baseline_landmarker.close()

    # 1. video_emotion_windows.csv
    win_csv = os.path.join(OUT_DIR, "video_emotion_windows.csv")
    if all_win_logs:
        with open(win_csv, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(all_win_logs[0].keys()))
            writer.writeheader()
            writer.writerows(all_win_logs)

    # 2. video_timeline_1s.csv
    sec_csv = os.path.join(OUT_DIR, "video_timeline_1s.csv")
    if all_sec_logs:
        with open(sec_csv, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(all_sec_logs[0].keys()))
            writer.writeheader()
            writer.writerows(all_sec_logs)

    # 3. video_summary_table.csv
    ozet_csv = os.path.join(OUT_DIR, "video_summary_table.csv")
    flat_rows = []
    for s in all_summaries:
        flat_rows.append(
            {
                "Katilimci": s["participant"],
                "Mesafe": s["distance"],
                "Video": s["video"],
                "Sure_sn": s["duration_s"],
                "Kare": s["total_frames"],
                "Ortalama_Yuz_px": f"{s['mean_face_w_px']}x{s['mean_face_h_px']}",
                "Orijinal_Tespit_Yuzde": s["baseline_fullframe_det_pct"],
                "Uyarlamali_Tespit_Yuzde": s["adaptive_det_pct"],
                "Kafa_Duz_Yuzde": s["frontal_pose_pct"],
                "Islem_Suresi_ms": s["mean_total_ms"],
                "Efektif_FPS": s["effective_fps"],
                "Pencere_5sn": s["windows_n"],
                "Ortalama_Gerginlik": s["mean_tension"],
                "Ortalama_Iris": s["mean_iris"],
                "Ortalama_Nabiz_BPM": s["rppg_mean_bpm"] if s["rppg_mean_bpm"] is not None else "",
                "Fizyolojik_Nabiz_Yuzde": s["rppg_phys_pct"],
                "Duygular_Kalibresiz": json.dumps(s["emotions_uncal"], ensure_ascii=False),
                "Duygular_Kalibreli": json.dumps(s["emotions_cal"], ensure_ascii=False),
                "Kararlar_Kalibresiz": json.dumps(s["decisions_uncal"], ensure_ascii=False),
                "Kararlar_Kalibreli": json.dumps(s["decisions_cal"], ensure_ascii=False),
            }
        )
    with open(ozet_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(flat_rows[0].keys()))
        writer.writeheader()
        writer.writerows(flat_rows)

    # 4. video_analysis_summary.json
    group_70 = mesafe_grubu_ozeti(all_summaries, all_win_logs, "70cm")
    group_150 = mesafe_grubu_ozeti(all_summaries, all_win_logs, "1.5-2m")
    ozet_json = os.path.join(OUT_DIR, "video_analysis_summary.json")
    with open(ozet_json, "w", encoding="utf-8") as f:
        json.dump(
            {
                "per_video": all_summaries,
                "distance_groups": {"70cm": group_70, "1.5-2m": group_150},
            },
            f,
            ensure_ascii=False,
            indent=2,
        )

    # 5. video_ornek_kareler.png (2x3 montaj: ust 70cm, alt 1.5-2m)
    tile_w, tile_h = 360, 640
    rows = []
    for dist in ("70cm", "1.5-2m"):
        cols = []
        for part in ("P1", "P2", "P3"):
            frm = vis_tiles.get((part, dist))
            if frm is None:
                frm = np.zeros((1920, 1080, 3), dtype=np.uint8)
                cv2.putText(
                    frm,
                    f"{part} {dist}: Hazir Pencere Yok",
                    (60, 960),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1.4,
                    (0, 0, 255),
                    3,
                )
            cols.append(cv2.resize(frm, (tile_w, tile_h), interpolation=cv2.INTER_AREA))
        rows.append(np.hstack(cols))
    montage = np.vstack(rows)
    cv2.imwrite(os.path.join(OUT_DIR, "multi_distance_verification_grid.png"), montage)

    print("\nTum ciktilar kaydedildi:", OUT_DIR)
    print("70cm ozet:", json.dumps(group_70, ensure_ascii=False))
    print("1.5-2m ozet:", json.dumps(group_150, ensure_ascii=False))


if __name__ == "__main__":
    main()
