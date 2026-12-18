import csv
import glob
import os
import cv2
import numpy as np

# =====================================================================
# AYARLAR
# =====================================================================
FOLDER = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(FOLDER)
DATA_DIR = os.path.join(PROJECT_ROOT, "data", "thermal_dataset_uwstf")
OUT_CSV = os.path.join(PROJECT_ROOT, "data", "thermal_uwstf_results.csv")

# "manuel": Her gorselde 4 noktaya (Alin, Burun, Sol Goz Pinari, Sag Goz Pinari) tiklarsin (En dogru)
# "otomatik": Yuz ortalanmis/kirpilmis gorsellerde sabit yuz oranlariyla tum klasoru toplu tarar
MOD = "otomatik"

NOKTA_SIRASI = ["alin", "burun", "sol_goz_pinari", "sag_goz_pinari"]


def goruntuleri_bul(ana_klasor):
    uzantilar = ("*.jpg", "*.jpeg", "*.png", "*.bmp")
    dosyalar = []
    for kok, _, _ in os.walk(ana_klasor):
        for u in uzantilar:
            dosyalar.extend(glob.glob(os.path.join(kok, u)))
    return sorted(dosyalar)


def sicaklik_kanali_al(img):
    """
    White-hot gri gorsellerde direkt gri degeri alir.
    Renkli (Ironbow vb.) gorsellerde kirmizi+yesil agirlikli goreli isi haritasi cikarir.
    """
    if len(img.shape) == 2:
        return img.astype(np.float32)
    b, g, r = cv2.split(img.astype(np.float32))
    # Gri tonlamaliysa (R == G == B) direkt tek kanali dondur
    if np.mean(np.abs(r - b)) < 5.0:
        return r
    # Renkli termal palette (mavi=soguk, kirmizi/sari/beyaz=sicak) goreli isi skoru
    return (0.55 * r) + (0.40 * g) + (0.05 * b)


def bolge_ortalamasi(isi_matrisi, x, y, yaricap=3):
    h, w = isi_matrisi.shape[:2]
    x = int(np.clip(x, yaricap, w - yaricap - 1))
    y = int(np.clip(y, yaricap, h - yaricap - 1))
    return float(np.mean(isi_matrisi[y - yaricap : y + yaricap + 1, x - yaricap : x + yaricap + 1]))


def termal_indeks_hesapla(isi_matrisi, noktalar):
    """Ana kodundaki (CameraV3.py) termal stres indeksi formulu."""
    okuma = {ad: bolge_ortalamasi(isi_matrisi, px, py) for ad, (px, py) in noktalar.items()}
    goz_pinari_ort = (okuma["sol_goz_pinari"] + okuma["sag_goz_pinari"]) / 2.0
    indeks = (goz_pinari_ort - okuma["burun"]) + (okuma["alin"] - okuma["burun"]) * 0.5
    return okuma, indeks


def manuel_nokta_sec(img, pencere_adi):
    """Ekranda 4 noktaya tiklatir: 1-Alin, 2-Burun, 3-Sol Goz Pinari, 4-Sag Goz Pinari."""
    secilenler = []
    olcek = max(1.0, 500.0 / max(img.shape[:2]))
    goster = cv2.resize(img, None, fx=olcek, fy=olcek, interpolation=cv2.INTER_NEAREST)

    def tikla(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN and len(secilenler) < 4:
            secilenler.append((int(x / olcek), int(y / olcek)))

    cv2.namedWindow(pencere_adi)
    cv2.setMouseCallback(pencere_adi, tikla)

    while True:
        tuval = goster.copy()
        for i, (ox, oy) in enumerate(secilenler):
            gx, gy = int(ox * olcek), int(oy * olcek)
            cv2.circle(tuval, (gx, gy), 5, (0, 255, 0), -1)
            cv2.putText(tuval, str(i + 1), (gx + 6, gy - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)

        if len(secilenler) < 4:
            mesaj = f"Tikla ({len(secilenler)+1}/4): {NOKTA_SIRASI[len(secilenler)]} | Gec: 's', Cikis: 'q'"
        else:
            mesaj = "Tamamlandi! Onay: 'Enter/Space' | Sifirla: 'r' | Cikis: 'q'"

        cv2.putText(tuval, mesaj, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 2)
        cv2.imshow(pencere_adi, tuval)

        key = cv2.waitKey(20) & 0xFF
        if key == ord("q"):
            return "QUIT"
        if key == ord("s"):
            return None
        if key == ord("r"):
            secilenler.clear()
        if len(secilenler) == 4 and key in (13, 32):  # Enter veya Space
            return dict(zip(NOKTA_SIRASI, secilenler))


def otomatik_nokta_tahmini(img):
    """Yuz ortalanmis termal gorsellerde yaklasik anatomik oranlarla 4 bolge secer."""
    h, w = img.shape[:2]
    return {
        "alin": (int(w * 0.50), int(h * 0.25)),
        "burun": (int(w * 0.50), int(h * 0.58)),
        "sol_goz_pinari": (int(w * 0.41), int(h * 0.43)),
        "sag_goz_pinari": (int(w * 0.59), int(h * 0.43)),
    }


def main():
    dosyalar = goruntuleri_bul(DATA_DIR)
    if not dosyalar:
        print(f"Hata: '{DATA_DIR}' klasorunde gorsel bulunamadi.")
        print("UWSTF.zip dosyasini bu klasorun icine acip tekrar calistir.")
        return

    print(f"Toplam {len(dosyalar)} termal goruntu bulundu. Mod: {MOD}")
    sonuclar = []

    for yol in dosyalar:
        duygu = os.path.basename(os.path.dirname(yol))
        img = cv2.imread(yol)
        if img is None:
            continue

        isi = sicaklik_kanali_al(img)
        if MOD == "manuel":
            noktalar = manuel_nokta_sec(img, f"Termal Test - {duygu}")
            if noktalar == "QUIT":
                break
            if noktalar is None:
                continue
        else:
            noktalar = otomatik_nokta_tahmini(img)

        okuma, indeks = termal_indeks_hesapla(isi, noktalar)
        sonuclar.append(
            {
                "Dosya": os.path.basename(yol),
                "Duygu": duygu,
                "Alin": round(okuma["alin"], 2),
                "Burun": round(okuma["burun"], 2),
                "Sol_Goz": round(okuma["sol_goz_pinari"], 2),
                "Sag_Goz": round(okuma["sag_goz_pinari"], 2),
                "Termal_Stres_Indeksi": round(indeks, 2),
            }
        )

    cv2.destroyAllWindows()

    if not sonuclar:
        print("Kaydedilecek sonuc olusmadi.")
        return

    with open(OUT_CSV, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=sonuclar[0].keys())
        writer.writeheader()
        writer.writerows(sonuclar)

    print(f"\nKaydedildi: {OUT_CSV} ({len(sonuclar)} gorsel)")
    print("\n--- DUYGULARA GORE ORTALAMA TERMAL STRES INDEKSI ---")
    gruplar = {}
    for s in sonuclar:
        gruplar.setdefault(s["Duygu"], []).append(s["Termal_Stres_Indeksi"])
    for duygu, degerler in sorted(gruplar.items()):
        print(f"{duygu:15s} | n={len(degerler):3d} | Ort={np.mean(degerler):+6.2f} | Std={np.std(degerler):5.2f}")


if __name__ == "__main__":
    main()