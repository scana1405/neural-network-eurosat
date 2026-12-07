"""Dino Atlas sunumunu ve canlı model tahmin API'sini sunar.

Kullanım: python sunum/sunucu.py [--tarayici]
Sunum adresi: http://localhost:8088
"""
import argparse
import base64
import io
import json
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import random
import sys
import time
import urllib.parse
import webbrowser

import numpy as np
from PIL import Image
import tifffile
import torch

KOK = Path(__file__).resolve().parent.parent
if str(KOK) not in sys.path:
    sys.path.insert(0, str(KOK))

from cikarim import modeli_yukle as rgb_modeli_yukle, tahmin_et as rgb_tahmin_et
from multispektral.model_ms import model_olustur_ms, normalize_ms
from multispektral.veri_ms import (
    NIR_RG_INDEKSLERI, RGB_INDEKSLERI,
    SINIFLAR, SINIF_ADLARI, gorsel_hazirla,
)
from sunum.rota_demo import ORNEKLER, RotaDemo

SUNUM_DIR = KOK / "sunum"
DEMO_ORNEKLERI = SUNUM_DIR / "demo_ornekleri"
PORT = 8088

# Modelleri başlangıçta bir kez belleğe yükle (anlık tahmin için)
print("Modeller belleğe yükleniyor...", flush=True)
_MS_KAYIT = torch.load(
    KOK / "sonuclar/multispektral/residual_yok/en_iyi_model.pt",
    map_location="cpu", weights_only=True,
)
_MS_MODEL = model_olustur_ms(_MS_KAYIT["ayar"])
_MS_MODEL.load_state_dict(_MS_KAYIT["agirliklar"])
_MS_MODEL.eval()
_MS_ORT, _MS_SP = _MS_KAYIT["istatistik"]

_RGB_MODEL, _RGB_KAYIT, _RGB_CIHAZ = rgb_modeli_yukle(KOK / "sonuclar/cnn/en_iyi_model.pt", "cpu")
_ROTA_DEMO = RotaDemo(KOK, _RGB_MODEL, _RGB_KAYIT, _RGB_CIHAZ)
print("Hazır! 13-Bant SE-CNN (%97,93) ve RGB CNN (%97,15) yüklendi.", flush=True)


def _img_to_b64(pil_img):
    buf = io.BytesIO()
    pil_img.save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def _tahmin_13bant(arr_hwc):
    """(H, W, 13) veya (13, H, W) dizisinden 13-Bant SE-CNN tahmini üretir."""
    if arr_hwc.ndim != 3:
        raise ValueError(f"3 boyutlu görüntü bekleniyor, gelen: {arr_hwc.shape}")
    if arr_hwc.shape[2] == 13:
        ms = arr_hwc.transpose(2, 0, 1).astype(np.float32)
    elif arr_hwc.shape[0] == 13:
        ms = arr_hwc.astype(np.float32)
    else:
        raise ValueError(f"13 bantlı TIFF bekleniyor, gelen boyut: {arr_hwc.shape}")

    # Gerekirse 64x64'e yeniden boyutlandır
    if ms.shape[1:] != (64, 64):
        x_t = torch.from_numpy(ms)[None]
        ms = torch.nn.functional.interpolate(x_t, size=(64, 64), mode="bilinear", align_corners=False)[0].numpy()

    t0 = time.perf_counter()
    x = normalize_ms(torch.from_numpy(ms)[None], _MS_ORT, _MS_SP)
    with torch.inference_mode():
        probs = _MS_MODEL(x).softmax(1)[0].numpy()
    ms_sure = (time.perf_counter() - t0) * 1000.0

    entropi = float(-np.sum(probs * np.log(np.clip(probs, 1e-12, 1.0))))
    sirali = np.argsort(probs)[::-1][:5]
    top5 = [
        {"sinif": SINIFLAR[i], "ad_tr": SINIF_ADLARI[SINIFLAR[i]], "yuzde": round(float(100 * probs[i]), 2)}
        for i in sirali
    ]

    rgb_arr = (gorsel_hazirla(ms, RGB_INDEKSLERI) * 255).astype(np.uint8)
    nir_arr = (gorsel_hazirla(ms, NIR_RG_INDEKSLERI) * 255).astype(np.uint8)
    rgb_im = Image.fromarray(rgb_arr).resize((256, 256), Image.Resampling.NEAREST)
    nir_im = Image.fromarray(nir_arr).resize((256, 256), Image.Resampling.NEAREST)

    return {
        "model": "13-Bant SE-CNN (En İyi Model · %97,93)",
        "kanal": 13,
        "sure_ms": round(ms_sure, 1),
        "entropi": round(entropi, 3),
        "en_iyi": top5[0],
        "top5": top5,
        "onizleme_rgb": _img_to_b64(rgb_im),
        "onizleme_nir": _img_to_b64(nir_im),
    }


def _tahmin_rgb(pil_img):
    """Herhangi bir RGB (.jpg/.png) görüntüsünden Sade RGB CNN tahmini üretir."""
    rgb = pil_img.convert("RGB")
    im64 = rgb.resize((64, 64), Image.Resampling.BILINEAR)
    t0 = time.perf_counter()
    sonuclar = rgb_tahmin_et(im64, _RGB_MODEL, _RGB_KAYIT, _RGB_CIHAZ)
    ms_sure = (time.perf_counter() - t0) * 1000.0

    # cikarim.tahmin_et dönüşünü standartlaştır
    olasiliklar = []
    for s in sonuclar:
        ad = s["sinif"]
        p = float(s["softmax_skoru"])
        olasiliklar.append((ad, p))
    olasiliklar.sort(key=lambda x: x[1], reverse=True)
    probs = np.array([p for _, p in olasiliklar], dtype=np.float64)
    entropi = float(-np.sum(probs * np.log(np.clip(probs, 1e-12, 1.0))))
    top5 = [
        {"sinif": ad, "ad_tr": SINIF_ADLARI.get(ad, ad), "yuzde": round(100 * p, 2)}
        for ad, p in olasiliklar[:5]
    ]
    prev = im64.resize((256, 256), Image.Resampling.NEAREST)
    return {
        "model": "Sade RGB CNN (%97,15 · 3 Kanal)",
        "kanal": 3,
        "sure_ms": round(ms_sure, 1),
        "entropi": round(entropi, 3),
        "en_iyi": top5[0],
        "top5": top5,
        "onizleme_rgb": _img_to_b64(prev),
        "onizleme_nir": None,
    }


def _rastgele_test_tahmini():
    ornekler = [
        yol for yol in sorted(DEMO_ORNEKLERI.glob("*.tif"))
        if yol.is_file() and yol.stem.partition("_")[0] in SINIFLAR
    ]
    if not ornekler:
        raise FileNotFoundError("Sunumun 13 bantlı örnekleri eksik.")

    secilen = random.choice(ornekler)
    gercek_sinif = secilen.stem.partition("_")[0]
    sonuc = _tahmin_13bant(tifffile.imread(secilen))
    sonuc.update(dosya=secilen.name, gercek_sinif=gercek_sinif,
                 gercek_tr=SINIF_ADLARI[gercek_sinif])
    return sonuc


class SunumHandler(SimpleHTTPRequestHandler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=str(SUNUM_DIR), **kwargs)

    def _json_cevap(self, durum, veri):
        govde = json.dumps(veri, ensure_ascii=False).encode("utf-8")
        self.send_response(durum)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(govde)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("Access-Control-Allow-Origin", "*")
        self.end_headers()
        self.wfile.write(govde)

    def do_OPTIONS(self):
        self.send_response(204)
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type, X-Filename")
        self.end_headers()

    def do_GET(self):
        parsed = urllib.parse.urlparse(self.path)
        if parsed.path == "/api/rota-ornekleri":
            return self._json_cevap(200, {"ornekler": [{"kimlik": kod, "ad": veri[0]}
                                                       for kod, veri in ORNEKLER.items()]})
        if parsed.path in ("/api/rota-ornek", "/api/rota"):
            try:
                parametreler = urllib.parse.parse_qs(parsed.query)
                kimlik = parametreler.get("ornek", [""])[0]
                if parsed.path == "/api/rota-ornek":
                    sonuc = _ROTA_DEMO.ornek_bilgisi(kimlik)
                else:
                    ax, ay, bx, by = (int(parametreler[ad][0]) for ad in ("ax", "ay", "bx", "by"))
                    sonuc = _ROTA_DEMO.rota(kimlik, (ax, ay), (bx, by))
                return self._json_cevap(200, sonuc)
            except (KeyError, ValueError):
                return self._json_cevap(400, {"hata": "Geçerli bir örnek ve A–B koordinatları seçin."})
            except OSError as exc:
                print(f"Rota örneği yüklenemedi: {exc}", file=sys.stderr, flush=True)
                return self._json_cevap(503, {"hata": "Rota örneği yüklenemedi. Sunum dosyalarını kontrol edin."})

        if parsed.path == "/api/durum":
            return self._json_cevap(200, {"hazir": True, "modeller": ["13-Bant SE-CNN", "RGB CNN"]})

        if parsed.path == "/api/rastgele-test":
            try:
                sonuc = _rastgele_test_tahmini()
                return self._json_cevap(200, sonuc)
            except FileNotFoundError:
                return self._json_cevap(503, {"hata": "Demo örnekleri eksik. Deponun sunum/demo_ornekleri klasörüyle birlikte eksiksiz kopyalandığını kontrol edin."})
            except Exception as exc:
                print(f"Rastgele demo tahmini başarısız: {exc}", file=sys.stderr, flush=True)
                return self._json_cevap(500, {"hata": "Demo örneği işlenemedi. Başka bir örnek deneyin."})

        return super().do_GET()

    def do_POST(self):
        parsed = urllib.parse.urlparse(self.path)
        if parsed.path != "/api/tahmin":
            return self._json_cevap(404, {"hata": "Bilinmeyen uç nokta."})
        try:
            uzunluk = int(self.headers.get("Content-Length", "0"))
            if uzunluk <= 0 or uzunluk > 25 * 1024 * 1024:
                return self._json_cevap(400, {"hata": "Geçersiz dosya boyutu (maks 25 MB)."})
            ham = self.rfile.read(uzunluk)
            dosya_adi = urllib.parse.unquote(self.headers.get("X-Filename", "yuklenen.png"))
            uzanti = Path(dosya_adi).suffix.lower()

            if uzanti in (".tif", ".tiff"):
                arr = tifffile.imread(io.BytesIO(ham))
                if arr.ndim == 3 and (arr.shape[2] == 13 or arr.shape[0] == 13):
                    sonuc = _tahmin_13bant(arr)
                else:
                    # 3 kanallı RGB TIFF gelirse RGB CNN ile çalıştır
                    sonuc = _tahmin_rgb(Image.fromarray(arr.astype(np.uint8)))
            else:
                im = Image.open(io.BytesIO(ham))
                sonuc = _tahmin_rgb(im)

            sonuc["dosya"] = dosya_adi
            # Eğer dosya adında bilinen bir EuroSAT sınıf adı geçiyorsa gerçek etiketi de bildir
            for s in SINIFLAR:
                if f"_{s}" in dosya_adi or dosya_adi.startswith(s + "_"):
                    sonuc["gercek_sinif"] = s
                    sonuc["gercek_tr"] = SINIF_ADLARI[s]
                    break
            return self._json_cevap(200, sonuc)
        except Exception as exc:
            return self._json_cevap(400, {"hata": f"Görüntü işlenemedi: {exc}"})

    def log_message(self, fmt, *args):
        # Sadece API isteklerini kısa logla
        if args and "/api/" in str(args[0]):
            print(f"[API] {args[0]}", flush=True)


def main():
    secenekler = argparse.ArgumentParser(description=__doc__)
    secenekler.add_argument("--tarayici", action="store_true", help="Sunumu tarayıcıda aç.")
    ayarlar = secenekler.parse_args()
    # Küçük demo görüntülerinde CPU iş parçacığı yükünü sınırla.
    torch.set_num_threads(min(4, torch.get_num_threads()))
    sunucu = ThreadingHTTPServer(("127.0.0.1", PORT), SunumHandler)
    adres = f"http://localhost:{PORT}"
    print(f"Dino Atlas Sunumu hazır -> {adres}", flush=True)
    print("Canlı demolar için Slayt 26–27'ye gidin. Durdurmak için Ctrl+C.", flush=True)
    if ayarlar.tarayici:
        webbrowser.open(adres, new=2)
    try:
        sunucu.serve_forever()
    except KeyboardInterrupt:
        print("\nSunucu kapatıldı.")


if __name__ == "__main__":
    main()
