"""Sunumdaki EuroSAT örneklerini gerçek engel tahmini ve A* ile çalıştırır."""

from functools import lru_cache
from io import BytesIO
from pathlib import Path
import base64

import numpy as np
from PIL import Image
from scipy.ndimage import distance_transform_edt

from engel_degerlendir import maske_metrikleri
from eurosat_analizi import analiz_et, nokta_oner, rota_hesapla


ORNEKLER = {
    "Industrial_2111": ("Sanayi · Depo ve açık zemin", "v2"),
    "Industrial_2395": ("Sanayi · Binalar arası geçiş", "v2"),
    "Industrial_625": ("Sanayi · Yol ve çatı", "v2"),
    "Industrial_2440": ("Sanayi · Sık yapılaşma", "v2"),
    "Industrial_1476": ("Sanayi · Büyük çatılar", "v3"),
    "Highway_2159": ("Karayolu · Açık koridor", "v3"),
    "Highway_2279": ("Karayolu · Yol ve çevresi", "v3"),
    "River_1949": ("Nehir · Kıyı boyunca", "v3"),
    "River_2007": ("Nehir · Dar açık alan", "v3"),
    "SeaLake_1891": ("Su · Kapalı hedef", "v3"),
}


def _katman(renkler):
    rgba = np.zeros((64, 64, 4), dtype=np.uint8)
    for maske, renk in renkler:
        rgba[maske] = renk
    buf = BytesIO()
    Image.fromarray(rgba).save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


class RotaDemo:
    def __init__(self, kok, model, kayit, cihaz):
        self.ornek_koku = Path(kok) / "ornekler"
        self.model = model, kayit, cihaz

    @lru_cache(maxsize=len(ORNEKLER))
    def _ornek(self, kimlik):
        if kimlik not in ORNEKLER:
            raise ValueError("Listeden bir demo örneği seçin.")
        baslik, referans_grubu = ORNEKLER[kimlik]
        gorsel = self.ornek_koku / "eurosat_rastgele" / f"{kimlik}.jpg"
        ref_dizin = "yapi_referanslari" if referans_grubu == "v2" else "yapi_referanslari_v3"
        with Image.open(gorsel) as resim:
            analiz = analiz_et(resim, *self.model)
        with Image.open(self.ornek_koku / ref_dizin / f"{kimlik}_referans.png") as png:
            referans = np.asarray(png.convert("L"))

        engel = analiz.engel
        fp = (referans == 0) & engel
        fn = (referans == 255) & ~engel
        metrik = maske_metrikleri(engel, referans)
        if not (metrik["tp"] + metrik["fn"]):
            kapsam = "İşaretler yalnızca açık alanlarda."
        elif not (metrik["tn"] + metrik["fp"]):
            kapsam = "İşaretler yalnızca engel alanlarında."
        else:
            kapsam = "Açık alan ve engel işaretleri birlikte."

        # Nehir örneğinin hazır noktaları aynı kıyıda. Canlı rota yalnızca tahminle hesaplanır.
        a, b = ((60, 55), (42, 30)) if kimlik == "River_1949" else (
            nokta_oner(~engel) or ((12, 36), (48, 36))
        )
        kapali = engel & (referans == 255)
        if not kapali.any():
            kapali = engel
        kapali_b = None
        if kapali.any():
            y, x = np.unravel_index(distance_transform_edt(kapali).argmax(), kapali.shape)
            kapali_b = [int(x), int(y)]

        bilgi = {
            "kimlik": kimlik, "baslik": baslik, "a": a, "b": b, "kapali_b": kapali_b,
            "gorsel": "data:image/jpeg;base64," + base64.b64encode(gorsel.read_bytes()).decode("ascii"),
            "maske": _katman([(engel, (244, 47, 72, 137))]),
            "hatalar": _katman([(fp, (255, 167, 43, 255)), (fn, (51, 225, 255, 255))]),
            "metrik": metrik, "kapsam": kapsam,
        }
        return analiz, bilgi

    def ornek_bilgisi(self, kimlik):
        analiz, bilgi = self._ornek(kimlik)
        return {**bilgi, "rota": self._hesapla(analiz, bilgi["a"], bilgi["b"])}

    def rota(self, kimlik, a, b):
        analiz, _ = self._ornek(kimlik)
        return self._hesapla(analiz, a, b)

    @staticmethod
    def _hesapla(analiz, a, b):
        sonuc, _ = rota_hesapla(analiz, a, b)
        if sonuc["durum"] == "nokta_kapali":
            sonuc["aciklama"] = sonuc["aciklama"].replace(
                "Açık bir nokta seç veya elle düzelt.", "Haritada açık bir nokta seçin."
            )
        alanlar = ("durum", "aciklama", "rota", "uzunluk_piksel", "arazi_maliyeti")
        return {alan: sonuc[alan] for alan in alanlar if alan in sonuc}
