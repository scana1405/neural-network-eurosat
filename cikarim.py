"""Eğitilmiş modelleri veri setine ihtiyaç duymadan yükleme ve tahmin."""
from pathlib import Path

import numpy as np
from PIL import Image
import torch

from model import cihaz_sec, girdi_hazirla, model_olustur, normalize_et
from veri import SINIFLAR, SINIF_ADLARI


def modeli_yukle(yol, cihaz="auto"):
    yol = Path(yol)
    if not yol.is_file():
        raise FileNotFoundError(f"Model bulunamadı: {yol}")
    hedef = cihaz_sec(cihaz)
    kayit = torch.load(yol, map_location="cpu", weights_only=True)
    siniflar = kayit.get("siniflar", list(SINIFLAR))
    if siniflar != list(SINIFLAR):
        raise ValueError("Modelin sınıf sırası desteklenen EuroSAT sırasıyla uyuşmuyor.")
    model = model_olustur(kayit["ayar"])
    model.load_state_dict(kayit["agirliklar"], strict=True)
    model.to(hedef).eval()
    return model, kayit, hedef


def goruntu_hazirla(goruntu, yeniden_boyutlandir=False):
    resim = goruntu.convert("RGB")
    if resim.size != (64, 64):
        if not yeniden_boyutlandir:
            raise ValueError("Model 64×64 görüntü bekler. Yeniden boyutlandırmayı açıkça seçin.")
        resim = resim.resize((64, 64), Image.Resampling.BILINEAR)
    return np.asarray(resim, dtype=np.uint8).transpose(2, 0, 1)[None].copy()


def tahmin_et(goruntu, model, kayit, cihaz, yeniden_boyutlandir=False):
    x = girdi_hazirla(goruntu_hazirla(goruntu, yeniden_boyutlandir), kayit["ayar"])
    with torch.inference_mode():
        olasiliklar = model(normalize_et(x.to(cihaz), *kayit["istatistik"])).softmax(1)[0].cpu()
    return [{"sinif": SINIFLAR[i], "turkce": SINIF_ADLARI[SINIFLAR[i]],
             "softmax_skoru": float(olasiliklar[i])}
            for i in olasiliklar.argsort(descending=True).tolist()]
