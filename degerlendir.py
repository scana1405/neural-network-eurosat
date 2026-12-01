"""Kaydedilmiş modeli sabit TEST bölmesinde değerlendirir; eğitim yapmaz."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import platform

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import ConfusionMatrixDisplay, classification_report, confusion_matrix

import veri
from cikarim import modeli_yukle
from model import DENEYLER, girdi_hazirla, normalize_et


def degerlendir(deney, cikti=None, cihaz="auto", model_yolu=None):
    klasor = veri.KOK / "sonuclar" / deney
    model_yolu = Path(model_yolu) if model_yolu else klasor / "en_iyi_model.pt"
    model, kayit, cihaz = modeli_yukle(model_yolu, cihaz)
    x, y = veri.yukle("test")
    ham = x
    x = girdi_hazirla(x, kayit["ayar"])
    with torch.inference_mode():
        skorlar = torch.cat([
            model(normalize_et(grup.to(cihaz), *kayit["istatistik"])).softmax(1).cpu()
            for grup in x.split(128)
        ]).numpy()
    tahmin = skorlar.argmax(1)
    siniflar = veri.siniflari_bul()
    etiketler = list(range(len(siniflar)))
    rapor = f"Test doğruluğu: %{100 * (tahmin == y).mean():.2f}\n\n"
    rapor += classification_report(y, tahmin, labels=etiketler, target_names=siniflar, digits=3, zero_division=0)
    hedef = Path(cikti) if cikti else klasor
    hedef.mkdir(parents=True, exist_ok=True)
    (hedef / "test_raporu.txt").write_text(rapor, encoding="utf-8")
    matris = confusion_matrix(y, tahmin, labels=etiketler)
    sonuc = {
        "deney": deney, "dogruluk": float((tahmin == y).mean()),
        "dogru": int((tahmin == y).sum()), "yanlis": int((tahmin != y).sum()),
        "test_sayisi": len(y), "en_iyi_epoch": kayit["tur"],
        "parametre_sayisi": sum(t.numel() for t in model.parameters()),
        "siniflar": siniflar, "karisiklik_matrisi": matris.tolist(),
        "rapor": classification_report(y, tahmin, labels=etiketler, target_names=siniflar, output_dict=True, zero_division=0),
        "model_sha256": hashlib.sha256(model_yolu.read_bytes()).hexdigest(),
        "bolme_sha256": hashlib.sha256(veri.BOLME_DOSYASI.read_bytes()).hexdigest(),
        "ortam": {"python": platform.python_version(), "torch": str(torch.__version__), "numpy": np.__version__, "cihaz": str(cihaz)},
    }
    (hedef / "metrikler.json").write_text(json.dumps(sonuc, ensure_ascii=False, indent=2), encoding="utf-8")
    with (hedef / "tahminler.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["dosya", "gercek", "tahmin", "softmax_skoru", "dogru"])
        for ad, gercek, t, skor in zip(veri.bolmeyi_hazirla()["test"], y, tahmin, skorlar.max(1)):
            w.writerow([ad, siniflar[gercek], siniflar[t], float(skor), bool(gercek == t)])
    fig, ax = plt.subplots(figsize=(9, 8))
    ConfusionMatrixDisplay(matris, display_labels=siniflar).plot(xticks_rotation=45, cmap="Blues", ax=ax, colorbar=False)
    ax.set_title(f"Karışıklık matrisi ({deney})")
    ax.set_xlabel("Tahmin")
    ax.set_ylabel("Gerçek")
    fig.tight_layout()
    fig.savefig(hedef / "karisiklik_matrisi.png", dpi=160)
    plt.close(fig)
    yanlislar = np.flatnonzero(y != tahmin)[:8]
    if len(yanlislar):
        fig, axes = plt.subplots(2, 4, figsize=(13, 7))
        for ax in axes.flat:
            ax.axis("off")
        for ax, i in zip(axes.flat, yanlislar):
            ax.imshow(ham[i].transpose(1, 2, 0))
            ax.set_title(f"Gerçek: {siniflar[y[i]]}\nTahmin: {siniflar[tahmin[i]]}", fontsize=9)
        fig.suptitle("Test sırasındaki ilk 8 yanlış sınıflandırma")
        fig.tight_layout()
        fig.savefig(hedef / "yanlis_ornekler.png", dpi=170)
        plt.close(fig)
    print(rapor, flush=True)
    return sonuc


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("deney", choices=list(DENEYLER), nargs="?", default="cnn")
    p.add_argument("--cikti", type=Path)
    p.add_argument("--model", type=Path, help="Yeni eğitimden gelen en_iyi_model.pt")
    p.add_argument("--cihaz", choices=("auto", "cpu", "cuda", "mps"), default="auto")
    a = p.parse_args()
    try:
        degerlendir(a.deney, a.cikti, a.cihaz, a.model)
    except (OSError, ValueError) as exc:
        p.exit(2, f"Hata: {exc}\n")


if __name__ == "__main__":
    main()
