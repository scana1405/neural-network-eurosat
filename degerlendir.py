"""Eğitilmiş modeli TEST verisinde değerlendirir.

Model ayarlarına doğrulama sonuçlarına bakarak karar verin; bu dosyayı
yalnızca en sonda çalıştırın.

Kullanım:
    python degerlendir.py sade
"""
import argparse

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from sklearn.metrics import ConfusionMatrixDisplay, classification_report

import veri
from model import DENEYLER, cihaz_sec, girdi_hazirla, model_olustur, normalize_et


def main():
    p = argparse.ArgumentParser()
    p.add_argument("deney", choices=list(DENEYLER))
    args = p.parse_args()

    klasor = veri.KOK / "sonuclar" / args.deney
    model_yolu = klasor / "en_iyi_model.pt"
    if not model_yolu.exists():
        raise SystemExit(f"Model bulunamadı. Önce çalıştırın: python egit.py {args.deney}")

    cihaz = cihaz_sec()
    kayit = torch.load(model_yolu, map_location="cpu")
    model = model_olustur(kayit["ayar"])
    model.load_state_dict(kayit["agirliklar"])
    model.to(cihaz).eval()

    x, y = veri.yukle("test")
    x = girdi_hazirla(x, kayit["ayar"])
    with torch.no_grad():
        tahmin = torch.cat([
            model(normalize_et(grup.to(cihaz), *kayit["istatistik"])).argmax(1).cpu()
            for grup in x.split(256)
        ]).numpy()

    siniflar = veri.siniflari_bul()
    rapor = f"Test doğruluğu: %{100 * (tahmin == y).mean():.2f}\n\n"
    rapor += classification_report(y, tahmin, target_names=siniflar, digits=3, zero_division=0)
    print(rapor)
    (klasor / "test_raporu.txt").write_text(rapor, encoding="utf-8")

    fig, eksen = plt.subplots(figsize=(9, 8))
    ConfusionMatrixDisplay.from_predictions(
        y, tahmin, labels=range(len(siniflar)), display_labels=siniflar,
        xticks_rotation=45, cmap="Blues", ax=eksen, colorbar=False,
    )
    eksen.set_title(f"Karışıklık matrisi ({args.deney})")
    eksen.set_xlabel("Tahmin")
    eksen.set_ylabel("Gerçek")
    fig.tight_layout()
    fig.savefig(klasor / "karisiklik_matrisi.png", dpi=150)


if __name__ == "__main__":
    main()
