"""Bir görüntüde CNN sınıflandırmasını ve maskeye bağlı A* rotasını gösterir."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from cikarim import modeli_yukle, tahmin_et
from rota import en_kisa_rota, maske_yukle
from veri import KOK


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--goruntu", type=Path, default=KOK / "ornekler/uydu.jpg")
    p.add_argument("--maske", type=Path)
    p.add_argument("--baslangic", type=int, nargs=2, default=(5, 8), metavar=("X", "Y"))
    p.add_argument("--bitis", type=int, nargs=2, default=(58, 55), metavar=("X", "Y"))
    p.add_argument("--komsuluk", type=int, choices=(4, 8), default=8)
    p.add_argument("--model", type=Path, default=KOK / "sonuclar/cnn/en_iyi_model.pt")
    p.add_argument("--cihaz", choices=("auto", "cpu", "cuda", "mps"), default="auto")
    p.add_argument("--cikti", type=Path, default=KOK / "sonuclar/demo")
    p.add_argument("--yeniden-boyutlandir", action="store_true")
    args = p.parse_args()
    try:
        with Image.open(args.goruntu) as g:
            resim = g.convert("RGB")
        maske = (maske_yukle(args.maske, resim.size) if args.maske
                 else np.ones((resim.height, resim.width), dtype=bool))
        yol, uzunluk = en_kisa_rota(maske, args.baslangic, args.bitis, args.komsuluk)
        model, kayit, cihaz = modeli_yukle(args.model, args.cihaz)
        tahminler = tahmin_et(resim, model, kayit, cihaz, args.yeniden_boyutlandir)
        args.cikti.mkdir(parents=True, exist_ok=True)
        sonuc = {"goruntu": args.goruntu.name, "maske": args.maske.name if args.maske else None,
                 "maske_kaynagi": "Kullanıcı girdisi" if args.maske else "Tüm pikseller geçilebilir",
                 "baslangic": args.baslangic, "bitis": args.bitis, "komsuluk": args.komsuluk,
                 "rota_uzunlugu_piksel": uzunluk, "rota": yol, "tahminler": tahminler,
                 "not": "Geçilebilirlik CNN'den üretilmez. Uzunluk verilen maskede ızgara uzaklığıdır; metre veya gerçek yol güzergâhı değildir."}
        (args.cikti / "sonuc.json").write_text(json.dumps(sonuc, ensure_ascii=False, indent=2), encoding="utf-8")
        fig, eksenler = plt.subplots(1, 3, figsize=(13, 5.6))
        eksenler[0].imshow(resim, interpolation="nearest")
        eksenler[0].set_title("Uydu görüntüsü")
        eksenler[1].imshow(maske, cmap="gray", vmin=0, vmax=1, interpolation="nearest")
        eksenler[1].set_title("Geçiş maskesi · beyaz geçilebilir")
        eksenler[2].imshow(resim, interpolation="nearest")
        engeller = np.zeros((*maske.shape, 4))
        engeller[~maske] = [0.9, 0.15, 0.15, 0.65]
        eksenler[2].imshow(engeller, interpolation="nearest")
        xy = np.array(yol)
        eksenler[2].plot(xy[:, 0], xy[:, 1], color="#ffeb00", linewidth=2.4)
        for ad, nokta, renk in [("A", args.baslangic, "#00ff99"), ("B", args.bitis, "#00ccff")]:
            eksenler[2].scatter(*nokta, c=renk, s=65, edgecolors="black", zorder=4)
            eksenler[2].annotate(ad, nokta, xytext=(4, -13), textcoords="offset points",
                               color="black", weight="bold", bbox={"facecolor": "white", "alpha": 0.9, "pad": 1})
        eksenler[2].set_title(f"A* en kısa rota · {uzunluk:.2f} piksel")
        for e in eksenler:
            e.set_xlabel("x (piksel)")
            e.set_ylabel("y (piksel)")
        t = tahminler[0]
        fig.suptitle(f"CNN tahmini: {t['turkce']} ({t['sinif']}) · softmax %{100*t['softmax_skoru']:.1f}", fontsize=14)
        fig.text(0.5, 0.025, "Maske kullanıcı tarafından tanımlanır. CNN geçiş maskesi üretmez.\nRota gerçek yol ağı veya metre ölçümü değildir.", ha="center", fontsize=9)
        fig.tight_layout(rect=(0, 0.12, 1, 0.93))
        fig.savefig(args.cikti / "cnn_ve_rota.png", dpi=180)
        plt.close(fig)
        print(f"CNN: {t['turkce']} | Rota: {uzunluk:.3f} piksel | Çıktı: {args.cikti}")
    except (OSError, ValueError) as exc:
        p.exit(2, f"Hata: {exc}\n")


if __name__ == "__main__":
    main()
