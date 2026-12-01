"""Yüksek çözünürlüklü hava fotoğrafında elle tanımlanan yol maskesiyle A*."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
import numpy as np
from PIL import Image

from rota import en_kisa_rota, maske_yukle
from veri import KOK


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--goruntu", type=Path, default=KOK / "ornekler/phoenix_1280.png")
    p.add_argument("--maske", type=Path, default=KOK / "ornekler/phoenix_yol_maskesi.png")
    p.add_argument("--baslangic", type=int, nargs=2, default=(80, 160))
    p.add_argument("--bitis", type=int, nargs=2, default=(1170, 790))
    p.add_argument("--cikti", type=Path, default=KOK / "sonuclar/rota_net")
    a = p.parse_args()
    try:
        with Image.open(a.goruntu) as im:
            resim = im.convert("RGB")
        maske = maske_yukle(a.maske, resim.size)
        yol, uzunluk = en_kisa_rota(maske, a.baslangic, a.bitis)
        a.cikti.mkdir(parents=True, exist_ok=True)
        sonuc = {"goruntu": a.goruntu.name, "boyut": list(resim.size),
                 "baslangic": a.baslangic, "bitis": a.bitis, "komsuluk": 8,
                 "rota_uzunlugu_piksel": uzunluk, "rota": yol,
                 "maske_kaynagi": "Hava fotoğrafındaki yol koridorları elle işaretlendi",
                 "cnn_uygulandi": False, "gorsel_kaynagi": (
                     "USGS, USDA, The National Map NAIP" if a.goruntu.resolve() == (KOK / "ornekler/phoenix_1280.png").resolve()
                     else "Kullanıcı görüntüsü"),
                 "not": "Verilen maskede en kısa ızgara yolu. Tek yön, trafik ve gerçek geçiş uygunluğu modellenmez. Uzunluk metre değildir."}
        (a.cikti / "sonuc.json").write_text(json.dumps(sonuc, ensure_ascii=False, indent=2), encoding="utf-8")
        fig, ax = plt.subplots(figsize=(8.4, 9.4), dpi=180)
        ax.imshow(resim)
        xy = np.asarray(yol)
        ax.plot(xy[:, 0], xy[:, 1], color="#ffec42", linewidth=3.2,
                path_effects=[pe.Stroke(linewidth=5, foreground="#172033"), pe.Normal()])
        for ad, nokta, renk, ofset in [("A", a.baslangic, "#34d399", (16, 16)),
                                       ("B", a.bitis, "#38bdf8", (-26, 18))]:
            ax.scatter(*nokta, s=125, c=renk, edgecolors="white", linewidths=2, zorder=5)
            ax.annotate(ad, nokta, xytext=ofset, textcoords="offset points", fontsize=15, weight="bold",
                        color="#172033", bbox={"boxstyle":"round,pad=0.25", "facecolor":"white", "edgecolor":"none"})
        ax.set_xlim(-0.5, resim.width-0.5)
        ax.set_ylim(resim.height-0.5, -0.5)
        ax.axis("off")
        fig.suptitle("Yüksek çözünürlüklü görüntüde A–B rotası", fontsize=17, weight="bold", y=0.97)
        fig.text(0.5, 0.926, f"{resim.width} × {resim.height} görüntü  ·  A*  ·  {uzunluk:.1f} piksel", ha="center", fontsize=11, color="#475569")
        fig.text(0.5, 0.055, "Yol koridorları elle işaretlendi. Rota bu maskeye göre hesaplandı.", ha="center", fontsize=10)
        fig.text(0.5, 0.032, f"Kaynak: {sonuc['gorsel_kaynagi']}  ·  CNN bu görselde değerlendirilmedi.", ha="center", fontsize=8, color="#475569")
        fig.subplots_adjust(left=0.025, right=0.975, top=0.90, bottom=0.09)
        fig.savefig(a.cikti / "rota_yuksek_cozunurluk.png", facecolor="white")
        plt.close(fig)
        print(f"Rota: {uzunluk:.3f} piksel | {a.cikti}")
    except (OSError, ValueError) as exc:
        p.exit(2, f"Hata: {exc}\n")


if __name__ == "__main__":
    main()
