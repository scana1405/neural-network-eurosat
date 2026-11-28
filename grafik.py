"""Eğitim kayıtlarından ders slaydındaki tarzda grafikler çizer.

Modelleri yeniden eğitmez; sonuclar/<deney>/gecmis.csv dosyalarını okur.

Kullanım:
    python grafik.py
"""
import csv

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

import veri

DENEYLER = ("sade", "gelismis", "oznitelik", "cnn")
CIZGILER = (("egitim", "Eğitim", "#00a651"), ("dogrulama", "Doğrulama", "#00aeef"))
OLCUTLER = (
    ("kayip", "Kayıp (loss)", 1),
    ("dogruluk", "Doğruluk (accuracy, %)", 100),
)


def gecmis_oku(deney):
    with open(veri.KOK / "sonuclar" / deney / "gecmis.csv") as f:
        return [{ad: float(deger) for ad, deger in satir.items()} for satir in csv.DictReader(f)]


def ciz(eksen, gecmis, olcut, etiket, carpan):
    turlar = [int(s["tur"]) for s in gecmis]
    # Early stopping: doğrulama kaybının en düşük olduğu epoch kaydedilir.
    en_iyi = min(gecmis, key=lambda s: s["dogrulama_kayip"])
    aralik = max(1, len(turlar) // 12)  # nokta işaretleri sıklaşmasın

    for parca, ad, renk in CIZGILER:
        degerler = [carpan * s[f"{parca}_{olcut}"] for s in gecmis]
        eksen.plot(turlar, degerler, color=renk, linewidth=2, label=ad, marker="o",
                   markersize=6, markeredgecolor="black", markevery=aralik)

    tur = int(en_iyi["tur"])
    eksen.axvline(tur, color="#5b7fc7", linestyle="--", linewidth=1.3,
                  label=f"En iyi model (epoch {tur})")
    eksen.plot(tur, carpan * en_iyi[f"dogrulama_{olcut}"], marker="*", markersize=15,
               color="#ffcc00", markeredgecolor="black", linestyle="none", zorder=5)
    eksen.set_xlabel("Epoch")
    eksen.set_ylabel(etiket)
    eksen.spines[["top", "right"]].set_visible(False)
    eksen.legend()


def main():
    klasor = veri.KOK / "sonuclar" / "grafikler"
    klasor.mkdir(parents=True, exist_ok=True)
    kayitlar = {d: gecmis_oku(d) for d in DENEYLER}

    # Her model için ayrı kayıp ve doğruluk grafiği.
    for deney, gecmis in kayitlar.items():
        for olcut, etiket, carpan in OLCUTLER:
            fig, eksen = plt.subplots(figsize=(8, 5))
            ciz(eksen, gecmis, olcut, etiket, carpan)
            eksen.set_title(f"{deney}: {etiket}")
            fig.tight_layout()
            fig.savefig(klasor / f"{deney}_{olcut}.png", dpi=150)
            plt.close(fig)

    # Tüm modeller yan yana; aynı satırdaki grafikler aynı ölçeği kullanır.
    sayi = len(kayitlar)
    fig, eksenler = plt.subplots(2, sayi, figsize=(5.3 * sayi, 9), sharey="row")
    for sutun, (deney, gecmis) in enumerate(kayitlar.items()):
        for satir, (olcut, etiket, carpan) in enumerate(OLCUTLER):
            ciz(eksenler[satir, sutun], gecmis, olcut, etiket, carpan)
        eksenler[0, sutun].set_title(deney, fontsize=15)
    fig.tight_layout()
    fig.savefig(klasor / "karsilastirma.png", dpi=150)
    plt.close(fig)
    print(f"Grafikler kaydedildi: {klasor}")


if __name__ == "__main__":
    main()
