"""Seçilen deneyi eğitir. Test verisine dokunmaz.

Kullanım:
    python egit.py sade
    python egit.py gelismis
    python egit.py oznitelik
    python egit.py cnn --epoch 100
"""
import argparse
import csv
import random
import hashlib
import json
import platform

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch import nn

import veri
from model import (DENEYLER, cihaz_sec, cogalt, girdi_hazirla, istatistik_hesapla,
                   model_olustur, normalize_et)


def tur_calistir(model, x, y, istatistik, kayip_fn, cihaz, grup, optimizer=None, cogaltma=False):
    """Veri üzerinden bir kez geçer. optimizer verilirse eğitim yapar."""
    egitim_modu = optimizer is not None
    model.train(egitim_modu)
    sira = torch.randperm(len(x)) if egitim_modu else torch.arange(len(x))
    toplam_kayip, dogru = 0.0, 0

    with torch.set_grad_enabled(egitim_modu):
        for secim in sira.split(grup):
            girdi = x[secim].to(cihaz)
            hedef = y[secim].to(cihaz)
            if cogaltma:
                girdi = cogalt(girdi)
            cikti = model(normalize_et(girdi, *istatistik))
            kayip = kayip_fn(cikti, hedef)
            if egitim_modu:
                optimizer.zero_grad()
                kayip.backward()
                optimizer.step()
            toplam_kayip += kayip.item() * len(secim)
            dogru += (cikti.argmax(1) == hedef).sum().item()

    return toplam_kayip / len(x), dogru / len(x)


def grafik_ciz(gecmis, yol):
    turlar = [s["tur"] for s in gecmis]
    fig, eksenler = plt.subplots(1, 2, figsize=(11, 4))
    for eksen, olcut, baslik in zip(eksenler, ("kayip", "dogruluk"), ("Kayıp", "Doğruluk")):
        eksen.plot(turlar, [s[f"egitim_{olcut}"] for s in gecmis], label="Eğitim")
        eksen.plot(turlar, [s[f"dogrulama_{olcut}"] for s in gecmis], label="Doğrulama")
        eksen.set_title(baslik)
        eksen.set_xlabel("Epoch")
        eksen.legend()
    fig.tight_layout()
    fig.savefig(yol, dpi=150)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("deney", choices=list(DENEYLER))
    p.add_argument("--epoch", type=int, default=60, help="en fazla epoch sayısı")
    p.add_argument("--grup", type=int, default=128, help="batch boyutu")
    p.add_argument("--ogrenme-orani", type=float, default=1e-3)
    p.add_argument("--sabir", type=int, default=10, help="early stopping sabrı")
    p.add_argument("--cihaz", choices=("auto", "cpu", "cuda", "mps"), default="auto")
    p.add_argument("--cikti", type=str, help="Varsayılan sonuçları ezmeden yeni deney klasörü")
    args = p.parse_args()
    if min(args.epoch, args.grup, args.sabir) < 1 or args.ogrenme_orani <= 0:
        p.error("Epoch, grup, sabır ve öğrenme oranı pozitif olmalıdır.")

    random.seed(veri.TOHUM)
    np.random.seed(veri.TOHUM)
    torch.manual_seed(veri.TOHUM)

    ayar = dict(DENEYLER[args.deney])
    cihaz = cihaz_sec(args.cihaz)
    cikti_klasoru = veri.KOK / (args.cikti or f"sonuclar/{args.deney}")
    cikti_klasoru.mkdir(parents=True, exist_ok=True)

    print("Görüntüler yükleniyor...")
    egitim_x, egitim_y = veri.yukle("egitim")
    dogrulama_x, dogrulama_y = veri.yukle("dogrulama")
    if ayar.get("oznitelik"):
        print("Öznitelikler çıkarılıyor...")
    egitim_x = girdi_hazirla(egitim_x, ayar)
    dogrulama_x = girdi_hazirla(dogrulama_x, ayar)
    istatistik = istatistik_hesapla(egitim_x)
    egitim_y = torch.from_numpy(egitim_y)
    dogrulama_y = torch.from_numpy(dogrulama_y)
    if ayar.get("oznitelik"):
        ayar["giris"] = egitim_x.shape[1]
        print(f"Görüntü başına öznitelik sayısı: {ayar['giris']}")

    model = model_olustur(ayar).to(cihaz)
    parametre = sum(t.numel() for t in model.parameters())
    print(f"Cihaz: {cihaz} | Eğitim: {len(egitim_x)} | Doğrulama: {len(dogrulama_x)} | Parametre: {parametre:,}")

    kayip_fn = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(
        model.parameters(), lr=args.ogrenme_orani, weight_decay=ayar["agirlik_azaltma"]
    )
    # Doğrulama kaybı iyileşmezse öğrenme oranını yarıya indir.
    zamanlayici = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, factor=0.5, patience=4)

    en_iyi_kayip, beklenen = float("inf"), 0
    gecmis = []
    for tur in range(1, args.epoch + 1):
        e_kayip, e_dogruluk = tur_calistir(
            model, egitim_x, egitim_y, istatistik, kayip_fn, cihaz, args.grup,
            optimizer=optimizer, cogaltma=ayar["veri_cogaltma"],
        )
        d_kayip, d_dogruluk = tur_calistir(
            model, dogrulama_x, dogrulama_y, istatistik, kayip_fn, cihaz, args.grup
        )
        zamanlayici.step(d_kayip)
        gecmis.append({
            "tur": tur,
            "egitim_kayip": e_kayip, "egitim_dogruluk": e_dogruluk,
            "dogrulama_kayip": d_kayip, "dogrulama_dogruluk": d_dogruluk,
        })
        print(f"Epoch {tur:3d} | eğitim kayıp {e_kayip:.4f} doğruluk %{100 * e_dogruluk:.2f}"
              f" | doğrulama kayıp {d_kayip:.4f} doğruluk %{100 * d_dogruluk:.2f}")

        if d_kayip < en_iyi_kayip:
            en_iyi_kayip, beklenen = d_kayip, 0
            torch.save(
                {"agirliklar": model.state_dict(), "ayar": ayar, "istatistik": istatistik,
                 "tur": tur, "siniflar": veri.siniflari_bul()},
                cikti_klasoru / "en_iyi_model.pt",
            )
        else:
            beklenen += 1
            if beklenen >= args.sabir:
                print(f"{args.sabir} epoch boyunca iyileşme yok, eğitim durduruldu.")
                break

    with open(cikti_klasoru / "gecmis.csv", "w", newline="") as f:
        yazici = csv.DictWriter(f, fieldnames=list(gecmis[0]))
        yazici.writeheader()
        yazici.writerows(gecmis)
    grafik_ciz(gecmis, cikti_klasoru / "egitim_egrileri.png")
    (cikti_klasoru / "deney_ayarlari.json").write_text(json.dumps({
        "komut_ayarlari": vars(args), "model_ayarlari": ayar, "tohum": veri.TOHUM,
        "cihaz": str(cihaz), "python": platform.python_version(), "torch": str(torch.__version__),
        "bolme_sha256": hashlib.sha256(veri.BOLME_DOSYASI.read_bytes()).hexdigest(),
        "egitim_sayisi": len(egitim_x), "dogrulama_sayisi": len(dogrulama_x),
        "parametre_sayisi": parametre,
    }, ensure_ascii=False, indent=2), encoding="utf-8")

    en_iyi = min(gecmis, key=lambda s: s["dogrulama_kayip"])
    print(f"\nEn iyi model: epoch {en_iyi['tur']}, doğrulama doğruluğu %{100 * en_iyi['dogrulama_dogruluk']:.2f}")
    print(f"Sonuçlar: {cikti_klasoru}")


if __name__ == "__main__":
    main()
