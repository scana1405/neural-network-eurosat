"""13-bant multispektral ResSECNN eğitimi ve ablasyon çalıştırıcısı.

Kullanım:
    python -m multispektral.egit_ms --deneyler tam_model --epoch 50
    python -m multispektral.egit_ms --deneyler hepsi --epoch 50
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import platform
import random
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import ConfusionMatrixDisplay, classification_report, confusion_matrix
import torch
from torch import nn

from multispektral.model_ms import (
    ABLASYON_DENEYLERI, cihaz_sec_ms, cogalt_ms, model_olustur_ms, normalize_ms,
)
from multispektral.veri_ms import (
    BOLME_DOSYASI, KOK, SINIFLAR, TOHUM, kanal_istatistikleri_ms, yukle_ms,
)

CIKTI_KOK = KOK / "sonuclar" / "multispektral"


def tohum_sabitle(tohum=TOHUM):
    random.seed(tohum)
    np.random.seed(tohum)
    torch.manual_seed(tohum)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(tohum)


def _parca_tensore(arr, cihaz):
    if arr.dtype == np.uint16 and int(arr.max()) <= 32767:
        return torch.from_numpy(np.ascontiguousarray(arr).view(np.int16)).to(cihaz, dtype=torch.float32)
    return torch.from_numpy(arr.astype(np.float32)).to(cihaz)


def _degerlendir_parca(model, x_secili, y_np, ort_t, sp_t, cihaz, grup=256):
    model.eval()
    kayip_fn = nn.CrossEntropyLoss()
    toplam_kayip = 0.0
    dogru = 0
    olasilik_listesi = []
    n = len(y_np)
    with torch.inference_mode():
        for bas in range(0, n, grup):
            son = min(bas + grup, n)
            parca = _parca_tensore(x_secili[bas:son], cihaz)
            hedef = torch.from_numpy(y_np[bas:son]).to(cihaz)
            cikti = model(normalize_ms(parca, ort_t, sp_t))
            kayip = kayip_fn(cikti, hedef)
            toplam_kayip += kayip.item() * (son - bas)
            dogru += (cikti.argmax(1) == hedef).sum().item()
            olasilik_listesi.append(cikti.softmax(1).cpu().numpy())
    return toplam_kayip / n, dogru / n, np.concatenate(olasilik_listesi, axis=0)


def _egitim_turu(model, x_secili, y_np, ort_t, sp_t, kayip_fn, optimizer, cihaz, grup=256, cogaltma=True):
    model.train()
    n = len(y_np)
    sira = np.random.permutation(n)
    toplam_kayip = 0.0
    dogru = 0
    for bas in range(0, n, grup):
        idx = sira[bas:bas + grup]
        parca = _parca_tensore(x_secili[idx], cihaz)
        hedef = torch.from_numpy(y_np[idx]).to(cihaz)
        if cogaltma:
            parca = cogalt_ms(parca)
        girdi = normalize_ms(parca, ort_t, sp_t)
        optimizer.zero_grad(set_to_none=True)
        cikti = model(girdi)
        kayip = kayip_fn(cikti, hedef)
        kayip.backward()
        optimizer.step()
        toplam_kayip += kayip.item() * len(idx)
        dogru += (cikti.argmax(1) == hedef).sum().item()
    return toplam_kayip / n, dogru / n


def _egitim_grafigi(gecmis, baslik, yol):
    turlar = [g["tur"] for g in gecmis]
    fig, eksenler = plt.subplots(1, 2, figsize=(11, 4.2))
    eksenler[0].plot(turlar, [g["egitim_kayip"] for g in gecmis], label="Eğitim")
    eksenler[0].plot(turlar, [g["dogrulama_kayip"] for g in gecmis], label="Doğrulama")
    eksenler[0].set_title(f"{baslik} — Kayıp")
    eksenler[0].set_xlabel("Epoch")
    eksenler[0].set_ylabel("Cross-Entropy Kayıp")
    eksenler[0].grid(alpha=0.25)
    eksenler[0].legend()

    eksenler[1].plot(turlar, [100 * g["egitim_dogruluk"] for g in gecmis], label="Eğitim")
    eksenler[1].plot(turlar, [100 * g["dogrulama_dogruluk"] for g in gecmis], label="Doğrulama")
    eksenler[1].set_title(f"{baslik} — Doğruluk (%)")
    eksenler[1].set_xlabel("Epoch")
    eksenler[1].set_ylabel("Doğruluk (%)")
    eksenler[1].grid(alpha=0.25)
    eksenler[1].legend()

    fig.tight_layout()
    fig.savefig(yol, dpi=160)
    plt.close(fig)


def deney_calistir(ad, veriler, epoch=35, grup=256, lr=2e-3, cihaz_secimi="auto", cikti_kok=CIKTI_KOK):
    ayar = dict(ABLASYON_DENEYLERI[ad])
    tohum_sabitle(TOHUM)
    cihaz = cihaz_sec_ms(cihaz_secimi)
    klasor = Path(cikti_kok) / ad
    klasor.mkdir(parents=True, exist_ok=True)

    (e_x, e_y, _), (d_x, d_y, _), (t_x, t_y, t_dosyalar) = veriler
    bantlar = ayar["bantlar"]
    istatistik = kanal_istatistikleri_ms(e_x, bantlar)
    ort_t = torch.tensor(istatistik[0], dtype=torch.float32, device=cihaz).view(1, -1, 1, 1)
    sp_t = torch.tensor(istatistik[1], dtype=torch.float32, device=cihaz).view(1, -1, 1, 1)

    # Seçili bantları epoch döngüsünden önce tek seferde hazırla
    e_sec = e_x if len(bantlar) == 13 and bantlar == list(range(13)) else np.ascontiguousarray(e_x[:, bantlar])
    d_sec = d_x if len(bantlar) == 13 and bantlar == list(range(13)) else np.ascontiguousarray(d_x[:, bantlar])
    t_sec = t_x if len(bantlar) == 13 and bantlar == list(range(13)) else np.ascontiguousarray(t_x[:, bantlar])

    model = model_olustur_ms(ayar).to(cihaz)
    parametre = sum(p.numel() for p in model.parameters())
    print(f"\n=== Deney: {ad} ({ayar['baslik']}) ===", flush=True)
    print(f"Cihaz: {cihaz} | Kanal: {len(bantlar)} | Parametre: {parametre:,} | Epoch: {epoch} | Batch: {grup}", flush=True)

    egitim_kayip_fn = nn.CrossEntropyLoss(label_smoothing=ayar["label_smoothing"])
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=ayar["agirlik_azaltma"])
    zamanlayici = (
        torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epoch, eta_min=1e-5)
        if ayar["cosine"] else None
    )

    en_iyi_anahtar = (-1.0, float("-inf"))  # (val_dogruluk, -val_kayip)
    en_iyi_tur = 0
    gecmis = []
    baslangic = time.perf_counter()

    for tur in range(1, epoch + 1):
        t0 = time.perf_counter()
        mevcut_lr = optimizer.param_groups[0]["lr"]
        e_kayip, e_dog = _egitim_turu(
            model, e_sec, e_y, ort_t, sp_t, egitim_kayip_fn, optimizer,
            cihaz, grup=grup, cogaltma=ayar["veri_cogaltma"],
        )
        d_kayip, d_dog, _ = _degerlendir_parca(model, d_sec, d_y, ort_t, sp_t, cihaz, grup=grup)
        if zamanlayici is not None:
            zamanlayici.step()
        sure = time.perf_counter() - t0

        gecmis.append({
            "tur": tur,
            "lr": mevcut_lr,
            "egitim_kayip": e_kayip,
            "egitim_dogruluk": e_dog,
            "dogrulama_kayip": d_kayip,
            "dogrulama_dogruluk": d_dog,
            "sure_sn": sure,
        })

        anahtar = (d_dog, -d_kayip)
        isaret = ""
        if anahtar > en_iyi_anahtar:
            en_iyi_anahtar = anahtar
            en_iyi_tur = tur
            isaret = " *"
            torch.save({
                "agirliklar": model.state_dict(),
                "ayar": ayar,
                "istatistik": istatistik,
                "tur": tur,
                "siniflar": list(SINIFLAR),
                "dogrulama_dogruluk": d_dog,
                "dogrulama_kayip": d_kayip,
            }, klasor / "en_iyi_model.pt")

        if tur == 1 or tur % 5 == 0 or tur == epoch or isaret:
            print(
                f"Epoch {tur:2d}/{epoch} ({sure:4.1f}s) | lr={mevcut_lr:.5f} | "
                f"eğt %{100*e_dog:5.2f} ({e_kayip:.4f}) | "
                f"dğr %{100*d_dog:5.2f} ({d_kayip:.4f}){isaret}",
                flush=True,
            )

    toplam_sure = time.perf_counter() - baslangic

    with (klasor / "gecmis.csv").open("w", newline="", encoding="utf-8") as f:
        yazici = csv.DictWriter(f, fieldnames=list(gecmis[0]))
        yazici.writeheader()
        yazici.writerows(gecmis)
    _egitim_grafigi(gecmis, ayar["baslik"], klasor / "egitim_egrileri.png")

    # En iyi doğrulama ağırlığını yükle ve sabit TEST bölmesinde 1 kez değerlendir
    kayit = torch.load(klasor / "en_iyi_model.pt", map_location="cpu", weights_only=True)
    model.load_state_dict(kayit["agirliklar"])
    model.to(cihaz).eval()
    test_kayip, test_dog, skorlar = _degerlendir_parca(model, t_sec, t_y, ort_t, sp_t, cihaz, grup=grup)
    tahmin = skorlar.argmax(1)
    entropi = -np.sum(skorlar * np.log(np.clip(skorlar, 1e-12, 1.0)), axis=1)

    etiketler = list(range(len(SINIFLAR)))
    matris = confusion_matrix(t_y, tahmin, labels=etiketler)
    rapor_dict = classification_report(
        t_y, tahmin, labels=etiketler, target_names=SINIFLAR, output_dict=True, zero_division=0
    )
    rapor_txt = (
        f"Deney: {ad} ({ayar['baslik']})\n"
        f"Test doğruluğu: %{100 * test_dog:.2f} ({int((tahmin == t_y).sum())} / {len(t_y)})\n"
        f"Makro F1: {rapor_dict['macro avg']['f1-score']:.4f}\n"
        f"En iyi epoch: {en_iyi_tur} / {epoch} | Eğitim süresi: {toplam_sure:.1f} sn\n\n"
        + classification_report(t_y, tahmin, labels=etiketler, target_names=SINIFLAR, digits=4, zero_division=0)
    )
    (klasor / "test_raporu.txt").write_text(rapor_txt, encoding="utf-8")

    with (klasor / "tahminler.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["dosya", "gercek", "tahmin", "softmax_skoru", "entropi", "dogru"])
        for dosya, g, t, sk, ent in zip(t_dosyalar, t_y, tahmin, skorlar.max(1), entropi):
            w.writerow([dosya, SINIFLAR[g], SINIFLAR[t], f"{float(sk):.6f}", f"{float(ent):.6f}", bool(g == t)])

    fig, ax = plt.subplots(figsize=(9, 8))
    ConfusionMatrixDisplay(matris, display_labels=SINIFLAR).plot(
        xticks_rotation=45, cmap="Blues", ax=ax, colorbar=False
    )
    ax.set_title(f"Karışıklık Matrisi — {ayar['baslik']} (%{100 * test_dog:.2f})")
    ax.set_xlabel("Tahmin")
    ax.set_ylabel("Gerçek")
    fig.tight_layout()
    fig.savefig(klasor / "karisiklik_matrisi.png", dpi=160)
    plt.close(fig)

    sonuc = {
        "deney": ad,
        "baslik": ayar["baslik"],
        "aciklama": ayar["aciklama"],
        "ayar": ayar,
        "test_dogruluk": float(test_dog),
        "test_kayip": float(test_kayip),
        "makro_f1": float(rapor_dict["macro avg"]["f1-score"]),
        "dogru": int((tahmin == t_y).sum()),
        "yanlis": int((tahmin != t_y).sum()),
        "test_sayisi": int(len(t_y)),
        "dogrulama_en_iyi_dogruluk": float(kayit["dogrulama_dogruluk"]),
        "dogrulama_en_iyi_kayip": float(kayit["dogrulama_kayip"]),
        "en_iyi_epoch": int(en_iyi_tur),
        "toplam_epoch": int(epoch),
        "parametre_sayisi": int(parametre),
        "egitim_suresi_sn": float(toplam_sure),
        "ortalama_entropi": float(entropi.mean()),
        "siniflar": list(SINIFLAR),
        "karisiklik_matrisi": matris.tolist(),
        "rapor": rapor_dict,
        "model_sha256": hashlib.sha256((klasor / "en_iyi_model.pt").read_bytes()).hexdigest(),
        "bolme_sha256": hashlib.sha256(BOLME_DOSYASI.read_bytes()).hexdigest(),
        "ortam": {
            "python": platform.python_version(),
            "torch": str(torch.__version__),
            "numpy": np.__version__,
            "cihaz": str(cihaz),
        },
    }
    (klasor / "metrikler.json").write_text(json.dumps(sonuc, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"--> TEST [{ad}]: %{100*test_dog:.2f} | Makro F1: {sonuc['makro_f1']:.4f} | Süre: {toplam_sure:.1f}s", flush=True)
    return sonuc


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--deneyler", nargs="+", default=["hepsi"],
        choices=list(ABLASYON_DENEYLERI) + ["hepsi"],
    )
    p.add_argument("--epoch", type=int, default=35)
    p.add_argument("--grup", type=int, default=256)
    p.add_argument("--lr", type=float, default=2e-3)
    p.add_argument("--cihaz", choices=("auto", "cpu", "cuda", "mps"), default="auto")
    p.add_argument("--cikti", type=Path, default=CIKTI_KOK)
    args = p.parse_args()

    secilenler = list(ABLASYON_DENEYLERI) if "hepsi" in args.deneyler else args.deneyler
    print("13 bantlı EuroSAT verisi yükleniyor (ilk seferde önbellek oluşturulur)...", flush=True)
    t0 = time.perf_counter()
    veriler = (yukle_ms("egitim"), yukle_ms("dogrulama"), yukle_ms("test"))
    print(f"Veri hazır ({time.perf_counter() - t0:.1f}s).", flush=True)

    for ad in secilenler:
        deney_calistir(
            ad, veriler, epoch=args.epoch, grup=args.grup, lr=args.lr,
            cihaz_secimi=args.cihaz, cikti_kok=args.cikti,
        )


if __name__ == "__main__":
    main()
