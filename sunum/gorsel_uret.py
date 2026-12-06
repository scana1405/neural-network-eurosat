"""Sunum için sıcak kağıt / haritacılık paletinde tüm özel grafik ve görselleri üretir."""
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np
from PIL import Image
from sklearn.manifold import TSNE
from sklearn.metrics import silhouette_score
import torch

from multispektral.model_ms import cihaz_sec_ms, model_olustur_ms, normalize_ms
from multispektral.veri_ms import (
    BANTLAR, KOK, NIR_RG_INDEKSLERI, RGB_INDEKSLERI, SINIFLAR, SINIF_ADLARI,
    TOHUM, gorsel_hazirla, yukle_ms,
)

OUT = KOK / "sunum" / "assets"
OUT.mkdir(parents=True, exist_ok=True)

# Dino Atlas şeker pembe renk paleti (arayuz_tema.py ile birebir uyumlu)
BG = "#FFF4F8"
CARD = "#FFFFFF"
INK = "#503245"
MUTED = "#775A6B"
GRID = "#F0BBD0"
TEAL = "#19876E"    # Nane-zümrüt (en iyi modeller / 13-bant)
TERRA = "#B92967"   # Dino Atlas ana vurgu (fuşya-bordo)
OCHRE = "#C47F17"   # Sıcak bal sarısı (öznitelik / uyarı)
SLATE = "#6C56A8"   # Lila-mor (RGB / standart)
GRAY = "#B89CAB"

plt.rcParams.update({
    "figure.facecolor": BG,
    "axes.facecolor": CARD,
    "axes.edgecolor": GRID,
    "axes.labelcolor": INK,
    "xtick.color": MUTED,
    "ytick.color": MUTED,
    "text.color": INK,
    "font.family": "sans-serif",
    "font.sans-serif": ["Avenir Next", "Helvetica Neue", "DejaVu Sans"],
    "axes.spines.top": False,
    "axes.spines.right": False,
})

SINIF_SAYILARI = {
    "AnnualCrop": 3000, "Forest": 3000, "HerbaceousVegetation": 3000,
    "Highway": 2500, "Industrial": 2500, "Pasture": 2000,
    "PermanentCrop": 2500, "Residential": 3000, "River": 2500, "SeaLake": 3000,
}


def _csv_oku(yol):
    with Path(yol).open("r", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def uret_10_sinif_galeri():
    """Her sınıftan 1 temsili gerçek EuroSAT RGB fotoğrafı (2x5 galeri)."""
    # Her sınıf için görsel olarak net, temsili birer örnek seç
    secimler = {
        "AnnualCrop": "AnnualCrop_1556.jpg",
        "Forest": "Forest_1082.jpg",
        "HerbaceousVegetation": "HerbaceousVegetation_783.jpg",
        "Highway": "Highway_2370.jpg",
        "Industrial": "Industrial_121.jpg",
        "Pasture": "Pasture_1251.jpg",
        "PermanentCrop": "PermanentCrop_1345.jpg",
        "Residential": "Residential_1228.jpg",
        "River": "River_1079.jpg",
        "SeaLake": "SeaLake_2922.jpg",
    }
    fig, axes = plt.subplots(2, 5, figsize=(13.5, 6.0), gridspec_kw={"hspace": 0.34, "wspace": 0.14})
    fig.patch.set_facecolor(BG)
    for ax, sinif in zip(axes.flat, SINIFLAR):
        yol = KOK / "archive" / "EuroSAT" / sinif / secimler[sinif]
        img = Image.open(yol).convert("RGB")
        ax.imshow(img, interpolation="nearest")
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_visible(True)
            sp.set_edgecolor("#C9C2B2")
            sp.set_linewidth(1.0)
        ax.set_title(
            f"{SINIF_ADLARI[sinif]}\n({sinif}) · {SINIF_SAYILARI[sinif]:,}".replace(",", "."),
            fontsize=9.5, fontweight="bold", pad=6, color=INK,
        )
    fig.subplots_adjust(left=0.02, right=0.98, top=0.90, bottom=0.04)
    fig.savefig(OUT / "eurosat_10_sinif.png", dpi=200, facecolor=BG)
    plt.close(fig)


def uret_13_bant_seridi(t_x, t_y, t_dosyalar):
    """Tek bir gerçek Nehir örneğinin 13 Sentinel-2 bandını ayrı ayrı görselleştirir."""
    # Nehir sınıfından belirgin bir örnek seç
    idx = next(i for i, d in enumerate(t_dosyalar) if d.startswith("River/"))
    # Daha net kıvrımlı bir nehir için kurtarılan ilk nehir örneğini tercih et
    k_ozet = json.loads((KOK / "sonuclar/multispektral/rgb_vs_13bant_ozet.json").read_text())
    for dosya in k_ozet.get("secilen_kurtarilan_dosyalar", []):
        if dosya.startswith("River/"):
            idx = t_dosyalar.index(dosya)
            break

    ms = t_x[idx]
    fig, axes = plt.subplots(2, 7, figsize=(14.5, 4.6), gridspec_kw={"hspace": 0.36, "wspace": 0.12})
    fig.patch.set_facecolor(BG)

    # İlk hücre: True RGB, 14. hücre: False-Color NIR, ortadaki 12? Hayır: 13 bant + RGB = 14 hücre!
    axes[0, 0].imshow(gorsel_hazirla(ms, RGB_INDEKSLERI))
    axes[0, 0].set_title("Gerçek RGB\n(B04-B03-B02)", fontsize=8.5, fontweight="bold", color=SLATE)
    axes[0, 0].set_xticks([]); axes[0, 0].set_yticks([])

    for k, b in enumerate(BANTLAR):
        poz = k + 1
        r, c = divmod(poz, 7)
        ax = axes[r, c]
        band = ms[b["indeks"]].astype(np.float32)
        p2, p98 = np.percentile(band, [2, 98])
        norm = np.clip((band - p2) / max(p98 - p2, 1.0), 0, 1)
        cmap = "inferno" if b["kod"] in ("B08", "B8A", "B11", "B12") else "gray"
        ax.imshow(norm, cmap=cmap)
        ax.set_xticks([]); ax.set_yticks([])
        renk = TERRA if b["kod"] in ("B08", "B12") else INK
        ax.set_title(f"{b['kod']} ({b['nm']})\n{b['ad'].split('(')[0].strip()}", fontsize=7.8,
                     fontweight="bold" if b["kod"] in ("B08", "B12") else "normal", color=renk)

    fig.subplots_adjust(left=0.015, right=0.985, top=0.88, bottom=0.03)
    fig.savefig(OUT / "sentinel_13_bant.png", dpi=200, facecolor=BG)
    plt.close(fig)


def _tek_egri_uret(gecmis_csv, en_iyi_ep, baslik, cikti_ad, not_metni=None):
    satirlar = _csv_oku(gecmis_csv)
    ep = [int(s["tur"]) for s in satirlar]
    e_k = [float(s["egitim_kayip"]) for s in satirlar]
    d_k = [float(s["dogrulama_kayip"]) for s in satirlar]
    e_d = [100 * float(s["egitim_dogruluk"]) for s in satirlar]
    d_d = [100 * float(s["dogrulama_dogruluk"]) for s in satirlar]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 4.0))
    fig.patch.set_facecolor(BG)

    ax1.plot(ep, e_k, color=TEAL, lw=2.2, label="Eğitim Kaybı")
    ax1.plot(ep, d_k, color=TERRA, lw=2.2, label="Doğrulama Kaybı")
    ax1.axvline(en_iyi_ep, color=OCHRE, ls="--", lw=1.4, label=f"En İyi (Ep. {en_iyi_ep})")
    ax1.set_title(f"{baslik} — Kayıp (Loss)", fontsize=10.5, fontweight="bold")
    ax1.set_xlabel("Epoch", fontsize=9)
    ax1.set_ylabel("Cross-Entropy", fontsize=9)
    ax1.grid(alpha=0.35, color=GRID)
    ax1.legend(frameon=True, facecolor=CARD, edgecolor=GRID, fontsize=8.5)

    ax2.plot(ep, e_d, color=TEAL, lw=2.2, label="Eğitim Doğruluğu")
    ax2.plot(ep, d_d, color=TERRA, lw=2.2, label="Doğrulama Doğruluğu")
    ax2.axvline(en_iyi_ep, color=OCHRE, ls="--", lw=1.4, label=f"En İyi (Ep. {en_iyi_ep})")
    ax2.set_title(f"{baslik} — Doğruluk (%)", fontsize=10.5, fontweight="bold")
    ax2.set_xlabel("Epoch", fontsize=9)
    ax2.set_ylabel("Doğruluk (%)", fontsize=9)
    ax2.set_ylim(max(35, min(min(e_d), min(d_d)) - 4), 101)
    ax2.grid(alpha=0.35, color=GRID)
    ax2.legend(loc="lower right", frameon=True, facecolor=CARD, edgecolor=GRID, fontsize=8.5)

    if not_metni:
        fig.suptitle(not_metni, fontsize=9.5, color=MUTED, y=0.02)
        fig.tight_layout(rect=[0, 0.05, 1, 1])
    else:
        fig.tight_layout()
    fig.savefig(OUT / cikti_ad, dpi=200, facecolor=BG)
    plt.close(fig)


def uret_13bant_egitim_karsilastirma():
    """13-Bant En İyi (SE-CNN), Tam Model (ResSE-CNN) ve Sadece RGB doğrulama eğrileri."""
    s_tam = _csv_oku(KOK / "sonuclar/multispektral/tam_model/gecmis.csv")
    s_res = _csv_oku(KOK / "sonuclar/multispektral/residual_yok/gecmis.csv")
    s_rgb = _csv_oku(KOK / "sonuclar/multispektral/sadece_rgb/gecmis.csv")
    s_sab = _csv_oku(KOK / "sonuclar/multispektral/sabit_egitim/gecmis.csv")

    ep = [int(s["tur"]) for s in s_tam]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.2))
    fig.patch.set_facecolor(BG)

    for rows, ad, renk, stil, lw in [
        (s_res, "13-Bant SE-CNN (Test %97,93)", TEAL, "-", 2.4),
        (s_tam, "13-Bant ResSE-CNN (Test %97,44)", SLATE, "--", 1.9),
        (s_sab, "− Cosine/Smoothing (Test %96,56)", OCHRE, ":", 1.9),
        (s_rgb, "− 13 Bant / Sadece RGB (Test %94,74)", TERRA, "-", 2.2),
    ]:
        ax1.plot(ep, [100 * float(r["dogrulama_dogruluk"]) for r in rows], color=renk, ls=stil, lw=lw, label=ad)
        ax2.plot(ep, [float(r["dogrulama_kayip"]) for r in rows], color=renk, ls=stil, lw=lw, label=ad)

    ax1.set_title("Doğrulama Doğruluğu (30 Epoch)", fontsize=10.5, fontweight="bold")
    ax1.set_xlabel("Epoch"); ax1.set_ylabel("Doğruluk (%)")
    ax1.set_ylim(70, 99.5); ax1.grid(alpha=0.35, color=GRID)
    ax1.legend(loc="lower right", frameon=True, facecolor=CARD, edgecolor=GRID, fontsize=8.2)

    ax2.set_title("Doğrulama Kaybı (30 Epoch)", fontsize=10.5, fontweight="bold")
    ax2.set_xlabel("Epoch"); ax2.set_ylabel("Cross-Entropy Kayıp")
    ax2.grid(alpha=0.35, color=GRID)
    ax2.legend(loc="upper right", frameon=True, facecolor=CARD, edgecolor=GRID, fontsize=8.2)

    fig.tight_layout()
    fig.savefig(OUT / "egri_13bant_karsilastirma.png", dpi=200, facecolor=BG)
    plt.close(fig)


def uret_ablasyon_grafigi():
    satirlar = json.loads((KOK / "sonuclar/multispektral/ablasyon_ozet.json").read_text())
    tam = next(s for s in satirlar if s["deney"] == "tam_model")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.8, 5.4), gridspec_kw={"width_ratios": [1.38, 1.0]})
    fig.patch.set_facecolor(BG)

    etiketler = [s["baslik"] for s in satirlar]
    degerler = [s["test_dogruluk_yuzde"] for s in satirlar]
    renkler = []
    for s in satirlar:
        if s["deney"] == "residual_yok":
            renkler.append(TEAL)
        elif s["deney"] == "tam_model":
            renkler.append(SLATE)
        elif s["grup"] == "yeni":
            renkler.append("#8E6EC8")
        else:
            renkler.append("#D9B4C6")

    yp = np.arange(len(etiketler))
    bars = ax1.barh(yp, degerler, color=renkler, height=0.62)
    ax1.set_yticks(yp); ax1.set_yticklabels(etiketler, fontsize=9.2)
    ax1.invert_yaxis()
    ax1.set_xlim(55, 110)
    ax1.set_xlabel("Test Doğruluğu (%) — Sabit 2.700 Görüntü", fontsize=9.5)
    ax1.set_title("9 Modelin Tam Karşılaştırması (Doğruluk ve Parametre)", fontsize=11, fontweight="bold")
    ax1.grid(axis="x", alpha=0.35, color=GRID)
    for b, s in zip(bars, satirlar):
        ptxt = f"{s['parametre']/1e6:.1f}M" if s["parametre"] >= 1e6 else f"{s['parametre']//1000}K"
        ax1.text(
            b.get_width() + 0.5, b.get_y() + b.get_height()/2,
            f"%{s['test_dogruluk_yuzde']:.2f}  ({ptxt})",
            va="center", fontsize=8.6,
            fontweight="bold" if s["deney"] in ("tam_model", "residual_yok") else "normal",
        )

    ab = [s for s in satirlar if s["grup"] == "yeni" and s["deney"] != "tam_model"]
    yp2 = np.arange(len(ab))
    deltas = [s["delta_tam_model_puan"] for s in ab]
    c2 = [TERRA if d < 0 else TEAL for d in deltas]
    bars2 = ax2.barh(yp2, deltas, color=c2, height=0.50)
    ax2.axvline(0, color=INK, lw=1.1)
    ax2.set_yticks(yp2); ax2.set_yticklabels([s["baslik"] for s in ab], fontsize=9.2)
    ax2.invert_yaxis()
    ax2.set_xlim(-4.3, 1.8)
    ax2.set_xlabel("Tam Modele Göre Fark (Yüzde Puan)", fontsize=9.5)
    ax2.set_title(f"Ablasyon Etkisi (Ref: Tam Model %{tam['test_dogruluk_yuzde']:.2f})", fontsize=11, fontweight="bold")
    ax2.grid(axis="x", alpha=0.35, color=GRID)
    for bar, d in zip(bars2, deltas):
        ax2.text(
            d - 0.12 if d < 0 else d + 0.12,
            bar.get_y() + bar.get_height()/2,
            f"{d:+.2f} puan", va="center",
            ha="right" if d < 0 else "left", fontsize=9, fontweight="bold",
            color=TERRA if d < 0 else TEAL,
        )

    fig.tight_layout()
    fig.savefig(OUT / "grafik_ablasyon.png", dpi=200, facecolor=BG)
    plt.close(fig)


def uret_bant_onemi():
    rapor = json.loads((KOK / "sonuclar/multispektral/bant_onemi.json").read_text())
    sirali = rapor["bantlar_sirali"]

    def renk(kod):
        if kod in ("B02", "B03", "B04"): return SLATE
        if kod in ("B05", "B06", "B07"): return OCHRE
        if kod in ("B08", "B8A"): return TEAL
        if kod in ("B11", "B12"): return TERRA
        return GRAY

    fig, ax = plt.subplots(figsize=(10.4, 5.2))
    fig.patch.set_facecolor(BG)
    etiketler = [f"{s['kod']} — {s['ad']} ({s['nm']})" for s in sirali]
    ortlar = [s["ort_dusus_puan"] for s in sirali]
    stdler = [s["std_dusus_puan"] for s in sirali]
    yp = np.arange(len(sirali))
    bars = ax.barh(yp, ortlar, xerr=stdler, color=[renk(s["kod"]) for s in sirali], height=0.64, capsize=2.5, ecolor=INK)
    ax.set_yticks(yp); ax.set_yticklabels(etiketler, fontsize=8.8)
    ax.invert_yaxis()
    ax.set_xlim(0, 69)
    ax.set_xlabel("Bant Karıştırıldığında Doğruluk Düşüşü (Yüzde Puan)", fontsize=9.5)
    ax.set_title("Sentinel-2 Spektral Bant Önem Sıralaması (5 Tekrarlı Permütasyon)", fontsize=11, fontweight="bold")
    ax.grid(axis="x", alpha=0.35, color=GRID)
    for b, v in zip(bars, ortlar):
        ax.text(b.get_width() + 1.1, b.get_y() + b.get_height()/2, f"-{v:.2f} puan", va="center", fontsize=8.4, fontweight="bold")

    lej = [
        Patch(facecolor=TERRA, label="SWIR (Kısa Dalga Kızılötesi)"),
        Patch(facecolor=TEAL, label="NIR (Yakın Kızılötesi)"),
        Patch(facecolor=SLATE, label="Görünür Işık (RGB)"),
        Patch(facecolor=OCHRE, label="Red Edge"),
        Patch(facecolor=GRAY, label="Atmosfer / Kıyı"),
    ]
    ax.legend(handles=lej, loc="lower right", frameon=True, facecolor=CARD, edgecolor=GRID, fontsize=8.4)
    fig.tight_layout()
    fig.savefig(OUT / "grafik_bant_onemi.png", dpi=200, facecolor=BG)
    plt.close(fig)


def uret_sinif_f1():
    met_tam = json.loads((KOK / "sonuclar/multispektral/tam_model/metrikler.json").read_text())
    met_rgb = json.loads((KOK / "sonuclar/multispektral/sadece_rgb/metrikler.json").read_text())
    f1_tam = [100 * met_tam["rapor"][s]["f1-score"] for s in SINIFLAR]
    f1_rgb = [100 * met_rgb["rapor"][s]["f1-score"] for s in SINIFLAR]
    fark = [a - b for a, b in zip(f1_tam, f1_rgb)]

    fig, ax = plt.subplots(figsize=(11.2, 4.7))
    fig.patch.set_facecolor(BG)
    x = np.arange(len(SINIFLAR))
    w = 0.36
    ax.bar(x - w/2, f1_rgb, w, label="Sadece RGB (ResSE-CNN)", color="#CFA7BC")
    ax.bar(x + w/2, f1_tam, w, label="13-Bant Tam Model (ResSE-CNN)", color=TEAL)
    ax.set_xticks(x)
    ax.set_xticklabels([SINIF_ADLARI[s] for s in SINIFLAR], rotation=24, ha="right", fontsize=9)
    ax.set_ylim(85, 102.8)
    ax.set_ylabel("F1 Skoru (%)", fontsize=9.5)
    ax.set_title("10 Sınıfın Tamamında 13-Bant Multispektral F1 Kazancı", fontsize=11, fontweight="bold")
    ax.grid(axis="y", alpha=0.35, color=GRID)
    ax.legend(loc="lower right", frameon=True, facecolor=CARD, edgecolor=GRID, fontsize=8.8)
    for i, (vr, vt, df) in enumerate(zip(f1_rgb, f1_tam, fark)):
        ax.text(i, max(vr, vt) + 0.45, f"+{df:.2f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold", color=TEAL)
    fig.tight_layout()
    fig.savefig(OUT / "grafik_sinif_f1.png", dpi=200, facecolor=BG)
    plt.close(fig)


def uret_kurtarilan_ve_tsne(t_x, t_y, t_dosyalar):
    cihaz = cihaz_sec_ms("auto")

    def yukle_ve_kos(ad):
        kayit = torch.load(KOK / "sonuclar/multispektral" / ad / "en_iyi_model.pt", map_location="cpu", weights_only=True)
        model = model_olustur_ms(kayit["ayar"])
        model.load_state_dict(kayit["agirliklar"])
        model.to(cihaz).eval()
        bantlar = kayit["ayar"]["bantlar"]
        ort, sp = kayit["istatistik"]
        olas, tems = [], []
        with torch.inference_mode():
            for bas in range(0, len(t_y), 256):
                parca = torch.from_numpy(t_x[bas:bas+256, bantlar].astype(np.float32)).to(cihaz)
                g = normalize_ms(parca, ort, sp)
                h = model.temsil(g)
                olas.append(model.bas(h).softmax(1).cpu().numpy())
                tems.append(h.cpu().numpy())
        return np.concatenate(olas), np.concatenate(tems)

    olas_tam, tem_tam = yukle_ve_kos("tam_model")
    olas_rgb, tem_rgb = yukle_ve_kos("sadece_rgb")
    k_ozet = json.loads((KOK / "sonuclar/multispektral/rgb_vs_13bant_ozet.json").read_text())
    secilen = [t_dosyalar.index(d) for d in k_ozet["secilen_kurtarilan_dosyalar"]]

    # Kurtarılan örnekler
    n = len(secilen)
    fig, axes = plt.subplots(2, n, figsize=(2.45 * n, 5.9), gridspec_kw={"hspace": 0.34, "wspace": 0.12})
    fig.patch.set_facecolor(BG)
    for col, idx in enumerate(secilen):
        axes[0, col].imshow(gorsel_hazirla(t_x[idx], RGB_INDEKSLERI))
        axes[0, col].set_xticks([]); axes[0, col].set_yticks([])
        g_ad = SINIF_ADLARI[SINIFLAR[t_y[idx]]]
        r_ad = SINIF_ADLARI[SINIFLAR[olas_rgb[idx].argmax()]]
        axes[0, col].set_title(f"Gerçek: {g_ad}\nRGB: {r_ad} (%{100*olas_rgb[idx].max():.0f})", fontsize=8.3, color=TERRA, fontweight="bold")

        axes[1, col].imshow(gorsel_hazirla(t_x[idx], NIR_RG_INDEKSLERI))
        axes[1, col].set_xticks([]); axes[1, col].set_yticks([])
        axes[1, col].set_title(f"NIR (B08-R-G)\n13-Bant: Doğru (%{100*olas_tam[idx].max():.0f})", fontsize=8.3, color=TEAL, fontweight="bold")
    fig.subplots_adjust(left=0.015, right=0.985, top=0.90, bottom=0.02)
    fig.savefig(OUT / "grafik_kurtarilan.png", dpi=200, facecolor=BG)
    plt.close(fig)

    # t-SNE
    sil_rgb = float(silhouette_score(tem_rgb, t_y))
    sil_tam = float(silhouette_score(tem_tam, t_y))
    p_rgb = TSNE(n_components=2, random_state=TOHUM, init="pca", learning_rate="auto", perplexity=35).fit_transform(tem_rgb)
    p_tam = TSNE(n_components=2, random_state=TOHUM, init="pca", learning_rate="auto", perplexity=35).fit_transform(tem_tam)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.2))
    fig.patch.set_facecolor(BG)
    palet = ["#2E6F95", "#1B6B4A", "#7DA84C", "#C25934", "#7C4D8B", "#B5852A", "#D4819B", "#4F555C", "#2A9D8F", "#1D3557"]
    for s_i, s_ad in enumerate(SINIFLAR):
        m = t_y == s_i
        ax1.scatter(p_rgb[m, 0], p_rgb[m, 1], s=10, alpha=0.75, color=palet[s_i], label=SINIF_ADLARI[s_ad])
        ax2.scatter(p_tam[m, 0], p_tam[m, 1], s=10, alpha=0.75, color=palet[s_i], label=SINIF_ADLARI[s_ad])
    ax1.set_title(f"Sadece RGB Öznitelik Uzayı (Silhouette: {sil_rgb:.3f})", fontsize=10.5, fontweight="bold")
    ax2.set_title(f"13-Bant Tam Model Öznitelik Uzayı (Silhouette: {sil_tam:.3f})", fontsize=10.5, fontweight="bold", color=TEAL)
    for ax in (ax1, ax2):
        ax.set_xticks([]); ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_visible(True); sp.set_edgecolor(GRID)
    ax2.legend(loc="center left", bbox_to_anchor=(1.02, 0.5), markerscale=2.0, frameon=True, facecolor=CARD, edgecolor=GRID, fontsize=8.5)
    fig.tight_layout()
    fig.savefig(OUT / "grafik_tsne.png", dpi=200, facecolor=BG, bbox_inches="tight")
    plt.close(fig)


def uret_cm_en_iyi():
    m = json.loads((KOK / "sonuclar/multispektral/residual_yok/metrikler.json").read_text())
    cm = np.array(m["karisiklik_matrisi"])
    fig, ax = plt.subplots(figsize=(6.8, 6.0))
    fig.patch.set_facecolor(BG)
    im = ax.imshow(cm, cmap="RdPu")
    ax.set_xticks(range(10)); ax.set_yticks(range(10))
    adlar = [SINIF_ADLARI[s] for s in SINIFLAR]
    ax.set_xticklabels(adlar, rotation=38, ha="right", fontsize=8.3)
    ax.set_yticklabels(adlar, fontsize=8.3)
    esik = cm.max() * 0.55
    for i in range(10):
        for j in range(10):
            v = cm[i, j]
            if v > 0 or i == j:
                ax.text(j, i, str(v), ha="center", va="center", fontsize=8,
                        fontweight="bold" if i == j else "normal",
                        color="white" if v > esik else INK)
    ax.set_xlabel("Tahmin Edilen Sınıf", fontsize=9.2)
    ax.set_ylabel("Gerçek Sınıf", fontsize=9.2)
    ax.set_title("En İyi Model: 13-Bant SE-CNN (%97,93 · 2644/2700)", fontsize=10.5, fontweight="bold", pad=10)
    for sp in ax.spines.values():
        sp.set_visible(True); sp.set_edgecolor(GRID)
    fig.tight_layout()
    fig.savefig(OUT / "grafik_cm_en_iyi.png", dpi=200, facecolor=BG)
    plt.close(fig)


def main():
    print("Sunum görselleri üretiliyor...", flush=True)
    uret_10_sinif_galeri()
    _tek_egri_uret(KOK / "sonuclar/sade/gecmis.csv", 6, "Basit MLP", "egri_sade.png")
    _tek_egri_uret(KOK / "sonuclar/gelismis/gecmis.csv", 117, "Geliştirilmiş MLP", "egri_gelismis.png")
    _tek_egri_uret(KOK / "sonuclar/oznitelik/gecmis.csv", 23, "Öznitelik MLP", "egri_oznitelik.png")
    _tek_egri_uret(KOK / "sonuclar/cnn/gecmis.csv", 95, "Sade CNN (RGB)", "egri_cnn.png")
    uret_13bant_egitim_karsilastirma()
    uret_ablasyon_grafigi()
    uret_bant_onemi()
    uret_sinif_f1()
    uret_cm_en_iyi()
    t_x, t_y, t_dosyalar = yukle_ms("test")
    uret_13_bant_seridi(t_x, t_y, t_dosyalar)
    uret_kurtarilan_ve_tsne(t_x, t_y, t_dosyalar)
    print("Tüm sunum görselleri hazır:", OUT, flush=True)


if __name__ == "__main__":
    main()
