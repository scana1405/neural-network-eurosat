"""Sunum için yüksek çözünürlüklü, Dino Atlas temalı Sade CNN ve 13-Bant ResSE-CNN mimari diyagramları üretir.

Her iki diyagramda da projedeki gerçek eğitilmiş modellerin gerçek ara katman
öznitelik haritaları (feature maps) ve kesin parametre sayıları kullanılır.
"""
from pathlib import Path
import sys

import numpy as np
from PIL import Image
import tifffile
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

ROOT = Path("/Users/selimcanaydin/Desktop/siniraglari")
sys.path.insert(0, str(ROOT))

from cikarim import modeli_yukle, goruntu_hazirla
from model import girdi_hazirla, normalize_et
from veri import SINIFLAR, SINIF_ADLARI
from multispektral.model_ms import ResSECNN

ASSETS = ROOT / "sunum/assets"
OUT_SADE = ASSETS / "mimari_sade_cnn.png"
OUT_RESSE = ASSETS / "mimari_resse_cnn.png"

# Dino Atlas renk paleti (sunum/index.html ile birebir uyumlu)
C_BG = "#FFF9FB"
C_CARD = "#FFFFFF"
C_SOFT = "#FCEBF2"
C_BORDER = "#F0BBD0"
C_INK = "#503245"
C_MUTED = "#775A6B"
C_BERRY = "#B92967"
C_BERRY_BG = "#FCE0ED"
C_LILAC = "#6C56A8"
C_LILAC_BG = "#EEE8FA"
C_MINT = "#19876E"
C_MINT_BG = "#E4F5EE"
C_HONEY = "#B45309"
C_HONEY_BG = "#FEF3C7"

plt.rcParams["font.family"] = "DejaVu Sans"


def count_params(modules):
    return sum(p.numel() for m in modules for p in m.parameters())


def pick_diverse_maps(tensor, k=3):
    arr = tensor[0].detach().cpu().numpy()
    scores = arr.std(axis=(1, 2)) * (arr.mean(axis=(1, 2)) + 1e-4)
    order = np.argsort(scores)[::-1]
    selected, vecs = [], []
    for idx in order:
        v = arr[idx].ravel()
        vn = v / (np.linalg.norm(v) + 1e-8)
        if all(abs(np.dot(vn, sv)) < 0.85 for sv in vecs):
            selected.append((int(idx), arr[idx]))
            vecs.append(vn)
        if len(selected) == k:
            break
    while len(selected) < k:
        idx = int(order[len(selected)])
        selected.append((idx, arr[idx]))
    return selected


def draw_box(ax, x, y, w, h, fc=C_CARD, ec=C_BORDER, lw=1.8, r=0.014, ls="-", zorder=2):
    p = FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0.003,rounding_size={r}",
                       facecolor=fc, edgecolor=ec, linewidth=lw, linestyle=ls, zorder=zorder)
    ax.add_patch(p)
    return p


def draw_arrow(ax, x1, y1, x2, y2, color=C_MUTED, lw=2.0, rad=0.0, ls="-", zorder=4):
    a = FancyArrowPatch((x1, y1), (x2, y2),
                        connectionstyle=f"arc3,rad={rad}",
                        arrowstyle="-|>,head_length=7,head_width=4.5",
                        color=color, linewidth=lw, linestyle=ls, zorder=zorder)
    ax.add_patch(a)
    return a


# =====================================================================
# 1. SADE CNN MİMARİ DİYAGRAMI (RGB 3-Bant · 94.986 Parametre)
# =====================================================================
def generate_sade_cnn():
    img_path = ROOT / "archive/EuroSAT/River/River_1079.jpg"
    if not img_path.is_file():
        img_path = sorted((ROOT / "archive/EuroSAT/River").glob("*.jpg"))[0]
    pil_img = Image.open(img_path).convert("RGB")
    rgb_np = np.asarray(pil_img, dtype=np.uint8)

    model, kayit, cihaz = modeli_yukle(ROOT / "sonuclar/cnn/en_iyi_model.pt", cihaz="cpu")
    x_raw = girdi_hazirla(goruntu_hazirla(pil_img), kayit["ayar"])
    x = normalize_et(x_raw.to(cihaz), *kayit["istatistik"])

    with torch.inference_mode():
        b1 = model.ag[3](model.ag[2](model.ag[1](model.ag[0](x))))
        b2 = model.ag[7](model.ag[6](model.ag[5](model.ag[4](b1))))
        b3 = model.ag[11](model.ag[10](model.ag[9](model.ag[8](b2))))
        gap = model.ag[13](model.ag[12](b3))
        logits = model.ag[14](gap)[0].cpu().numpy()
        probs = torch.softmax(torch.from_numpy(logits), dim=0).numpy()

    p_b1 = count_params(model.ag[0:4])
    p_b2 = count_params(model.ag[4:8])
    p_b3 = count_params(model.ag[8:12])
    p_fc = count_params(model.ag[12:15])
    p_tot = p_b1 + p_b2 + p_b3 + p_fc
    print(f"Sade CNN params: B1={p_b1:,}, B2={p_b2:,}, B3={p_b3:,}, FC={p_fc:,}, Total={p_tot:,}")

    b1_maps = pick_diverse_maps(b1, 4)
    b2_maps = pick_diverse_maps(b2, 4)
    b3_maps = pick_diverse_maps(b3, 4)
    flat = gap[0].cpu().numpy()
    top_idx = np.argsort(probs)[::-1]

    fig = plt.figure(figsize=(16, 8.2), dpi=200, facecolor=C_BG)
    ax = fig.add_axes([0, 0, 1, 1], facecolor="none")
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")

    # 6 Aşama Kutusu (üst şerit: y=0.14..0.95)
    stages = [
        {"x": 0.018, "w": 0.138, "ec": C_BERRY, "bc": C_BERRY, "bg": C_BERRY_BG,
         "step": "1. GİRİŞ", "title": "RGB Uydu Görüntüsü", "shape": "64 × 64 × 3",
         "layers": ["3 Kanal (R, G, B)", "Normalizasyon (μ, σ)", "D4 Artırma (Eğitimde)"],
         "param": "0 parametre"},
        {"x": 0.178, "w": 0.150, "ec": C_LILAC, "bc": C_LILAC, "bg": C_LILAC_BG,
         "step": "2. EVRİŞİM BLOK 1", "title": "Kenar & Çizgi Çıkarımı", "shape": "32 × 32 × 32",
         "layers": ["Conv2d 3×3 (3→32, p=1)", "BatchNorm2d + ReLU", "MaxPool2d (2×2, ÷2)"],
         "param": f"{p_b1:,} param".replace(",", ".")},
        {"x": 0.350, "w": 0.150, "ec": "#5B42A6", "bc": "#5B42A6", "bg": C_LILAC_BG,
         "step": "3. EVRİŞİM BLOK 2", "title": "Doku & Bölge Ayrımı", "shape": "16 × 16 × 64",
         "layers": ["Conv2d 3×3 (32→64, p=1)", "BatchNorm2d + ReLU", "MaxPool2d (2×2, ÷2)"],
         "param": f"{p_b2:,} param".replace(",", ".")},
        {"x": 0.522, "w": 0.150, "ec": "#3B5BDB", "bc": "#3B5BDB", "bg": "#E8EEFF",
         "step": "4. EVRİŞİM BLOK 3", "title": "Nesne & Kavram Haritası", "shape": "8 × 8 × 128",
         "layers": ["Conv2d 3×3 (64→128, p=1)", "BatchNorm2d + ReLU", "MaxPool2d (2×2, ÷2)"],
         "param": f"{p_b3:,} param".replace(",", ".")},
        {"x": 0.694, "w": 0.120, "ec": "#0891B2", "bc": "#0891B2", "bg": "#E0F4F8",
         "step": "5. HAVUZLAMA", "title": "Global Avg Pool", "shape": "128 sayı",
         "layers": ["AdaptiveAvgPool2d(1)", "Her 8×8 harita → 1 sayı", "Flatten (128 vektör)"],
         "param": "0 parametre"},
        {"x": 0.836, "w": 0.146, "ec": C_MINT, "bc": C_MINT, "bg": C_MINT_BG,
         "step": "6. SINIFLANDIRICI", "title": "Linear + Softmax", "shape": "10 sınıf (%)",
         "layers": ["Linear (128 → 10)", "Softmax (Toplam %100)", "Loss: Cross-Entropy"],
         "param": f"{p_fc:,} param".replace(",", ".")},
    ]

    for st in stages:
        draw_box(ax, st["x"], 0.145, st["w"], 0.815, fc=C_CARD, ec=st["ec"], lw=2.0, r=0.015)
        # Rozet
        draw_box(ax, st["x"] + 0.009, 0.903, st["w"] - 0.018, 0.042, fc=st["bc"], ec="none", lw=0, r=0.009, zorder=3)
        ax.text(st["x"] + st["w"]/2, 0.924, st["step"], ha="center", va="center",
                fontsize=9.5, fontweight="bold", color="white", zorder=4)
        # Başlık
        ax.text(st["x"] + st["w"]/2, 0.873, st["title"], ha="center", va="center",
                fontsize=10.8, fontweight="bold", color=C_INK, zorder=4)
        # Boyut hapı
        draw_box(ax, st["x"] + 0.012, 0.818, st["w"] - 0.024, 0.036, fc=st["bg"], ec=st["ec"], lw=1.0, r=0.008, zorder=3)
        ax.text(st["x"] + st["w"]/2, 0.836, st["shape"], ha="center", va="center",
                fontsize=9.8, fontweight="bold", color=st["ec"], family="monospace", zorder=4)
        # Alt katman kutusu
        draw_box(ax, st["x"] + 0.008, 0.215, st["w"] - 0.016, 0.125, fc="#FAF7FA", ec="#E5D5E2", lw=1.0, r=0.009, zorder=3)
        for li, ltxt in enumerate(st["layers"]):
            ax.text(st["x"] + st["w"]/2, 0.312 - li * 0.036, ltxt, ha="center", va="center",
                    fontsize=8.3, color=C_INK, fontweight="bold" if li == 0 else "normal", zorder=4)
        # Parametre etiketi
        ax.text(st["x"] + st["w"]/2, 0.175, st["param"], ha="center", va="center",
                fontsize=8.8, fontweight="bold", color=st["ec"], family="monospace", zorder=4)

    # Oklar
    for i in range(len(stages) - 1):
        x1 = stages[i]["x"] + stages[i]["w"] + 0.003
        x2 = stages[i+1]["x"] - 0.003
        draw_arrow(ax, x1, 0.56, x2, 0.56, color=C_BERRY, lw=2.3)

    # Aşama 1: RGB görsel + R, G, B kanalları
    ax_in = fig.add_axes([0.037, 0.53, 0.100, 0.24])
    ax_in.imshow(rgb_np)
    ax_in.set_title("River_1079.jpg", fontsize=8.5, fontweight="bold", color=C_INK, pad=4)
    ax_in.set_xticks([]); ax_in.set_yticks([])
    for sp in ax_in.spines.values():
        sp.set_edgecolor(C_BERRY); sp.set_linewidth(1.5)

    for idx, (lbl, cmap) in enumerate([("R", "Reds"), ("G", "Greens"), ("B", "Blues")]):
        ax_c = fig.add_axes([0.028 + idx * 0.041, 0.385, 0.036, 0.095])
        ax_c.imshow(rgb_np[:, :, idx], cmap=cmap)
        ax_c.set_title(lbl, fontsize=8, fontweight="bold", color=C_MUTED, pad=2)
        ax_c.set_xticks([]); ax_c.set_yticks([])

    # Aşama 2, 3, 4: 2x2 gerçek feature mapler
    def draw_fmaps(sx, maps, cmap, note):
        wc, hc = 0.058, 0.155
        x0 = sx + 0.014
        pos = [(x0, 0.60), (x0 + wc + 0.006, 0.60), (x0, 0.415), (x0 + wc + 0.006, 0.415)]
        for (ch, fm), (px, py) in zip(maps, pos):
            am = fig.add_axes([px, py, wc, hc])
            am.imshow(fm, cmap=cmap, interpolation="nearest")
            am.set_title(f"#{ch}", fontsize=7.8, color=C_MUTED, pad=2)
            am.set_xticks([]); am.set_yticks([])
            for sp in am.spines.values():
                sp.set_edgecolor("#DFD2E8"); sp.set_linewidth(0.8)
        ax.text(sx + 0.075, 0.370, note, ha="center", va="center", fontsize=8.0, color=C_MUTED, style="italic")

    draw_fmaps(0.178, b1_maps, "magma", "Gerçek çıktı: nehir kenarları")
    draw_fmaps(0.350, b2_maps, "viridis", "Gerçek çıktı: su / kıyı dokusu")
    draw_fmaps(0.522, b3_maps, "plasma", "Gerçek çıktı: 8×8 su şeridi")

    # Aşama 5: GAP çubukları
    ax_gap = fig.add_axes([0.708, 0.39, 0.092, 0.38])
    g20 = flat[:20]
    cols = plt.cm.GnBu(np.clip(g20 / (g20.max() + 1e-6), 0.18, 0.95))
    ax_gap.barh(np.arange(20)[::-1], g20, color=cols, height=0.76)
    ax_gap.set_title("İlk 20 / 128 özet", fontsize=8.2, color="#0E7490", pad=4)
    ax_gap.set_xticks([]); ax_gap.set_yticks([])
    for sp in ["top", "right", "bottom"]:
        ax_gap.spines[sp].set_visible(False)
    ax_gap.spines["left"].set_color("#0891B2")
    ax_gap.set_facecolor("#F4FBFD")

    # Aşama 6: Softmax
    ax_sm = fig.add_axes([0.848, 0.39, 0.122, 0.38])
    top5 = top_idx[:5]
    lbls = [SINIF_ADLARI[SINIFLAR[i]] for i in top5]
    vals = [probs[i] * 100 for i in top5]
    y_pos = np.arange(5)[::-1] * 1.35
    ax_sm.barh(y_pos, [max(v, 1.8) for v in vals], color=[C_MINT] + ["#D8CFD6"]*4, height=0.46)
    ax_sm.set_xlim(0, 110); ax_sm.set_ylim(-0.6, 6.4)
    ax_sm.set_xticks([]); ax_sm.set_yticks([])
    for sp in ["top", "right", "bottom"]:
        ax_sm.spines[sp].set_visible(False)
    ax_sm.spines["left"].set_color(C_MINT)
    ax_sm.set_facecolor("#F5FBF8")
    for y, l, v in zip(y_pos, lbls, vals):
        ax_sm.text(2.5, y + 0.44, l, va="center", ha="left", fontsize=8.2,
                   fontweight="bold" if v > 50 else "normal", color=C_MINT if v > 50 else C_INK)
        ax_sm.text(107, y + 0.44, f"%{v:.2f}", va="center", ha="right", fontsize=8.0,
                   fontweight="bold", color=C_MINT if v > 50 else C_MUTED)

    # Alt Özet Şeridi
    draw_box(ax, 0.018, 0.025, 0.964, 0.095, fc=C_INK, ec="none", lw=0, r=0.014, zorder=3)
    ax.text(0.50, 0.088,
            "ALTIN KURAL:   Görüntü boyutu yarıya inerek küçülür (64×64 → 32×32 → 16×16 → 8×8)   •   Kanal sayısı ikiye katlanarak anlam derinleşir (3 → 32 → 64 → 128)",
            ha="center", va="center", fontsize=10.8, fontweight="bold", color="#FCE0ED", zorder=4)
    ax.text(0.50, 0.050,
            f"Toplam Parametre: 960 + 18.624 + 74.112 + 1.290 = 94.986  (Basit MLP'den 68× küçük)   |   Aktivasyon: ReLU   |   Optimizer: Adam   |   Test Doğruluğu: %97,15",
            ha="center", va="center", fontsize=9.6, color="#E4F5EE", family="monospace", zorder=4)

    fig.savefig(OUT_SADE, dpi=200, facecolor=C_BG)
    plt.close(fig)
    print(f"Kaydedildi: {OUT_SADE}")


# =====================================================================
# 2. 13-BANT MULTİSPEKTRAL ResSE-CNN & ABLASYON MİMARİ DİYAGRAMI
# =====================================================================
def generate_resse_cnn():
    # Gerçek 13-bant Nehir .tif görüntüsünü yükle
    tif_path = ROOT / "sunum/assets/demo_tif_dosyalari/09_Nehir_River.tif"
    arr13 = tifffile.imread(str(tif_path)).astype(np.float32)  # (64, 64, 13)

    # En iyi 13-bant modeli yükle (residual_yok = SE-CNN %97.93) ve tam_model parametrelerini de hesapla
    ckpt = torch.load(ROOT / "sonuclar/multispektral/residual_yok/en_iyi_model.pt", map_location="cpu", weights_only=True)
    se_model = ResSECNN(giris_kanali=13, filtreler=(16, 32, 64), residual=False, se=True, dropout=0.2)
    se_model.load_state_dict(ckpt["agirliklar"], strict=True)
    se_model.eval()

    full_model = ResSECNN(giris_kanali=13, filtreler=(16, 32, 64), residual=True, se=True, dropout=0.2)
    p_full = sum(p.numel() for p in full_model.parameters())
    p_se = sum(p.numel() for p in se_model.parameters())
    p_stem = sum(p.numel() for p in full_model.kok.parameters())
    p_s1 = sum(p.numel() for p in full_model.ozellik_cikarici[0].parameters())
    p_s2 = sum(p.numel() for p in full_model.ozellik_cikarici[1].parameters())
    p_s3 = sum(p.numel() for p in full_model.ozellik_cikarici[2].parameters())
    p_head = sum(p.numel() for p in full_model.bas.parameters())
    print(f"ResSE-CNN params: Stem={p_stem:,}, S1={p_s1:,}, S2={p_s2:,}, S3={p_s3:,}, Head={p_head:,}, Full={p_full:,}, SE-only={p_se:,}")

    # Girdiyi normalize et ve geçir
    ortalama, sapma = ckpt["istatistik"]
    mean = np.array(ortalama, dtype=np.float32)[:, None, None]
    std = np.array(sapma, dtype=np.float32)[:, None, None]
    x_np = (arr13.transpose(2, 0, 1) - mean) / std
    x = torch.from_numpy(x_np[None])

    with torch.inference_mode():
        h_stem = se_model.kok(x)                              # (1, 16, 32, 32)
        h_s1 = se_model.ozellik_cikarici[0](h_stem)           # (1, 16, 32, 32)
        h_s2 = se_model.ozellik_cikarici[1](h_s1)             # (1, 32, 16, 16)
        h_s3 = se_model.ozellik_cikarici[2](h_s2)             # (1, 64, 8, 8)
        h_gap = h_s3.mean((2, 3))
        logits = se_model.bas(h_gap)[0].cpu().numpy()
        probs = torch.softmax(torch.from_numpy(logits), dim=0).numpy()

    top_idx = np.argsort(probs)[::-1]
    print(f"13-Bant tahmin: {SINIF_ADLARI[SINIFLAR[top_idx[0]]]} ({probs[top_idx[0]]*100:.2f}%)")

    # RGB, NIR (B08-R-G) ve SWIR2 (B12) görselleştirmesi
    def stretch(img):
        lo, hi = np.percentile(img, 2), np.percentile(img, 98)
        return np.clip((img - lo) / (hi - lo + 1e-6), 0, 1)

    rgb_vis = np.stack([stretch(arr13[:, :, 3]), stretch(arr13[:, :, 2]), stretch(arr13[:, :, 1])], axis=-1)
    nir_vis = np.stack([stretch(arr13[:, :, 7]), stretch(arr13[:, :, 3]), stretch(arr13[:, :, 2])], axis=-1)
    swir_vis = stretch(arr13[:, :, 11])

    s1_map = pick_diverse_maps(h_s1, 2)
    s2_map = pick_diverse_maps(h_s2, 2)
    s3_map = pick_diverse_maps(h_s3, 2)

    fig = plt.figure(figsize=(16, 8.6), dpi=200, facecolor=C_BG)
    ax = fig.add_axes([0, 0, 1, 1], facecolor="none")
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")

    # ================= ÜST BÖLÜM: ANA MİMARİ AKIŞI (y=0.45..0.96) =================
    ax.text(0.018, 0.980, "ANA MİMARİ AKIŞI  ·  13-Bant Multispektral ResSE-CNN (82.442 param)  →  Ablasyon Kazananı: Residual Yok = SE-CNN (79.690 param, %97,93)",
            fontsize=10.0, fontweight="bold", color=C_BERRY, family="monospace")

    # 6 Ana Kutu
    top_boxes = [
        {"x": 0.018, "w": 0.140, "ec": C_BERRY, "bc": C_BERRY, "bg": C_BERRY_BG,
         "step": "1. GİRİŞ (13 BANT)", "title": "Sentinel-2 Küpü", "shape": "64 × 64 × 13",
         "sub": "RGB + RedEdge\nNIR (B08) + SWIR (B12)"},
        {"x": 0.178, "w": 0.118, "ec": C_LILAC, "bc": C_LILAC, "bg": C_LILAC_BG,
         "step": "2. KÖK (STEM)", "title": "İlk İndirme", "shape": "32 × 32 × 16",
         "sub": f"Conv 3×3 (s=2)\nBN + ReLU\n{p_stem:,} param".replace(",", ".")},
        {"x": 0.316, "w": 0.155, "ec": C_MINT, "bc": C_MINT, "bg": C_MINT_BG,
         "step": "3. ResSE AŞAMA 1", "title": "16 Kanal · s=1", "shape": "32 × 32 × 16",
         "sub": f"2× Conv 3×3 + SE\n+ Skip (opsiyonel)\n{p_s1:,} param".replace(",", ".")},
        {"x": 0.491, "w": 0.155, "ec": C_MINT, "bc": C_MINT, "bg": C_MINT_BG,
         "step": "4. ResSE AŞAMA 2", "title": "32 Kanal · s=2", "shape": "16 × 16 × 32",
         "sub": f"2× Conv 3×3 + SE\n+ Skip (opsiyonel)\n{p_s2:,} param".replace(",", ".")},
        {"x": 0.666, "w": 0.155, "ec": C_MINT, "bc": C_MINT, "bg": C_MINT_BG,
         "step": "5. ResSE AŞAMA 3", "title": "64 Kanal · s=2", "shape": "8 × 8 × 64",
         "sub": f"2× Conv 3×3 + SE\n+ Skip (opsiyonel)\n{p_s3:,} param".replace(",", ".")},
        {"x": 0.841, "w": 0.141, "ec": C_HONEY, "bc": C_HONEY, "bg": C_HONEY_BG,
         "step": "6. KARAR BAŞI", "title": "GAP + Sınıflandırıcı", "shape": "64 → 10 (%)",
         "sub": f"GAP(64) → Drop(0,2)\nLinear(64→10)+Softmax\n{p_head:,} param".replace(",", ".")},
    ]

    for tb in top_boxes:
        draw_box(ax, tb["x"], 0.465, tb["w"], 0.480, fc=C_CARD, ec=tb["ec"], lw=1.9, r=0.014)
        draw_box(ax, tb["x"] + 0.008, 0.895, tb["w"] - 0.016, 0.038, fc=tb["bc"], ec="none", lw=0, r=0.008, zorder=3)
        ax.text(tb["x"] + tb["w"]/2, 0.914, tb["step"], ha="center", va="center",
                fontsize=8.8, fontweight="bold", color="white", zorder=4)
        ax.text(tb["x"] + tb["w"]/2, 0.868, tb["title"], ha="center", va="center",
                fontsize=10.2, fontweight="bold", color=C_INK, zorder=4)
        draw_box(ax, tb["x"] + 0.010, 0.818, tb["w"] - 0.020, 0.033, fc=tb["bg"], ec=tb["ec"], lw=1.0, r=0.007, zorder=3)
        ax.text(tb["x"] + tb["w"]/2, 0.834, tb["shape"], ha="center", va="center",
                fontsize=9.2, fontweight="bold", color=tb["ec"], family="monospace", zorder=4)
        ax.text(tb["x"] + tb["w"]/2, 0.525, tb["sub"], ha="center", va="center",
                fontsize=8.3, color=C_INK, linespacing=1.35, zorder=4)

    # Ana yatay oklar
    for i in range(len(top_boxes) - 1):
        x1 = top_boxes[i]["x"] + top_boxes[i]["w"] + 0.002
        x2 = top_boxes[i+1]["x"] - 0.002
        draw_arrow(ax, x1, 0.70, x2, 0.70, color=C_BERRY, lw=2.2)

    # 3 ResSE Aşamasının üstünde kesikli Skip Bağlantısı yayları (Ablasyon notu)
    for sx in [0.316, 0.491, 0.666]:
        draw_arrow(ax, sx + 0.022, 0.944, sx + 0.133, 0.944, color=C_BERRY, lw=1.5, rad=-0.14, ls="--", zorder=5)
        ax.text(sx + 0.0775, 0.955, "+x Skip (Ablasyon)", ha="center", va="center",
                fontsize=7.2, fontweight="bold", color=C_BERRY,
                bbox=dict(boxstyle="round,pad=0.14", fc=C_BERRY_BG, ec="none"), zorder=6)

    # Kutu 1 içi: RGB, NIR, SWIR2 gerçek görüntüler
    for idx, (im, lbl, cm) in enumerate([(rgb_vis, "RGB", None), (nir_vis, "NIR", None), (swir_vis, "SWIR2", "inferno")]):
        ai = fig.add_axes([0.026 + idx * 0.042, 0.625, 0.039, 0.145])
        ai.imshow(im, cmap=cm)
        ai.set_title(lbl, fontsize=7.8, fontweight="bold", color=C_BERRY, pad=2)
        ai.set_xticks([]); ai.set_yticks([])
        for sp in ai.spines.values():
            sp.set_edgecolor(C_BERRY); sp.set_linewidth(1.0)
    ax.text(0.088, 0.595, "13 bant tek tensörde", ha="center", va="center", fontsize=7.6, color=C_MUTED, style="italic")

    # Kutu 2 içi: Stem görsel açıklaması
    draw_box(ax, 0.188, 0.620, 0.098, 0.165, fc="#FAF7FA", ec=C_LILAC, lw=1.0, r=0.008, zorder=3)
    ax.text(0.237, 0.740, "MaxPool yerine", ha="center", va="center", fontsize=8.0, color=C_MUTED, zorder=4)
    ax.text(0.237, 0.703, "Stride = 2", ha="center", va="center", fontsize=9.8, fontweight="bold", color=C_LILAC, zorder=4)
    ax.text(0.237, 0.655, "13 bandı ilk adımda\n16 kanala harmanlar", ha="center", va="center", fontsize=7.6, color=C_INK, zorder=4)

    # Kutu 3, 4, 5 içi: Gerçek 13-bant feature mapler (yan yana 2 adet)
    for sx, maps, cmap in [(0.316, s1_map, "magma"), (0.491, s2_map, "viridis"), (0.666, s3_map, "plasma")]:
        for mi, (ch, fm) in enumerate(maps):
            am = fig.add_axes([sx + 0.015 + mi * 0.066, 0.625, 0.059, 0.148])
            am.imshow(fm, cmap=cmap, interpolation="nearest")
            am.set_title(f"#{ch}", fontsize=7.5, color=C_MUTED, pad=2)
            am.set_xticks([]); am.set_yticks([])
            for sp in am.spines.values():
                sp.set_edgecolor("#C9E5DA"); sp.set_linewidth(0.9)
        ax.text(sx + 0.0775, 0.596, "SE ile ağırlıklandırılmış çıktı", ha="center", va="center",
                fontsize=7.4, color=C_MINT, style="italic")

    # Kutu 6 içi: Gerçek 13-bant Softmax sonucu
    ax_sm2 = fig.add_axes([0.852, 0.610, 0.118, 0.180])
    t3 = top_idx[:3]
    l3 = [SINIF_ADLARI[SINIFLAR[i]] for i in t3]
    v3 = [probs[i] * 100 for i in t3]
    yp3 = np.arange(3)[::-1] * 1.45
    ax_sm2.barh(yp3, [max(v, 2.0) for v in v3], color=[C_MINT, "#D8CFD6", "#D8CFD6"], height=0.52)
    ax_sm2.set_xlim(0, 110); ax_sm2.set_ylim(-0.6, 4.0)
    ax_sm2.set_xticks([]); ax_sm2.set_yticks([])
    for sp in ["top", "right", "bottom"]:
        ax_sm2.spines[sp].set_visible(False)
    ax_sm2.spines["left"].set_color(C_HONEY)
    ax_sm2.set_facecolor("#FFFDF6")
    for y, l, v in zip(yp3, l3, v3):
        ax_sm2.text(2.5, y + 0.52, l, va="center", ha="left", fontsize=7.8,
                    fontweight="bold" if v > 50 else "normal", color=C_MINT if v > 50 else C_INK)
        ax_sm2.text(107, y + 0.52, f"%{v:.2f}", va="center", ha="right", fontsize=7.6,
                    fontweight="bold", color=C_MINT if v > 50 else C_MUTED)

    # ================= ALT BÖLÜM: İKİ BÜYÜK DETAY ZOOM KUTUSU (y=0.03..0.42) =================
    # SOL ZOOM: ResSE Bloğunun İçi (x=0.018..0.520)
    draw_box(ax, 0.018, 0.030, 0.502, 0.395, fc=C_CARD, ec=C_MINT, lw=2.0, r=0.015)
    draw_box(ax, 0.030, 0.370, 0.255, 0.038, fc=C_MINT, ec="none", lw=0, r=0.008, zorder=3)
    ax.text(0.1575, 0.389, "YAKIN ÇEKİM A · BİR ResSE BLOĞUNUN İÇİ", ha="center", va="center",
            fontsize=9.0, fontweight="bold", color="white", zorder=4)
    ax.text(0.505, 0.389, "Ablasyon anahtarı: Residual & SE aç/kapa", ha="right", va="center",
            fontsize=8.2, color=C_MUTED, style="italic", zorder=4)

    # Ana yol mikro kutuları (y=0.145..0.245)
    micro_a = [
        (0.032, 0.048, "x", C_SOFT, C_BERRY),
        (0.098, 0.088, "Conv 3×3\nBN + ReLU", C_LILAC_BG, C_LILAC),
        (0.204, 0.084, "Conv 3×3\nBatchNorm", C_LILAC_BG, C_LILAC),
        (0.306, 0.072, "SE-Block\n(Dikkat)", C_BERRY_BG, C_BERRY),
        (0.398, 0.036, "+", C_MINT_BG, C_MINT),
        (0.452, 0.056, "ReLU\nÇıkış", C_MINT_BG, C_MINT),
    ]
    for mx, mw, mlbl, mfc, mec in micro_a:
        draw_box(ax, mx, 0.145, mw, 0.095, fc=mfc, ec=mec, lw=1.6, r=0.010, zorder=3)
        ax.text(mx + mw/2, 0.192, mlbl, ha="center", va="center",
                fontsize=8.6 if mlbl != "+" else 14, fontweight="bold", color=mec, zorder=4)

    for i in range(len(micro_a) - 1):
        x1 = micro_a[i][0] + micro_a[i][1] + 0.002
        x2 = micro_a[i+1][0] - 0.002
        draw_arrow(ax, x1, 0.192, x2, 0.192, color=C_INK, lw=1.8)

    # Skip connection üst yolu (x'ten +'ya)
    draw_box(ax, 0.185, 0.285, 0.145, 0.055, fc=C_BERRY_BG, ec=C_BERRY, lw=1.5, ls="--", r=0.009, zorder=3)
    ax.text(0.2575, 0.312, "Kısayol (Skip): 1×1 Conv + BN", ha="center", va="center",
            fontsize=8.0, fontweight="bold", color=C_BERRY, zorder=4)
    draw_arrow(ax, 0.056, 0.242, 0.183, 0.312, color=C_BERRY, lw=1.8, rad=-0.20, ls="--")
    draw_arrow(ax, 0.332, 0.312, 0.416, 0.242, color=C_BERRY, lw=1.8, rad=-0.20, ls="--")

    # Alt ablasyon bulgusu bandı (Sol kutu içi)
    draw_box(ax, 0.032, 0.048, 0.474, 0.072, fc=C_MINT_BG, ec=C_MINT, lw=1.2, r=0.009, zorder=3)
    ax.text(0.269, 0.084,
            "ABLASYON KEŞFİ: Bu 3 bloklu sığ ağda kesikli Skip yolunu çıkarmak (Residual Yok = 13-Bant SE-CNN)\nparametreleri 79.690'a düşürdü ve test doğruluğunu %97,44 → %97,93 (+0,48 puan) ile zirveye taşıdı!",
            ha="center", va="center", fontsize=8.1, fontweight="bold", color=C_INK, linespacing=1.35, zorder=4)

    # SAĞ ZOOM: SE-Block (Kanal Dikkat) İçi (x=0.538..0.982)
    draw_box(ax, 0.538, 0.030, 0.444, 0.395, fc=C_CARD, ec=C_BERRY, lw=2.0, r=0.015)
    draw_box(ax, 0.550, 0.370, 0.255, 0.038, fc=C_BERRY, ec="none", lw=0, r=0.008, zorder=3)
    ax.text(0.6775, 0.389, "YAKIN ÇEKİM B · SE-BLOCK (KANAL DİKKAT)", ha="center", va="center",
            fontsize=9.0, fontweight="bold", color="white", zorder=4)
    ax.text(0.968, 0.389, "Her fotoğrafa özel mikser", ha="right", va="center",
            fontsize=8.2, color=C_MUTED, style="italic", zorder=4)

    micro_b = [
        (0.552, 0.068, "Harita\nH×W×C", C_LILAC_BG, C_LILAC),
        (0.635, 0.068, "Squeeze\nGAP (C)", "#E0F4F8", "#0891B2"),
        (0.718, 0.078, "Excite 1\nC→C/4\n+ ReLU", C_BERRY_BG, C_BERRY),
        (0.811, 0.080, "Excite 2\nC/4→C\n+ Sigmoid", C_BERRY_BG, C_BERRY),
        (0.906, 0.062, "×\nÖlçekle", C_MINT_BG, C_MINT),
    ]
    for mx, mw, mlbl, mfc, mec in micro_b:
        draw_box(ax, mx, 0.195, mw, 0.115, fc=mfc, ec=mec, lw=1.6, r=0.010, zorder=3)
        ax.text(mx + mw/2, 0.252, mlbl, ha="center", va="center",
                fontsize=8.2, fontweight="bold", color=mec, zorder=4)

    for i in range(len(micro_b) - 1):
        x1 = micro_b[i][0] + micro_b[i][1] + 0.002
        x2 = micro_b[i+1][0] - 0.002
        draw_arrow(ax, x1, 0.252, x2, 0.252, color=C_INK, lw=1.8)

    # Orijinal haritadan x'e alt geçiş oku
    draw_arrow(ax, 0.586, 0.192, 0.937, 0.192, color=C_LILAC, lw=1.7, rad=0.14)
    ax.text(0.761, 0.145, "Orijinal C kanal  ×  0–1 arası öğrenilen önem ağırlığı",
            ha="center", va="center", fontsize=8.0, fontweight="bold", color=C_LILAC,
            bbox=dict(boxstyle="round,pad=0.22", fc=C_LILAC_BG, ec="none"), zorder=5)

    # Alt açıklama bandı (Sağ kutu içi)
    draw_box(ax, 0.552, 0.048, 0.416, 0.072, fc=C_BERRY_BG, ec=C_BERRY, lw=1.2, r=0.009, zorder=3)
    ax.text(0.760, 0.084,
            "SEZGİSEL ANLAMI: Sigmoid her kanala 0–1 arası ses ayarı verir.\nNehir fotoğrafında su/NIR kanallarının sesini (0,95) açar; alakasız kanalları (0,10) kısar!",
            ha="center", va="center", fontsize=8.1, fontweight="bold", color=C_INK, linespacing=1.35, zorder=4)

    fig.savefig(OUT_RESSE, dpi=200, facecolor=C_BG)
    plt.close(fig)
    print(f"Kaydedildi: {OUT_RESSE}")


if __name__ == "__main__":
    generate_sade_cnn()
    generate_resse_cnn()
