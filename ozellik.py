"""Görüntülerden elle tasarlanmış renk, doku ve kenar öznitelikleri çıkarır.

Her 64x64 görüntü, 12.288 ham piksel yerine birkaç yüz sayılık bir özet ile
temsil edilir. Hesaplamaların tamamı NumPy ile yapılır.
"""
import numpy as np


def histogram(kutular, kutu_sayisi, agirlik=None):
    """Her görüntü için ayrı histogram. kutular: (N, ...) tamsayı kutu numaraları.

    Dönüş (N, kutu_sayisi); ağırlıksız kullanımda her satırın toplamı 1'dir.
    """
    n = len(kutular)
    duz = kutular.reshape(n, -1)
    kaydirilmis = duz + kutu_sayisi * np.arange(n)[:, None]
    sayim = np.bincount(
        kaydirilmis.ravel(),
        weights=None if agirlik is None else agirlik.reshape(-1),
        minlength=n * kutu_sayisi,
    ).reshape(n, kutu_sayisi)
    return sayim / duz.shape[1]


def rgb_den_hsv(rgb):
    """rgb: (N, 3, Y, G), 0-1 aralığında. Dönüş aynı boyutta HSV (0-1)."""
    r, g, b = rgb[:, 0], rgb[:, 1], rgb[:, 2]
    en_buyuk = rgb.max(axis=1)
    fark = en_buyuk - rgb.min(axis=1)
    bolen = np.where(fark > 0, fark, 1)
    h = np.where(
        en_buyuk == r, (g - b) / bolen % 6,
        np.where(en_buyuk == g, (b - r) / bolen + 2, (r - g) / bolen + 4),
    )
    h = np.where(fark > 0, h / 6, 0)
    s = fark / np.where(en_buyuk > 0, en_buyuk, 1)
    return np.stack([h, s, en_buyuk], axis=1)


def renk_oznitelikleri(rgb):
    """RGB ve HSV kanallarının istatistikleri (30) ve histogramları (96)."""
    kanallar = np.concatenate([rgb, rgb_den_hsv(rgb)], axis=1)  # (N, 6, Y, G)
    n = len(kanallar)
    duz = kanallar.reshape(n, 6, -1)
    yuzdelikler = np.percentile(duz, [10, 50, 90], axis=2).transpose(1, 2, 0)
    parcalar = [duz.mean(axis=2), duz.std(axis=2), yuzdelikler.reshape(n, -1)]
    for k in range(6):
        kutular = np.minimum((duz[:, k] * 16).astype(np.int64), 15)
        parcalar.append(histogram(kutular, 16))
    return np.concatenate(parcalar, axis=1)


def lbp_oznitelikleri(gri, uzakliklar=(1, 2, 3)):
    """Dönmeden etkilenmeyen "uniform" LBP histogramı (her uzaklık için 10 değer).

    Her piksel 8 komşusuyla karşılaştırılır. Komşular dairesel sırada en fazla
    iki kez 0/1 değiştiriyorsa kod, büyük komşu sayısıdır (0-8); aksi halde 9.
    """
    parcalar = []
    for u in uzakliklar:
        merkez = gri[:, u:-u, u:-u]
        yukseklik, genislik = merkez.shape[1:]
        yonler = [(-1, -1), (-1, 0), (-1, 1), (0, 1), (1, 1), (1, 0), (1, -1), (0, -1)]
        bitler = np.stack([
            gri[:, u + u * dy: u + u * dy + yukseklik, u + u * dx: u + u * dx + genislik] >= merkez
            for dy, dx in yonler
        ])
        gecis = (bitler != np.roll(bitler, 1, axis=0)).sum(axis=0)
        kod = np.where(gecis <= 2, bitler.sum(axis=0), 9)
        parcalar.append(histogram(kod, 10))
    return np.concatenate(parcalar, axis=1)


def glcm_oznitelikleri(gri, seviye=16, uzakliklar=(1, 2, 4)):
    """Gri düzey eş oluşum matrisi (GLCM) ölçüleri (30 değer).

    Her uzaklık için 4 yönde kontrast, homojenlik, enerji, korelasyon ve
    entropi hesaplanır; yönlerin ortalaması ve (en büyük - en küçük) farkı alınır.
    """
    q = np.minimum((gri * seviye).astype(np.int64), seviye - 1)
    i, j = np.mgrid[0:seviye, 0:seviye]
    kare_fark = (i - j) ** 2
    y, g = q.shape[1:]
    parcalar = []
    for u in uzakliklar:
        yonler = []
        for dy, dx in [(0, u), (u, 0), (u, u), (u, -u)]:
            a = q[:, : y - dy, max(0, -dx): g - max(0, dx)]
            b = q[:, dy:, max(0, dx): g + min(0, dx)]
            p = histogram(a * seviye + b, seviye * seviye).reshape(-1, seviye, seviye)
            p = (p + p.transpose(0, 2, 1)) / 2

            ortalama = (p * i).sum(axis=(1, 2))[:, None, None]
            varyans = (p * (i - ortalama) ** 2).sum(axis=(1, 2))
            ortak = (p * (i - ortalama) * (j - ortalama)).sum(axis=(1, 2))
            # Tek renk bir görüntüde varyans sıfırdır; korelasyon 1 kabul edilir.
            duz_mu = varyans < 1e-12
            korelasyon = np.where(duz_mu, 1.0, ortak / np.where(duz_mu, 1.0, varyans))

            yonler.append(np.stack([
                (p * kare_fark).sum(axis=(1, 2)),
                (p / (1 + kare_fark)).sum(axis=(1, 2)),
                np.sqrt((p ** 2).sum(axis=(1, 2))),
                korelasyon,
                -(p * np.log(np.where(p > 0, p, 1))).sum(axis=(1, 2)),
            ], axis=1))
        yonler = np.stack(yonler)
        parcalar += [yonler.mean(axis=0), yonler.max(axis=0) - yonler.min(axis=0)]
    return np.concatenate(parcalar, axis=1)


def kenar_oznitelikleri(gri, izgara=4, yon_sayisi=9):
    """Basitleştirilmiş HOG (144 değer) ve kenar gücü istatistikleri (2).

    Görüntü 4x4 hücreye bölünür; her hücrede kenar yönlerinin, kenar gücüyle
    ağırlıklandırılmış histogramı çıkarılır.
    """
    dy, dx = np.gradient(gri, axis=(1, 2))
    guc = np.hypot(dx, dy)
    aci = np.arctan2(dy, dx) % np.pi
    yon = np.minimum((aci / np.pi * yon_sayisi).astype(np.int64), yon_sayisi - 1)

    n, y, g = gri.shape
    satir = np.arange(y) * izgara // y
    sutun = np.arange(g) * izgara // g
    hucre = satir[:, None] * izgara + sutun[None, :]
    h = histogram(hucre * yon_sayisi + yon, izgara * izgara * yon_sayisi, agirlik=guc)

    h = h.reshape(n, izgara * izgara, yon_sayisi)
    h = h / np.sqrt((h ** 2).sum(axis=2, keepdims=True) + 1e-6)
    istatistik = np.stack([guc.mean(axis=(1, 2)), guc.std(axis=(1, 2))], axis=1)
    return np.concatenate([h.reshape(n, -1), istatistik], axis=1)


def oznitelik_cikar(goruntuler, parca_boyutu=500):
    """goruntuler: (N, 3, 64, 64) uint8. Dönüş: (N, D) float32."""
    sonuc = []
    for bas in range(0, len(goruntuler), parca_boyutu):
        rgb = goruntuler[bas: bas + parca_boyutu].astype(np.float64) / 255.0
        gri = 0.299 * rgb[:, 0] + 0.587 * rgb[:, 1] + 0.114 * rgb[:, 2]
        sonuc.append(np.concatenate([
            renk_oznitelikleri(rgb),
            lbp_oznitelikleri(gri),
            glcm_oznitelikleri(gri),
            kenar_oznitelikleri(gri),
        ], axis=1).astype(np.float32))
    return np.concatenate(sonuc)
