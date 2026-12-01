"""MLP ve CNN modelleri ile deney ayarları."""
import torch
from torch import nn

from ozellik import oznitelik_cikar
from veri import kanal_istatistikleri

# Deney 1 (sade) temel çizgidir. Deney 2 (gelismis) aynı katman boyutlarını
# kullanır; aradaki fark yalnızca aşırı öğrenmeye karşı eklenen tekniklerdir.
# Deney 3 (oznitelik) ham piksel yerine ozellik.py'deki öznitelikleri kullanır.
DENEYLER = {
    "sade": {
        "katmanlar": [512, 256, 128],
        "batch_norm": False,
        "dropout": 0.0,
        "agirlik_azaltma": 0.0,
        "veri_cogaltma": False,
    },
    "gelismis": {
        "katmanlar": [512, 256, 128],
        "batch_norm": True,
        "dropout": 0.4,
        "agirlik_azaltma": 1e-4,
        "veri_cogaltma": True,
    },
    "oznitelik": {
        "katmanlar": [256, 128],
        "batch_norm": True,
        "dropout": 0.3,
        "agirlik_azaltma": 1e-4,
        "veri_cogaltma": False,  # çoğaltma ham görüntü içindir
        "oznitelik": True,
    },
    # Ana model CNN'dir. MLP deneyleri karşılaştırma için korunur.
    "cnn": {
        "cnn": True,
        "filtreler": [32, 64, 128],
        "agirlik_azaltma": 1e-4,
        "veri_cogaltma": True,
    },
}


class MLP(nn.Module):
    def __init__(self, katmanlar, batch_norm, dropout, giris=3 * 64 * 64, sinif_sayisi=10):
        super().__init__()
        parcalar = [nn.Flatten()]
        onceki = giris
        for boyut in katmanlar:
            parcalar.append(nn.Linear(onceki, boyut))
            if batch_norm:
                parcalar.append(nn.BatchNorm1d(boyut))
            parcalar.append(nn.ReLU())
            if dropout > 0:
                parcalar.append(nn.Dropout(dropout))
            onceki = boyut
        # Softmax burada yok: CrossEntropyLoss bunu kendi içinde uygular.
        parcalar.append(nn.Linear(onceki, sinif_sayisi))
        self.ag = nn.Sequential(*parcalar)

    def forward(self, x):
        return self.ag(x)


class CNN(nn.Module):
    """Küçük evrişimli ağ. Her blok: Conv -> BatchNorm -> ReLU -> MaxPool."""

    def __init__(self, filtreler, sinif_sayisi=10):
        super().__init__()
        parcalar = []
        onceki = 3  # giriş: kırmızı, yeşil, mavi
        for sayi in filtreler:
            parcalar += [
                nn.Conv2d(onceki, sayi, kernel_size=3, padding=1),  # boyut korunur
                nn.BatchNorm2d(sayi),
                nn.ReLU(),
                nn.MaxPool2d(2),  # genişlik ve yükseklik yarıya iner
            ]
            onceki = sayi
        parcalar += [
            nn.AdaptiveAvgPool2d(1),  # her haritanın ortalaması: tek sayı
            nn.Flatten(),
            nn.Linear(onceki, sinif_sayisi),
        ]
        self.ag = nn.Sequential(*parcalar)

    def forward(self, x):
        return self.ag(x)


def model_olustur(ayar):
    if ayar.get("cnn"):
        return CNN(ayar["filtreler"])
    # "giris" yalnızca öznitelik deneyinde kayıtlıdır; diğerleri ham piksel alır.
    return MLP(ayar["katmanlar"], ayar["batch_norm"], ayar["dropout"],
               giris=ayar.get("giris", 3 * 64 * 64))


def girdi_hazirla(goruntuler, ayar):
    """Deneye göre ağın girdisini üretir: ham görüntü ya da öznitelik vektörü."""
    if ayar.get("oznitelik"):
        goruntuler = oznitelik_cikar(goruntuler)
    return torch.from_numpy(goruntuler)


def istatistik_hesapla(x):
    """Normalizasyon değerleri. Yalnızca eğitim girdisiyle çağrılmalıdır."""
    if x.dim() == 2:  # öznitelikler: her sütun ayrı standartlaştırılır
        sapma = x.std(0)
        sapma[sapma < 1e-8] = 1.0  # hiç değişmeyen sütunda sıfıra bölmeyi önle
        return x.mean(0).tolist(), sapma.tolist()
    return kanal_istatistikleri(x.numpy())


def cihaz_sec(secim="auto"):
    if secim == "auto":
        secim = "cuda" if torch.cuda.is_available() else (
            "mps" if torch.backends.mps.is_available() else "cpu")
    if secim not in ("cpu", "cuda", "mps"):
        raise ValueError(f"Bilinmeyen cihaz: {secim}")
    if secim == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA kullanılamıyor. CPU seçin veya CUDA destekli PyTorch kurun.")
    if secim == "mps" and not torch.backends.mps.is_available():
        raise ValueError("MPS bu bilgisayarda kullanılamıyor.")
    if secim == "cpu":
        torch.set_num_threads(min(torch.get_num_threads(), 8))
    return torch.device(secim)


def normalize_et(x, ortalama, sapma):
    """Görüntü ya da öznitelik grubunu normalize eder."""
    ortalama = torch.tensor(ortalama, device=x.device)
    sapma = torch.tensor(sapma, device=x.device)
    if x.dim() == 2:  # öznitelik vektörleri
        return (x - ortalama) / sapma
    return (x.float() / 255.0 - ortalama.view(1, 3, 1, 1)) / sapma.view(1, 3, 1, 1)


def cogalt(x):
    """Her görüntüye rastgele çevirme / döndürme uygular.

    Yatay çevirme, dikey çevirme ve devrik alma birlikte karenin 8 farklı
    yönelimini (90 derecelik döndürmeler dahil) eşit olasılıkla üretir.
    """
    donusumler = (
        lambda g: g.flip(3),          # yatay
        lambda g: g.flip(2),          # dikey
        lambda g: g.transpose(2, 3),  # devrik
    )
    for donustur in donusumler:
        secim = torch.rand(x.size(0), 1, 1, 1, device=x.device) < 0.5
        x = torch.where(secim, donustur(x), x)
    return x
