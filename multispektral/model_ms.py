"""13-bant multispektral ResSECNN mimarisi ve ablasyon deney tanımları."""
import torch
from torch import nn

from multispektral.veri_ms import RGB_INDEKSLERI


class SEBlok(nn.Module):
    """Squeeze-and-Excitation kanal dikkat modülü.

    Her özellik haritasının (kanalın) uzamsal ortalamasını alıp 0-1 arası
    önem ağırlığı üretir; ilgili fotoğraf için kritik kanalları güçlendirir.
    """

    def __init__(self, kanallar, oran=4):
        super().__init__()
        ara = max(kanallar // oran, 8)
        self.dikkat = nn.Sequential(
            nn.Linear(kanallar, ara),
            nn.ReLU(inplace=True),
            nn.Linear(ara, kanallar),
            nn.Sigmoid(),
        )

    def forward(self, x):
        # x.mean((2, 3)) global ortalama havuzlama ile eşdeğerdir ve MPS'te hızlıdır.
        agirlik = self.dikkat(x.mean((2, 3))).unsqueeze(-1).unsqueeze(-1)
        return x * agirlik


class ResSEBlok(nn.Module):
    """Residual (skip connection) + SE-Attention destekli ResNet tarzı blok."""

    def __init__(self, giris, cikis, adim=1, residual=True, se=True):
        super().__init__()
        self.residual = residual
        self.govde = nn.Sequential(
            nn.Conv2d(giris, cikis, kernel_size=3, stride=adim, padding=1, bias=False),
            nn.BatchNorm2d(cikis),
            nn.ReLU(inplace=True),
            nn.Conv2d(cikis, cikis, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(cikis),
        )
        self.se = SEBlok(cikis) if se else nn.Identity()
        if residual:
            if giris != cikis or adim != 1:
                self.kisayol = nn.Sequential(
                    nn.Conv2d(giris, cikis, kernel_size=1, stride=adim, bias=False),
                    nn.BatchNorm2d(cikis),
                )
            else:
                self.kisayol = nn.Identity()
        else:
            self.kisayol = None
        self.aktivasyon = nn.ReLU(inplace=True)

    def forward(self, x):
        cikti = self.se(self.govde(x))
        if self.residual:
            cikti = cikti + self.kisayol(x)
        return self.aktivasyon(cikti)


class ResSECNN(nn.Module):
    """Hafif multispektral Mini-ResNet + SE-Attention sınıflandırıcısı.

    64x64 giriş -> stem (32x32) -> 3 ResSE aşaması (32x32 -> 16x16 -> 8x8)
    -> Global Ortalama Havuzlama -> Dropout -> Sınıflandırıcı.
    """

    def __init__(self, giris_kanali=13, filtreler=(16, 32, 64),
                 residual=True, se=True, dropout=0.2, sinif_sayisi=10):
        super().__init__()
        ilk = filtreler[0]
        self.kok = nn.Sequential(
            nn.Conv2d(giris_kanali, ilk, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(ilk),
            nn.ReLU(inplace=True),
        )
        adimlar = [1] + [2] * (len(filtreler) - 1)
        bloklar = []
        onceki = ilk
        for kanal, adim in zip(filtreler, adimlar):
            bloklar.append(ResSEBlok(onceki, kanal, adim=adim, residual=residual, se=se))
            onceki = kanal
        self.ozellik_cikarici = nn.Sequential(*bloklar)
        self.dropout = nn.Dropout(dropout)
        self.bas = nn.Linear(onceki, sinif_sayisi)

    def temsil(self, x):
        """Son katman öncesi küresel öznitelik vektörünü döndürür (t-SNE için)."""
        h = self.ozellik_cikarici(self.kok(x))
        return h.mean((2, 3))

    def forward(self, x):
        return self.bas(self.dropout(self.temsil(x)))


# Gerçek ablasyon çalışması: tam_model'den her seferinde tek bileşen çıkarılır.
ABLASYON_DENEYLERI = {
    "tam_model": {
        "baslik": "Tam Model (13-Bant ResSE-CNN)",
        "aciklama": "13 spektral bant + Residual + SE-Attention + Cosine LR + Label Smoothing",
        "bantlar": list(range(13)),
        "filtreler": [16, 32, 64],
        "residual": True,
        "se": True,
        "dropout": 0.2,
        "cosine": True,
        "label_smoothing": 0.05,
        "agirlik_azaltma": 1e-4,
        "veri_cogaltma": True,
    },
    "sadece_rgb": {
        "baslik": "− 13 Bant (Sadece RGB)",
        "aciklama": "Aynı ResSE-CNN mimarisi ve eğitim, yalnızca B04/B03/B02 (RGB) bantları",
        "bantlar": list(RGB_INDEKSLERI),
        "filtreler": [16, 32, 64],
        "residual": True,
        "se": True,
        "dropout": 0.2,
        "cosine": True,
        "label_smoothing": 0.05,
        "agirlik_azaltma": 1e-4,
        "veri_cogaltma": True,
    },
    "se_yok": {
        "baslik": "− SE-Attention Yok",
        "aciklama": "13 bant + Residual + Cosine/Smoothing (kanal dikkat bloğu devre dışı)",
        "bantlar": list(range(13)),
        "filtreler": [16, 32, 64],
        "residual": True,
        "se": False,
        "dropout": 0.2,
        "cosine": True,
        "label_smoothing": 0.05,
        "agirlik_azaltma": 1e-4,
        "veri_cogaltma": True,
    },
    "residual_yok": {
        "baslik": "− Residual Bağlantı Yok",
        "aciklama": "13 bant + SE-Attention + Cosine/Smoothing (skip connection devre dışı)",
        "bantlar": list(range(13)),
        "filtreler": [16, 32, 64],
        "residual": False,
        "se": True,
        "dropout": 0.2,
        "cosine": True,
        "label_smoothing": 0.05,
        "agirlik_azaltma": 1e-4,
        "veri_cogaltma": True,
    },
    "sabit_egitim": {
        "baslik": "− Cosine & Smoothing Yok",
        "aciklama": "13 bant + Residual + SE-Attention (sabit LR, standart CrossEntropy)",
        "bantlar": list(range(13)),
        "filtreler": [16, 32, 64],
        "residual": True,
        "se": True,
        "dropout": 0.2,
        "cosine": False,
        "label_smoothing": 0.0,
        "agirlik_azaltma": 1e-4,
        "veri_cogaltma": True,
    },
}


def model_olustur_ms(ayar):
    return ResSECNN(
        giris_kanali=len(ayar["bantlar"]),
        filtreler=ayar["filtreler"],
        residual=ayar["residual"],
        se=ayar["se"],
        dropout=ayar["dropout"],
    )


def normalize_ms(x, ortalama, sapma):
    """(B, C, H, W) tensorünü kanal bazında standartlaştırır."""
    if not torch.is_tensor(ortalama):
        ortalama = torch.tensor(ortalama, dtype=torch.float32, device=x.device).view(1, -1, 1, 1)
    if not torch.is_tensor(sapma):
        sapma = torch.tensor(sapma, dtype=torch.float32, device=x.device).view(1, -1, 1, 1)
    return (x.float() - ortalama) / sapma


def cogalt_ms(x):
    """8 yönelimli D4 simetri veri artırması (yatay/dikey çevirme + 90° döndürme)."""
    for donustur in (lambda g: g.flip(3), lambda g: g.flip(2), lambda g: g.transpose(2, 3)):
        secim = torch.rand(x.size(0), 1, 1, 1, device=x.device) < 0.5
        x = torch.where(secim, donustur(x), x)
    return x


def cihaz_sec_ms(secim="auto"):
    if secim == "auto":
        if torch.cuda.is_available():
            secim = "cuda"
        elif torch.backends.mps.is_available():
            secim = "mps"
        else:
            secim = "cpu"
    return torch.device(secim)
