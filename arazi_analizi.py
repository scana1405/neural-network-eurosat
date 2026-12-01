"""RGB görüntüden OpenEarthMap U-Net ile arazi tahmini ve arazi geçiş kuralları.

EuroSAT CNN'den bağımsız, OpenEarthMap projesinin hazır eğitilmiş modelidir.
Tahminler gerçek geçiş güvenliği veya hukuki erişim bilgisi değildir.
"""
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import threading

import numpy as np
from PIL import Image
from scipy import ndimage
import torch

from model import cihaz_sec
from veri import KOK

MODEL_ADI = "OpenEarthMap U-Net EfficientNet-B4 scSE"
MODEL_REV = "u-efficientnet-b4_s0_CELoss_pretrained.pth"
MODEL_SHA = "a10b97b4b0caeed02aa292e822e702d21f9b99aa0a3d1d759dba57e93cf5f3ea"
MODEL_YOLU = KOK / "agirliklar/openearthmap/oem_effb4.pth"
SURUM = "oem-rgb-yaya-v1"
SINIFLAR = ("Belirsiz / diğer", "Çıplak toprak", "Çimen / açık bitki örtüsü", "Diğer sert zemin",
            "Yol", "Ağaç", "Su", "Tarım alanı", "Bina")
RENKLER = np.array([[150,150,160],[190,143,89],[155,208,118],[203,181,151],
                   [157,174,194],[56,137,91],[65,143,225],[211,204,104],[225,75,132]],dtype=np.uint8)
_MODELLER = {}
_KILIT = threading.Lock()


@dataclass
class AraziAnalizi:
    etiketler: np.ndarray
    guven: np.ndarray
    bilgi: dict

    def ozet(self):
        sayilar = np.bincount(self.etiketler.ravel(), minlength=len(SINIFLAR))
        return [{"sinif": ad, "piksel": int(n), "yuzde": float(100*n/self.etiketler.size)}
                for ad, n in zip(SINIFLAR, sayilar) if n]


def goruntu_ozeti(resim):
    rgb = resim.convert("RGB")
    h = hashlib.sha256()
    h.update(f"{rgb.width},{rgb.height}:RGB:".encode())
    h.update(rgb.tobytes())
    return h.hexdigest()


def _model_yukle(cihaz):
    with _KILIT:
        anahtar = str(cihaz)
        if anahtar in _MODELLER:
            return _MODELLER[anahtar]
        if not MODEL_YOLU.is_file():
            raise FileNotFoundError("Arazi analiz modeli eksik. Önce python hazirla_analiz_modeli.py çalıştırın.")
        if hashlib.sha256(MODEL_YOLU.read_bytes()).hexdigest() != MODEL_SHA:
            raise ValueError("Arazi modelinin SHA256 özeti uyuşmuyor; dosya tekrar indirilmelidir.")
        import segmentation_models_pytorch as smp
        model = smp.Unet(encoder_name="efficientnet-b4", encoder_weights=None, in_channels=3,
                         classes=9, decoder_attention_type="scse")
        kayit = torch.load(MODEL_YOLU, map_location="cpu", weights_only=True)
        model.load_state_dict(kayit, strict=True)
        model.to(cihaz).eval()
        _MODELLER[anahtar] = model
        return model


def _konumlar(uzunluk, parca=512, adim=384):
    if uzunluk <= parca:
        return [0]
    return sorted(set(list(range(0, uzunluk-parca+1, adim)) + [uzunluk-parca]))


def analiz_et(resim, cihaz="auto", onbellek=None, ilerleme=None):
    rgb = resim.convert("RGB")
    w, h = rgb.size
    if min(w, h) < 256 or max(w, h) > 2048:
        raise ValueError("Piksel analizi için her kenarı 256–2048 piksel olan yüksek çözünürlüklü bir görüntü seçin. 64×64 EuroSAT örneği sınıflandırma içindir.")
    sha = goruntu_ozeti(rgb)
    anahtar = hashlib.sha256(f"{SURUM}:{MODEL_SHA}:{sha}".encode()).hexdigest()
    dosya = Path(onbellek or KOK / "sonuclar/analiz_onbellek") / (anahtar + ".npz")
    if dosya.is_file():
        with np.load(dosya, allow_pickle=False) as z:
            etiketler = z["etiketler"].copy()
            guven = z["guven"].copy()
            bilgi = json.loads(str(z["bilgi"].item()))
        if (bilgi.get("goruntu_sha256") == sha and bilgi.get("model_sha256") == MODEL_SHA
                and bilgi.get("surum") == SURUM and etiketler.shape == (h,w)
                and guven.shape == (h,w) and np.all(etiketler < len(SINIFLAR))
                and np.isfinite(guven).all() and np.all((guven >= 0) & (guven <= 1))):
            bilgi["onbellekten"] = True
            return AraziAnalizi(etiketler, guven, bilgi)
        raise ValueError("Analiz önbelleği doğrulama kontrolünü geçemedi.")
    hedef = cihaz_sec(cihaz)
    model = _model_yukle(hedef)
    veri = np.asarray(rgb, dtype=np.float32)
    # Resmî OpenEarthMap notebook'u RGB/255 girdisi kullanır.
    mean = np.array([0,0,0], dtype=np.float32)
    std = np.array([255,255,255], dtype=np.float32)
    olasiliklar = np.zeros((len(SINIFLAR),h,w), dtype=np.float32)
    toplam = np.zeros((h,w), dtype=np.float32)
    p = 512
    pencere = np.maximum(np.outer(np.hanning(p), np.hanning(p)), 0.05).astype(np.float32)
    konumlar = [(x,y) for y in _konumlar(h) for x in _konumlar(w)]
    with torch.inference_mode():
        for i,(x,y) in enumerate(konumlar,1):
            parca = veri[y:y+p,x:x+p]
            ph,pw = parca.shape[:2]
            if ph < p or pw < p:
                parca = np.pad(parca, ((0,p-ph),(0,p-pw),(0,0)), mode="reflect")
            girdi = ((parca - mean) / std).transpose(2,0,1).copy()
            tahmin = model(torch.from_numpy(girdi)[None].to(hedef)).softmax(1)[0,:,:ph,:pw].cpu().numpy()
            agirlik = pencere[:ph,:pw]
            olasiliklar[:,y:y+ph,x:x+pw] += tahmin * agirlik[None]
            toplam[y:y+ph,x:x+pw] += agirlik
            if ilerleme:
                ilerleme(i, len(konumlar))
    olasiliklar /= toplam[None]
    etiketler = olasiliklar.argmax(0).astype(np.uint8)
    guven = olasiliklar.max(0).astype(np.float16)
    bilgi = {"model": MODEL_ADI, "revision": MODEL_REV, "model_sha256": MODEL_SHA,
             "goruntu_sha256": sha, "surum": SURUM, "boyut": [w,h],
             "parca": p, "adim": 384, "normalizasyon_ortalama": mean.tolist(),
             "normalizasyon_sapma": std.tolist(), "onbellekten": False,
             "kaynak": "https://open-earth-map.org/code.html",
             "not": "OpenEarthMap hazır U-Net modeli. EuroSAT CNN başarısından bağımsızdır. Farklı coğrafya ve çözünürlükte hata yapabilir."}
    dosya.parent.mkdir(parents=True, exist_ok=True)
    gecici = dosya.with_suffix(".tmp")
    with gecici.open("wb") as f:
        np.savez_compressed(f, etiketler=etiketler, guven=guven, bilgi=json.dumps(bilgi,ensure_ascii=False))
    gecici.replace(dosya)
    return AraziAnalizi(etiketler, guven, bilgi)


def gecis_haritasi(analiz, esik=0.5):
    """Sınıftan geçiş kararı çıkarır. Bu, kullanıcıya açık bir politika kuralıdır."""
    if not 0 <= esik <= 1:
        raise ValueError("Eşik 0–1 arasında olmalıdır.")
    etiket = np.asarray(analiz.etiketler)
    guven = np.asarray(analiz.guven)
    if etiket.shape != guven.shape or etiket.ndim != 2 or not etiket.size:
        raise ValueError("Etiket ve skor haritaları aynı boyutlu iki boyutlu diziler olmalıdır.")
    if not np.isfinite(guven).all() or np.any((guven < 0) | (guven > 1)) or np.any((etiket < 0) | (etiket >= len(SINIFLAR))):
        raise ValueError("Arazi etiketleri veya skorları geçersiz.")
    izinli = [1,2,3,4,7]
    gecilebilir = np.isin(etiket, izinli) & (guven >= esik)
    # Bina ve su sınırında iki piksellik gösterim payı bırakılır.
    yakin = ndimage.binary_dilation(np.isin(etiket,[6,8]), iterations=2)
    gecilebilir &= ~yakin
    agirliklar = np.array([1,1.7,1.4,1.15,1,1,1,2,1],dtype=np.float32)
    maliyet = agirliklar[etiket]
    return gecilebilir, maliyet


def nokta_bilgisi(analiz, nokta, gecilebilir, esik=0.5):
    x,y = nokta
    h,w = analiz.etiketler.shape
    if not (0 <= x < w and 0 <= y < h):
        return "Görüntü sınırları dışında"
    sinif = SINIFLAR[int(analiz.etiketler[y,x])]
    if analiz.guven[y,x] < esik:
        return f"{sinif} tahmini; sınıf skoru düşük, geçiş belirsiz ve kapalı"
    if gecilebilir[y,x]:
        return f"{sinif} tahmini; geçilebilir"
    if int(analiz.etiketler[y,x]) in (0,5,6,8):
        return f"{sinif} tahmini; geçiş kapalı"
    return f"{sinif} tahmini; kapalı alan sınırına yakın, geçiş kapalı"


def analiz_kaydet(analiz, hedef):
    hedef = Path(hedef)
    hedef.mkdir(parents=True, exist_ok=True)
    maske, maliyet = gecis_haritasi(analiz)
    Image.fromarray(RENKLER[analiz.etiketler]).save(hedef / "arazi_siniflari.png")
    Image.fromarray(maske.astype(np.uint8)*255).save(hedef / "otomatik_gecis_maskesi.png")
    sonuc = {**analiz.bilgi, "sinif_dagilimi": analiz.ozet(), "gecis_kurali": "Yol, sert zemin ve uygun açık arazi",
             "gecilebilir_yuzde": float(100*maske.mean()), "elle_maske_kullanildi": False}
    (hedef / "arazi_analizi.json").write_text(json.dumps(sonuc,ensure_ascii=False,indent=2),encoding="utf-8")
    return maske,maliyet,sonuc


def rota_hesapla(analiz, baslangic, bitis, ek_engel=None, dis_maske=None):
    """Otomatik tabanı yalnızca daraltabilen ek kısıtlarla rota."""
    from rota import en_kisa_rota, rota_uzunlugu
    maske,maliyet = gecis_haritasi(analiz)
    elle_sayisi = 0
    if ek_engel is not None:
        ek = np.asarray(ek_engel,dtype=bool)
        if ek.shape != maske.shape:
            raise ValueError("Ek engel haritasının boyutu uyuşmuyor.")
        elle_sayisi = int(ek.sum())
        maske &= ~ek
    if dis_maske is not None:
        dis = np.asarray(dis_maske,dtype=bool)
        if dis.shape != maske.shape:
            raise ValueError("Dış kısıt maskesinin boyutu uyuşmuyor.")
        maske &= dis
    sonuc = {"baslangic":list(baslangic),"bitis":list(bitis),"gecis_kurali":"Yol, sert zemin ve uygun açık arazi","rota":[],
             "model":MODEL_ADI,"model_sha256":MODEL_SHA,"goruntu_sha256":analiz.bilgi.get("goruntu_sha256"),
             "maske_kaynagi":"Görüntüden otomatik model tahmini",
             "elle_engel_pikseli":elle_sayisi,"dis_kisit_kullanildi":dis_maske is not None,
             "sinif_dagilimi":analiz.ozet(),"gecilebilir_yuzde":float(100*maske.mean()),
             "not":"Piksel düzeyinde tahmin ve tanımlı geçiş kuralları. Gerçek geçiş uygunluğu ve kalibre edilmiş güven değildir."}
    for ad,nokta in [("A",baslangic),("B",bitis)]:
        if len(nokta)!=2 or any(not isinstance(v,(int,np.integer)) for v in nokta):
            raise ValueError("Koordinatlar iki tamsayı olmalıdır.")
        x,y = nokta
        aciklama = nokta_bilgisi(analiz,nokta,maske)
        sonuc[f"{ad}_aciklama"] = aciklama
        if not (0<=x<maske.shape[1] and 0<=y<maske.shape[0]):
            sonuc.update(durum="nokta_kapali",aciklama=f"{ad} noktası görüntü dışında.")
            return sonuc,maske,maliyet
        if not maske[y,x]:
            if ek_engel is not None and ek_engel[y,x]:
                aciklama = "Elle eklenen engel nedeniyle kapalı"
            elif dis_maske is not None and not dis_maske[y,x]:
                aciklama = "Ek kısıt maskesi nedeniyle kapalı"
            sonuc.update(durum="nokta_kapali",aciklama=f"{ad}: {aciklama}. Bu noktadan rota başlatılamaz veya bitirilemez.")
            return sonuc,maske,maliyet
    try:
        yol,skor = en_kisa_rota(maske,baslangic,bitis,maliyet=maliyet)
        sonuc.update(durum="rota_hazir",rota=yol,uzunluk_piksel=rota_uzunlugu(yol),arazi_maliyeti=skor,
                     aciklama="Geçilebilir alanlar içinde arazi maliyetine göre en uygun rota bulundu.")
    except ValueError as exc:
        sonuc.update(durum="rota_yok",aciklama=str(exc))
    return sonuc,maske,maliyet
