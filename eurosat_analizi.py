"""64×64 EuroSAT için CAM, yerel yapı ayırıcı ve RGB geçiş analizi.

Tam maskelerle eğitilmiş derin segmentasyon değildir. CAM sınıf kanıtını
yerelleştirir; yapı ayırıcı kısmi görsel piksel referanslarıyla eğitilmiştir.
Skorlar kalibre edilmiş olasılık veya geçiş güvenliği değildir.
Dosya adı/gerçek görüntü sınıfı tahmin girdisi olarak okunmaz.
"""
from collections import deque
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage as ndi
import torch
from torch import nn
from torch.nn import functional as F

from arazi_analizi import goruntu_ozeti
from cikarim import goruntu_hazirla
from model import normalize_et
from rota import en_kisa_rota, rota_uzunlugu
from veri import SINIFLAR
from yapi_ayirici import tahmin_et as yapi_tahmini, model_bilgisi as yapi_model_bilgisi

SURUM="eurosat-cam-yapi-v2"
YAPI_SURUMLERI={'v2':"eurosat-cam-yapi-v2",'v3':"eurosat-cam-yapi-v3"}
YONTEM="EuroSAT CNN CAM + yerel RGB yapı ayırıcı + su/bitki kuralları"
NEDENLER=("Tahmini açık alan", "Su / su benzeri bölge", "Yoğun bitki örtüsü", "Yapı / çatı tahmini", "Çok karanlık / belirsiz", "Engel sınır payı")
RENKLER=np.array([[179,214,152],[65,143,225],[56,137,91],[225,75,132],[145,137,153],[235,164,117]],dtype=np.uint8)


@dataclass
class EuroSATAnalizi:
    engel: np.ndarray
    neden: np.ndarray
    puan: np.ndarray
    maliyet: np.ndarray
    bilgi: dict


def sinif_kaniti(resim,model,kayit,cihaz):
    if resim.size!=(64,64):raise ValueError("EuroSAT analizi özgün 64×64 RGB görüntü bekler.")
    if (not kayit['ayar'].get('cnn') or not isinstance(model.ag[-3],nn.AdaptiveAvgPool2d)
            or not isinstance(model.ag[-1],nn.Linear)):
        raise ValueError("CAM analizi global ortalama havuzlamalı EuroSAT CNN gerektirir.")
    model.eval()
    x=normalize_et(torch.from_numpy(goruntu_hazirla(resim)).to(cihaz),*kayit['istatistik'])
    haritalar=[];ortalamalar=[]
    # Dört yönelimde aynı sınıf kanıtı; orijinal koordinatlara geri çevrilir.
    with torch.inference_mode():
        for dims in [(),(2,),(3,),(2,3)]:
            xx=x.flip(dims) if dims else x
            oz=model.ag[:-3](xx)
            son=model.ag[-1]
            yerel=F.conv2d(oz,son.weight[:,:,None,None],son.bias)
            ortalamalar.append(yerel.mean((2,3)).softmax(1)[0])
            yerel=F.interpolate(yerel,size=(64,64),mode='bilinear',align_corners=False)
            if dims:yerel=yerel.flip(dims)
            haritalar.append((yerel/1.5).softmax(1)[0])
    yerel=torch.stack(haritalar).mean(0).cpu().numpy()
    genel=torch.stack(ortalamalar).mean(0).cpu().numpy()
    return yerel,genel


def _temizle(mask,en_az=4):
    labels,n=ndi.label(mask)
    sayilar=np.bincount(labels.ravel(),minlength=n+1)
    tut=sayilar>=en_az;tut[0]=False
    return tut[labels]


def rgb_doku_haritasi(resim,yerel,genel,yapi_kaniti=None,yapi_kapisi='carpim'):
    """Saf işleme adımı: yerel kanıt + renk/doku; eşikler açıkça deneyimseldir.

    yapi_kapisi: 'carpim' (v2: ayırıcı × CNN kapısı) veya 'yumusak' (deney:
    ayırıcı × (0,5+0,5·kapı)); yalnızca karşılaştırma için.
    """
    rgb=ndi.gaussian_filter(np.asarray(resim.convert('RGB'),dtype=np.float32)/255,(.55,.55,0))
    if rgb.shape!=(64,64,3) or yerel.shape!=(10,64,64) or genel.shape!=(10,):
        raise ValueError("EuroSAT kanıt haritalarının boyutları uyuşmuyor.")
    if not np.isfinite(yerel).all() or not np.isfinite(genel).all():raise ValueError("Geçersiz CNN kanıtı.")
    r,g,b=np.moveaxis(rgb,-1,0)
    parlaklik=.299*r+.587*g+.114*b
    ort=ndi.uniform_filter(parlaklik,5)
    doku=np.sqrt(np.maximum(0,ndi.uniform_filter(parlaklik**2,5)-ort**2))
    sat=(rgb.max(2)-rgb.min(2))/(rgb.max(2)+1e-6)
    yesil=(2*g-r-b)/(2*g+r+b+1e-6)
    bitki=np.clip((yesil-.015)/.14,0,1)
    koyu=np.clip((.42-parlaklik)/.30,0,1)
    mavi=np.clip((b-r+.03)/.13,0,1)*(1-.70*bitki)
    duz=np.clip((.055-doku)/.05,0,1)
    su_renk=np.maximum(mavi,.72*koyu*(1-.60*bitki))* (.7+.3*duz)
    notr=np.clip((.45-sat)/.40,0,1)
    acik=np.clip((parlaklik-.28)/.38,0,1)
    yapisal=np.clip(doku/.10,0,1)
    bina_renk=np.maximum(notr*(.30+.70*acik),.8*notr*np.clip(doku/.055,0,1))*(1-.70*bitki)
    p=.7*yerel+.3*genel[:,None,None]
    idx={n:i for i,n in enumerate(SINIFLAR)}
    su=p[idx['SeaLake']]+p[idx['River']]
    orman=p[idx['Forest']]
    yapi=p[idx['Industrial']]+p[idx['Residential']]
    acik_genel=sum(float(genel[idx[k]]) for k in ['AnnualCrop','HerbaceousVegetation','Pasture','PermanentCrop','Highway'])
    su_puan=np.clip(su*(.45+.55*su_renk)+.24*su_renk*sum(float(genel[idx[k]]) for k in ['SeaLake','River']),0,1)
    orman_puan=np.clip(orman*(.62+.38*bitki)*(1-.6*acik*(1-bitki))+.22*bitki*koyu*(1-acik_genel),0,1)
    if yapi_kaniti is None:
        # v1 karşılaştırmasını tekrarlamak için; üretim analiz_et daima yeni
        # ayırıcının puanını verir. Eksik modelde bu kola geri dönülmez.
        yapi_puan=np.clip(yapi*(.40+.60*bina_renk),0,1)
    else:
        if yapi_kaniti.shape!=(64,64) or not np.isfinite(yapi_kaniti).all():
            raise ValueError('Yapı kanıtı haritası geçersiz.')
        kapi=np.clip(yapi/.5,0,1)
        if yapi_kapisi=='yumusak':kapi=.5+.5*kapi
        elif yapi_kapisi!='carpim':raise ValueError('Bilinmeyen yapı kapısı.')
        yapi_puan=np.clip(yapi_kaniti*kapi,0,1)
    puanlar=np.stack([su_puan,orman_puan,yapi_puan])
    ham=puanlar.max(0);sinif=puanlar.argmax(0)+1
    neden=np.zeros((64,64),dtype=np.uint8)
    for i in range(1,4):neden[_temizle((sinif==i)&(ham>=.57))]=i
    zayif=(yerel.max(0)<.24)&(float(genel.max())<.55)
    karanlik=_temizle(((parlaklik<.085)|zayif|((parlaklik>.93)&(sat<.05)))&(neden==0),3)
    neden[karanlik]=4
    engel=neden>0
    # Bir özgün piksel sınır payı. Kapalı alan içindeki adalar zorla doldurulmaz.
    # Yapı sınırları 64×64'te ayrıca şişirilmez: dar yol/avlular kapanmasın.
    # Eski sürüm karşılaştırması gerektiğinde aynı eski sınır payı korunur.
    tampon_tohum=engel if yapi_kaniti is None else np.isin(neden,[1,2,4])
    pay=ndi.binary_dilation(tampon_tohum,iterations=1)&~engel
    neden[pay]=5;engel|=pay
    maliyet=(1+1.8*ham+.35*bitki).astype(np.float32)
    return engel,neden,ham.astype(np.float32),maliyet


def analiz_et(resim,model,kayit,cihaz,yapi_surumu='v2'):
    """Varsayılan v2 yapı ayırıcısı. 'v3' deneyseldir: teşhis setinde daha iyi, nihai
    testte tutarlı iyileşme göstermedi (sonuclar/yapi_v3/RAPOR.md)."""
    if yapi_surumu not in YAPI_SURUMLERI:raise ValueError('Bilinmeyen yapı ayırıcı sürümü.')
    yerel,genel=sinif_kaniti(resim,model,kayit,cihaz)
    engel,neden,puan,maliyet=rgb_doku_haritasi(resim,yerel,genel,yapi_tahmini(resim,yapi_surumu))
    h=hashlib.sha256()
    for ad,t in sorted(model.state_dict().items()):
        h.update(ad.encode());h.update(t.detach().cpu().contiguous().numpy().tobytes())
    bilgi={'analiz_turu':'eurosat_otomatik','yontem':YONTEM,'surum':YAPI_SURUMLERI[yapi_surumu],
           'goruntu_sha256':goruntu_ozeti(resim),'cnn_durum_sha256':h.hexdigest(),'boyut':[64,64],
           'otomatik_engel_tespiti':True,'engel_esigi':.57,'sinir_payi_piksel':{'su_bitki_belirsiz':1,'yapi':0},
           'cam_harita_boyutu':[8,8],'yonelim_sayisi':4,'cam_sicakligi':1.5,
           'sinif_kaniti_genel':dict(zip(SINIFLAR,map(float,genel))),
           'nedenler':list(NEDENLER),'bagimsiz_tam_maske_dogrulugu_olculdu':False,'kismi_gorsel_dogrulama_var':True,
           'kaynak':'https://openaccess.thecvf.com/content_cvpr_2016/html/Zhou_Learning_Deep_Features_CVPR_2016_paper.html',
           'not':'CNN CAM kanıtı + kısmi görsel yapı/açık zemin referanslarıyla eğitilen ExtraTrees ayırıcı. Tam segmentasyon veya gerçek erişim etiketi değildir. Engel puanı kalibre edilmiş güven değildir. EuroSAT sınıflandırma doğruluğu bu maskenin doğruluğu değildir.',
           **yapi_model_bilgisi(yapi_surumu)}
    return EuroSATAnalizi(engel,neden,puan,maliyet,bilgi)


def gecis_haritasi(analiz,ek_engel=None,ek_gecit=None,dis_maske=None):
    maske=~analiz.engel.copy()
    for katman,ac in [(ek_gecit,True),(ek_engel,False)]:
        if katman is not None:
            k=np.asarray(katman,dtype=bool)
            if k.shape!=maske.shape:raise ValueError('Elle düzeltme boyutu uyuşmuyor.')
            maske[k]=ac
    if dis_maske is not None:
        if np.asarray(dis_maske).shape!=maske.shape:raise ValueError('Dış kısıt boyutu uyuşmuyor.')
        maske &= np.asarray(dis_maske,dtype=bool)
    return maske


def nokta_bilgisi(analiz,nokta,maske,ek_gecit=None,ek_engel=None):
    x,y=nokta
    if not (0<=x<64 and 0<=y<64):return 'Görüntü sınırları dışında'
    if ek_engel is not None and ek_engel[y,x]:return 'Elle çizilen engel: kapalı'
    if ek_gecit is not None and ek_gecit[y,x] and maske[y,x]:return 'Kullanıcı düzeltmesi: açılan geçit'
    return NEDENLER[int(analiz.neden[y,x])]+(' · tahminen geçilebilir' if maske[y,x] else ' · geçiş kapalı')


def rota_hesapla(analiz,a,b,ek_engel=None,ek_gecit=None,dis_maske=None):
    maske=gecis_haritasi(analiz,ek_engel,ek_gecit,dis_maske)
    s={**analiz.bilgi,'baslangic':list(a),'bitis':list(b),'rota':[],
       'otomatik_engel_pikseli':int(analiz.engel.sum()),'elle_engel_pikseli':int(np.count_nonzero(ek_engel)) if ek_engel is not None else 0,
       'elle_acilan_piksel':int(np.count_nonzero(ek_gecit)) if ek_gecit is not None else 0,
       'dis_kisit_kullanildi':dis_maske is not None,'gecilebilir_yuzde':float(100*maske.mean()),
       'maske_kaynagi':YONTEM+'; kullanıcı düzeltmeleri ayrı kaydedilir'}
    for ad,n in [('A',a),('B',b)]:
        if len(n)!=2 or any(not isinstance(v,(int,np.integer)) for v in n):raise ValueError('Koordinatlar iki tamsayı olmalıdır.')
        x,y=n
        if not (0<=x<64 and 0<=y<64):
            s.update(durum='nokta_kapali',aciklama=f'{ad} noktası görüntü dışında.');return s,maske
        if not maske[y,x]:
            s.update(durum='nokta_kapali',aciklama=f'{ad}: '+nokta_bilgisi(analiz,n,maske,ek_gecit,ek_engel)+'. Açık bir nokta seç veya elle düzelt.');return s,maske
    try:
        yol,skor=en_kisa_rota(maske,a,b,maliyet=analiz.maliyet)
        s.update(durum='rota_hazir',rota=yol,uzunluk_piksel=rota_uzunlugu(yol),arazi_maliyeti=skor,aciklama='Tahmini engellerin dışında rota bulundu. Gerçek geçiş uygunluğu garanti edilmez.')
    except ValueError as e:s.update(durum='rota_yok',aciklama=str(e))
    return s,maske


def nokta_oner(maske):
    """En büyük 4-bağlı açık bileşende iki uzak nokta; hiçbir engeli açmaz."""
    labels,n=ndi.label(maske)
    if not n:return None
    counts=np.bincount(labels.ravel());counts[0]=0
    label=int(counts.argmax())
    if counts[label]<2:return None
    y,x=np.argwhere(labels==label)[0]
    def uzak(start):
        q=deque([start]);visited={start};son=start
        while q:
            son=q.popleft();xx,yy=son
            for nx,ny in [(xx+1,yy),(xx-1,yy),(xx,yy+1),(xx,yy-1)]:
                if 0<=nx<64 and 0<=ny<64 and labels[ny,nx]==label and (nx,ny) not in visited:
                    visited.add((nx,ny));q.append((nx,ny))
        return son
    a=uzak((int(x),int(y)));return a,uzak(a)


def analiz_kaydet(analiz,hedef):
    hedef=Path(hedef);hedef.mkdir(parents=True,exist_ok=True)
    Image.fromarray(analiz.engel.astype(np.uint8)*255).save(hedef/'otomatik_engeller.png')
    Image.fromarray((~analiz.engel).astype(np.uint8)*255).save(hedef/'otomatik_gecis_maskesi.png')
    Image.fromarray(RENKLER[analiz.neden]).save(hedef/'arazi_siniflari.png')
    (hedef/'arazi_analizi.json').write_text(json.dumps(analiz.bilgi,ensure_ascii=False,indent=2),encoding='utf-8')
