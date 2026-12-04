"""64×64 RGB'de yapı/açık zemin için küçük, yerel öznitelikli ağaç topluluğu.

Ağırlıklar salt sayısal NPZ dizileridir; pickle/joblib yüklenmez. Puan kalibre
edilmiş olasılık değildir. Kısmi görsel referanslarla eğitilmiş deneysel model.
"""
from functools import lru_cache
from pathlib import Path
import hashlib
import json

import numpy as np
from scipy import ndimage as ndi

KOK=Path(__file__).resolve().parent
MODEL=KOK/'agirliklar/yapi_ayirici/agaclar.npz'


def oznitelikler(resim):
    if resim.size!=(64,64):raise ValueError('Yapı ayırıcı 64×64 görüntü bekler.')
    rgb=np.asarray(resim.convert('RGB'),dtype=np.float32)/255
    r,g,b=np.moveaxis(rgb,-1,0);lum=.299*r+.587*g+.114*b
    mx=rgb.max(2);mn=rgb.min(2);top=rgb.sum(2)+1e-5
    fs=[r,g,b,lum,(mx-mn)/(mx+1e-5),r/top,g/top,b/top,(2*g-r-b)/(2*g+r+b+1e-5)]
    for sigma in [.8,1.6,3.2]:
        m=ndi.gaussian_filter(lum,sigma);v=ndi.gaussian_filter(lum*lum,sigma)-m*m
        fs.extend([m,np.sqrt(np.maximum(v,0)),lum-m])
        for c in [r,g,b]:fs.append(c-ndi.gaussian_filter(c,sigma))
    dx=ndi.sobel(lum,axis=1)/8;dy=ndi.sobel(lum,axis=0)/8
    fs.extend([np.hypot(dx,dy),np.abs(ndi.laplace(lum)),ndi.maximum_filter(lum,5)-ndi.minimum_filter(lum,5)])
    xx=ndi.gaussian_filter(dx*dx,1.5);yy=ndi.gaussian_filter(dy*dy,1.5);xy=ndi.gaussian_filter(dx*dy,1.5)
    fs.append(np.sqrt((xx-yy)**2+4*xy**2)/(xx+yy+1e-5))
    out=np.stack(fs,axis=-1).reshape(-1,len(fs)).astype(np.float32)
    if not np.isfinite(out).all():raise ValueError('Geçersiz görüntü özniteliği.')
    return out


@lru_cache(maxsize=1)
def _yukle():
    meta=json.loads(MODEL.with_suffix('.json').read_text(encoding='utf-8'))
    raw=MODEL.read_bytes()
    if hashlib.sha256(raw).hexdigest()!=meta['sha256']:raise ValueError('Yapı ayırıcı ağırlık özeti uyuşmuyor.')
    with np.load(MODEL,allow_pickle=False) as z:
        data={k:z[k].copy() for k in ['roots','left','right','feature','threshold','positive']}
    return data,meta


def agac_puani(x,data):
    """Sabit dizili ExtraTrees yapraklarına ilerler; yeni kod çalıştırmaz."""
    rows=np.arange(len(x))[None,:]
    nodes=np.broadcast_to(data['roots'][:,None],(len(data['roots']),len(x))).copy()
    for _ in range(64):
        feature=data['feature'][nodes];active=feature>=0
        if not active.any():break
        value=x[rows,np.maximum(feature,0)]
        nxt=np.where(value<=data['threshold'][nodes],data['left'][nodes],data['right'][nodes])
        nodes=np.where(active,nxt,nodes)
    else:raise ValueError('Ağaç derinliği sınırı aşıldı.')
    return data['positive'][nodes].mean(0).astype(np.float32)


def tahmin_et(resim):
    data,meta=_yukle();x=oznitelikler(resim)
    if x.shape[1]!=meta['oznitelik_sayisi']:raise ValueError('Yapı öznitelik sürümü uyuşmuyor.')
    return agac_puani(x,data).reshape(64,64)


def model_bilgisi():
    _,meta=_yukle()
    return {'yapi_modeli':meta['yontem'],'yapi_modeli_sha256':meta['sha256'],
            'egitim_goruntu_sayisi':meta['egitim_goruntu_sayisi'],
            'referans_niteligi':meta['referans_niteligi']}
