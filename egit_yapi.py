"""Kayıtlı kısmi eğitim maskeleriyle yapı/açık zemin ayırıcısını yeniden eğitir.

Doğrulama maskeleri eğitimde kullanılmaz. `--surum v2` (varsayılan) eski 31 öznitelikli modeli
agirliklar/yapi_ayirici/ içine, `--surum v3` deneysel 38 öznitelikli
modeli agirliklar/yapi_ayirici_v3/ içine yazar. Veri ve hiperparametreler ikisinde aynıdır. Referansların kaynağı ve sınırlamaları
ornekler/yapi_referanslari/referanslar.json içinde korunur.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image
from sklearn.ensemble import ExtraTreesClassifier

from yapi_ayirici import OZNITELIK,agac_puani

KOK=Path(__file__).resolve().parent


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--surum',choices=['v2','v3'],default='v2');surum=p.parse_args().surum
    oz_fn=OZNITELIK[surum]
    kaynak=KOK/'ornekler/yapi_referanslari/referanslar.json'
    info=json.loads(kaynak.read_text(encoding='utf-8'));xx=[];yy=[];egitim=[]
    for row in info['goruntuler']:
        if row['bolme']!='egitim':continue
        image=(kaynak.parent/row['goruntu']).resolve();mask=kaynak.parent/row['maske']
        with Image.open(image) as im:resim=im.convert('RGB')
        with Image.open(mask) as im:y=np.asarray(im).copy()
        if y.shape!=(64,64) or not np.isin(y,[0,128,255]).all():raise ValueError('Referans maske boyutu/kodları geçersiz.')
        keep=y!=128
        if not keep.any():raise ValueError('Eğitimde etiketli piksel yok.')
        xx.append(oz_fn(resim)[keep.ravel()]);yy.append((y[keep]==255).astype(np.uint8))
        egitim.append({'goruntu':image.name,'goruntu_sha256':hashlib.sha256(image.read_bytes()).hexdigest(),
                       'referans_sha256':hashlib.sha256(mask.read_bytes()).hexdigest()})
    x=np.concatenate(xx);y=np.concatenate(yy)
    if len(np.unique(y))!=2:raise ValueError('Açık zemin ve yapı örnekleri birlikte gereklidir.')
    model=ExtraTreesClassifier(n_estimators=160,max_depth=14,min_samples_leaf=3,max_features=.8,class_weight='balanced',random_state=20261204,n_jobs=8)
    model.fit(x,y)
    data={k:[] for k in ['roots','left','right','feature','threshold','positive']};offset=0
    for est in model.estimators_:
        t=est.tree_;data['roots'].append(offset)
        data['left'].extend(np.where(t.children_left<0,-1,t.children_left+offset))
        data['right'].extend(np.where(t.children_right<0,-1,t.children_right+offset))
        data['feature'].extend(t.feature);data['threshold'].extend(t.threshold)
        values=t.value[:,0,:];data['positive'].extend(values[:,1]/values.sum(1));offset+=t.node_count
    data={k:np.asarray(v,dtype=np.float64 if k in ['threshold','positive'] else np.int32) for k,v in data.items()}
    np.testing.assert_allclose(agac_puani(x,data),model.predict_proba(x)[:,1],rtol=1e-6,atol=1e-6)
    dest=KOK/('agirliklar/yapi_ayirici' if surum=='v2' else 'agirliklar/yapi_ayirici_v3');dest.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(dest/'agaclar.npz',**data)
    meta={'yontem':'ExtraTrees yapı/açık zemin ayırıcı','sha256':hashlib.sha256((dest/'agaclar.npz').read_bytes()).hexdigest(),
          'oznitelik_sayisi':x.shape[1],'agac_sayisi':160,'egitim_goruntu_sayisi':len(egitim),
          'egitim_piksel_sayisi':len(y),'egitim_sinif_sayilari':np.bincount(y).tolist(),
          'referans_niteligi':info['referans_niteligi'],'egitim_kaynaklari':egitim,
          'ayri_dogrulama_goruntu_sayisi':sum(r['bolme']=='dogrulama' for r in info['goruntuler']),
          'agirliklar_pickle_icermez':True,'tohum':20261204,'surum':'yerel-rgb-yapi-v1' if surum=='v2' else 'genis-rgb-yapi-v3',
          'oznitelik_surumu':surum,
          'kaynak':'Bu projenin kısmi görsel referansları; yeni bir CNN değildir.'}
    (dest/'agaclar.json').write_text(json.dumps(meta,ensure_ascii=False,indent=2),encoding='utf-8')
    print(f'{surum}: {x.shape[1]} öznitelik, {len(egitim)} görüntü, {len(y)} etiketli piksel, 160 ağaç. Doğrulama örnekleri eğitim dışı.')


if __name__=='__main__':main()
