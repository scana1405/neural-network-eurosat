"""EuroSAT engel maskelerini ayrı referans maskeleriyle karşılaştırır.

Referans JSON: [{"goruntu":"...jpg","maske":"...png"}, ...].
Maske: 0 açık, 255 engel, 128 belirsiz/etiketsiz (ölçüm dışı). Yollar JSON'a
göre çözülür. Gerçek etiket verilmezse doğruluk oranı uydurulmaz.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image

from cikarim import modeli_yukle
from eurosat_analizi import analiz_et, SURUM
from veri import KOK


def maske_metrikleri(tahmin,referans):
    tahmin=np.asarray(tahmin,dtype=bool);ref=np.asarray(referans)
    if tahmin.shape!=ref.shape:raise ValueError('Tahmin ve referans boyutları aynı olmalıdır.')
    if not np.isin(ref,[0,128,255]).all():raise ValueError('Referans yalnızca 0, 128 ve 255 değerlerini içermelidir.')
    gecerli=ref!=128
    if not gecerli.any():raise ValueError('Referansta etiketli piksel yok; doğruluk hesaplanamaz.')
    y=ref[gecerli]==255;p=tahmin[gecerli]
    return sayilardan_metrikler(int(np.sum(y&p)),int(np.sum(~y&p)),int(np.sum(y&~p)),int(np.sum(~y&~p)))


def sayilardan_metrikler(tp,fp,fn,tn):
    def oran(a,b):return float(a/b) if b else None
    return {'tp':tp,'fp':fp,'fn':fn,'tn':tn,'etiketli_piksel':tp+fp+fn+tn,
            'dogruluk':oran(tp+tn,tp+fp+fn+tn),'engel_precision':oran(tp,tp+fp),
            'engel_recall':oran(tp,tp+fn),'engel_f1':oran(2*tp,2*tp+fp+fn),
            'engel_iou':oran(tp,tp+fp+fn),'acik_iou':oran(tn,tn+fp+fn)}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--referans',type=Path,required=True)
    p.add_argument('--cikti',type=Path,default=KOK/'sonuclar/engel_dogrulama.json')
    a=p.parse_args()
    try:
        kayitlar=json.loads(a.referans.read_text(encoding='utf-8'))
        if not isinstance(kayitlar,list) or not kayitlar:raise ValueError('Ayrı test görüntülerinin referans maskelerini içeren dolu bir liste gerekir.')
        # Bütün etiketleri model çalışmadan doğrula; etiketsiz set için sonuç üretme.
        veri=[];goruntuler=set()
        for row in kayitlar:
            image_path=(a.referans.parent/row['goruntu']).resolve()
            mask_path=(a.referans.parent/row['maske']).resolve()
            with Image.open(image_path) as im:resim=im.convert('RGB')
            with Image.open(mask_path) as im:
                if im.mode!='L':raise ValueError('Referans maske L modunda tek kanallı PNG olmalıdır.')
                ref=np.asarray(im).copy()
            if resim.size!=(64,64) or ref.shape!=(64,64):raise ValueError('Görüntü ve referans maske 64×64 olmalıdır; otomatik ölçekleme yoktur.')
            maske_metrikleri(np.zeros((64,64),bool),ref)
            sha=hashlib.sha256(resim.tobytes()).hexdigest()
            if sha in goruntuler:raise ValueError('Testte yinelenen görüntü var.')
            goruntuler.add(sha);veri.append((resim,ref,sha,hashlib.sha256(mask_path.read_bytes()).hexdigest()))
        model,kayit,cihaz=modeli_yukle(KOK/'sonuclar/cnn/en_iyi_model.pt','cpu')
        rows=[]
        for im,ref,sha,mask_sha in veri:
            analiz=analiz_et(im,model,kayit,cihaz)
            rows.append({'goruntu_sha256':sha,'referans_sha256':mask_sha,**maske_metrikleri(analiz.engel,ref)})
        total={k:sum(r[k] for r in rows) for k in ['tp','fp','fn','tn']}
        out={'surum':SURUM,'goruntu_sayisi':len(rows),'toplam':sayilardan_metrikler(**total),'goruntuler':rows,
             'not':'Sonuç yalnızca verilen etiketli referans piksellerine aittir. Referanslar bağımsız test için hazırlanmalı, eşik ayarlarında kullanılmamalıdır. Gerçek erişim veya yasal geçiş doğruluğu değildir.'}
        a.cikti.parent.mkdir(parents=True,exist_ok=True)
        a.cikti.write_text(json.dumps(out,ensure_ascii=False,indent=2),encoding='utf-8')
        print(json.dumps(out['toplam'],ensure_ascii=False,indent=2))
    except (OSError,KeyError,ValueError) as e:p.exit(2,f'Değerlendirme yapılamadı: {e}\n')


if __name__=='__main__':main()
