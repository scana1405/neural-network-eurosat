"""v2 hatalarının kaynağını ayrıştırır: ayırıcı puanı mı, CNN kapısı mı, başka neden mi?"""
import json,sys
from pathlib import Path
import numpy as np
from PIL import Image
KOK=Path(__file__).resolve().parents[1];sys.path.insert(0,str(KOK))
from cikarim import modeli_yukle
from eurosat_analizi import sinif_kaniti,rgb_doku_haritasi
from yapi_ayirici import tahmin_et
from veri import SINIFLAR
idx={n:i for i,n in enumerate(SINIFLAR)}
src=KOK/'ornekler/yapi_referanslari/referanslar.json';info=json.loads(src.read_text(encoding='utf-8'))
model,kayit,cihaz=modeli_yukle(KOK/'sonuclar/cnn/en_iyi_model.pt','cpu')
tot={}
for row in info['goruntuler']:
    if row['bolme']!='dogrulama':continue
    resim=Image.open(src.parent/row['goruntu']).convert('RGB');ref=np.asarray(Image.open(src.parent/row['maske']))
    yerel,genel=sinif_kaniti(resim,model,kayit,cihaz);yk=tahmin_et(resim)
    engel,neden,ham,_=rgb_doku_haritasi(resim,yerel,genel,yk)
    p=.7*yerel+.3*genel[:,None,None];yapi=p[idx['Industrial']]+p[idx['Residential']];kapi=np.clip(yapi/.5,0,1)
    lum=np.asarray(resim,np.float32).mean(2)/255
    name=Path(row['goruntu']).stem
    print(f"\n== {name} genel Ind+Res={genel[idx['Industrial']]+genel[idx['Residential']]:.2f} top={SINIFLAR[genel.argmax()]}")
    fn=(ref==255)&~engel;fp=(ref==0)&engel;tp=(ref==255)&engel
    for ad,m in [('FN',fn),('FP',fp),('TP',tp)]:
        if not m.any():print(f'  {ad}: 0');continue
        ayirici_dusuk=m&(yk<.57);kapi_basti=m&(yk>=.57)&(yk*kapi<.57)
        print(f"  {ad}: {m.sum():3d} | ayırıcı<.57: {ayirici_dusuk.sum():3d} | ayırıcı>=.57 ama CNN kapısı bastırdı: {kapi_basti.sum():3d} | ort ayırıcı={yk[m].mean():.2f} ort CNN yapı={yapi[m].mean():.2f} ort lum={lum[m].mean():.2f} nedenler={np.bincount(neden[m],minlength=6).tolist()}")
        for k,v in [('n',m.sum()),('ay_dusuk',ayirici_dusuk.sum()),('kapi',kapi_basti.sum())]:tot[(ad,k)]=tot.get((ad,k),0)+int(v)
print('\nTOPLAM',{f'{a}_{b}':v for (a,b),v in tot.items()})
