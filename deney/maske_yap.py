"""etiketler.json -> 0/128/255 L-modu PNG maskeler ve eğitim/test listeleri (model çalıştırmaz)."""
import hashlib,json
from pathlib import Path
import numpy as np
from PIL import Image
KOK=Path(__file__).resolve().parents[1];D=KOK/'ornekler/yapi_referanslari_v3'
info=json.loads((D/'etiketler.json').read_text(encoding='utf-8'));yy,xx=np.mgrid[:64,:64]
def cizgi(m,x0,y0,x1,y1,r,v):
    p=np.array([x1-x0,y1-y0],float);t=np.clip(((xx-x0)*p[0]+(yy-y0)*p[1])/(p@p),0,1)
    m[np.hypot(xx-(x0+t*p[0]),yy-(y0+t*p[1]))<=r]=v
listeler={}
for row in info['goruntuler']:
    m=np.full((64,64),128,np.uint8)
    for v,k,kc in [(0,'acik','acik_cizgi'),(255,'engel','engel_cizgi')]:
        for x0,y0,x1,y1 in row.get(k,[]):m[y0:y1+1,x0:x1+1]=v
        for c in row.get(kc,[]):cizgi(m,*c,v)
    if ((m==0)&(m==255)).any():raise ValueError
    Image.fromarray(m,'L').save(D/f"{row['ad']}_referans.png")
    g=f"../eurosat_rastgele/{row['ad']}.jpg"
    listeler.setdefault(row['bolme'],[]).append({'goruntu':g,'maske':f"{row['ad']}_referans.png",'grup':row.get('grup','egitim')})
    print(row['ad'],row['bolme'],'engel',int((m==255).sum()),'acik',int((m==0).sum()))
for b,l in listeler.items():(D/f'{b}.json').write_text(json.dumps(l,ensure_ascii=False,indent=2),encoding='utf-8')
