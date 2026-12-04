"""Yeni etiketleme görüntülerini sabit tohumla eğitim/nihai test olarak ayırır (model çalıştırmaz)."""
import json,random
from pathlib import Path
KOK=Path(__file__).resolve().parents[1]
kul={'Industrial_173','Industrial_1003','Industrial_1086','Residential_114','Industrial_2111','Industrial_2395','Industrial_625','Industrial_2440','Industrial_1430'}
havuz=sorted(p.stem for p in (KOK/'ornekler/eurosat_rastgele').glob('*.jpg') if p.stem not in kul)
rng=random.Random(20261204);sec={'egitim_ek':[],'nihai_test':[]}
for sinif,ne,nt in [('Industrial',5,6),('Residential',2,3),('Highway',2,3),('River',0,2),('SeaLake',0,1),('Forest',0,2)]:
    adlar=[a for a in havuz if a.startswith(sinif+'_')];rng.shuffle(adlar)
    sec['egitim_ek']+=adlar[:ne];sec['nihai_test']+=adlar[ne:ne+nt]
sec['not']='Seçim sınıf başına sabit tohumla (20261204) rastgele; başarıya göre seçilmedi. Etiketler model çıktısı görülmeden çizildi.'
(KOK/'deney/bolme.json').write_text(json.dumps(sec,ensure_ascii=False,indent=2),encoding='utf-8');print(json.dumps(sec,indent=1))
