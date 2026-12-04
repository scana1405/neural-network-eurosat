"""v2 ve küçük, karşılaştırılabilir adayları aynı referans maskelerinde ölçer.

Kullanım:
  python deney/adaylar.py teshis   # 5 görüntülük teşhis seti (v2'nin 1.108 pikseli); aday seçimi burada
  python deney/adaylar.py nihai    # daha önce görülmemiş nihai test seti; seçimden SONRA bir kez
  python deney/adaylar.py havuz    # 200 rastgele EuroSAT: su/bitki/engel oranı gerilemesi

Adaylar (hepsi aynı CNN, aynı 0,57 eşik, aynı rota kodu):
  v2         mevcut model (agaclar.npz)
  A_yumusak  v2 ayırıcısı, CNN kapısı yumuşatılmış: yapı = ayırıcı × (0,5 + 0,5·kapı)
  B_veri     aynı 31 öznitelik; eğitim = eski 4 + yeni 8 görüntü (gri çatı / açık asfalt)
  C_oz_eski  38 öznitelik (geniş ölçek + tepe-şapka); eğitim yalnız eski 4 görüntü
  C_oz_veri  38 öznitelik; eski 4 + yeni 8 görüntü
  D_dengeli  38 öznitelik; eski 4 + yeni 8; her görüntü×sınıf eşit ağırlık
  K_esik050  KONTROL: v2 ayırıcısının etkin eşiğini 0,50'ye indirme (başarı sayılmaz)
"""
import json,sys
from pathlib import Path
import numpy as np
from PIL import Image
from scipy import ndimage as ndi
from sklearn.ensemble import ExtraTreesClassifier

KOK=Path(__file__).resolve().parents[1];sys.path.insert(0,str(KOK))
from cikarim import modeli_yukle
from eurosat_analizi import sinif_kaniti,rgb_doku_haritasi
from engel_degerlendir import maske_metrikleri,sayilardan_metrikler
import yapi_ayirici
from yapi_ayirici import oznitelikler,oznitelikler_v3

R2=KOK/'ornekler/yapi_referanslari';R3=KOK/'ornekler/yapi_referanslari_v3'


# Üretimdeki v3 öznitelikleri (yapi_ayirici.oznitelikler_v3) bu deneyde 'C_*' adaylarının özniteliğidir.
oznitelikler_genis=oznitelikler_v3


def _resim(goruntu,kok):
    with Image.open((kok/goruntu).resolve()) as im:return im.convert('RGB')


def _maske(path):
    with Image.open(path) as im:
        if im.mode!='L':raise ValueError('L modu gerekli')
        return np.asarray(im).copy()


def egitim_ornekleri(yeni_veri):
    rows=[(r['goruntu'],R2/r['maske'],R2) for r in json.loads((R2/'egitim.json').read_text(encoding='utf-8'))]
    if yeni_veri:rows+=[(r['goruntu'],R3/r['maske'],R3) for r in json.loads((R3/'egitim_ek.json').read_text(encoding='utf-8'))]
    return [(_resim(g,k),_maske(m)) for g,m,k in rows]


def egit(oz_fn,yeni_veri,dengeli=False):
    xx=[];yy=[];ww=[]
    for resim,y in egitim_ornekleri(yeni_veri):
        keep=(y!=128).ravel();xx.append(oz_fn(resim)[keep]);yy.append((y.ravel()[keep]==255).astype(np.uint8))
        # dengeli: her görüntüde her sınıfın toplam ağırlığı eşit (tek görüntü/sınıf baskın olmasın)
        w=np.ones(len(yy[-1]))
        if dengeli:
            for c in (0,1):
                if (yy[-1]==c).any():w[yy[-1]==c]=1/(yy[-1]==c).sum()
        ww.append(w)
    x=np.concatenate(xx);y=np.concatenate(yy);sw=np.concatenate(ww) if dengeli else None
    # egit_yapi.py ile aynı hiperparametreler; yalnızca veri/öznitelik değişir.
    m=ExtraTreesClassifier(n_estimators=160,max_depth=14,min_samples_leaf=3,max_features=.8,class_weight='balanced',random_state=20261204,n_jobs=8).fit(x,y,sample_weight=sw)
    return (lambda resim:m.predict_proba(oz_fn(resim))[:,1].reshape(64,64).astype(np.float32)),{'piksel':len(y),'sinif':np.bincount(y).tolist()}


def adaylari_kur():
    ad={'v2':((lambda r:yapi_ayirici.tahmin_et(r,'v2')),'carpim'),'A_yumusak':((lambda r:yapi_ayirici.tahmin_et(r,'v2')),'yumusak'),
        'K_esik050':((lambda r:np.clip(yapi_ayirici.tahmin_et(r,'v2')*(.57/.50),0,1)),'carpim')}
    bilgi={}
    for isim,oz,veri,dg in [('B_veri',oznitelikler,True,False),('C_oz_eski',oznitelikler_genis,False,False),('C_oz_veri',oznitelikler_genis,True,False),('D_dengeli',oznitelikler_genis,True,True)]:
        f,b=egit(oz,veri,dg);ad[isim]=(f,'carpim');bilgi[isim]=b
    return ad,bilgi


class Degerlendirici:
    def __init__(self):
        self.model,self.kayit,self.cihaz=modeli_yukle(KOK/'sonuclar/cnn/en_iyi_model.pt','cpu');self._k={}
    def maske(self,resim,yk_fn,kapi):
        key=resim.tobytes()
        if key not in self._k:self._k[key]=sinif_kaniti(resim,self.model,self.kayit,self.cihaz)
        yerel,genel=self._k[key]
        return rgb_doku_haritasi(resim,yerel,genel,yk_fn(resim),kapi)


def olc(adaylar,set_rows,ev):
    out={}
    for isim,(fn,kapi) in adaylar.items():
        per=[];gr={}
        for resim,ref,ad,grup in set_rows:
            engel,neden,*_=ev.maske(resim,fn,kapi);mm=maske_metrikleri(engel,ref)
            per.append({'goruntu':ad,'grup':grup,**{k:mm[k] for k in ['tp','fp','fn','tn']}})
            for k in ['tp','fp','fn','tn']:gr.setdefault(grup,{}).setdefault(k,0);gr[grup][k]+=mm[k]
        tot={k:sum(p[k] for p in per) for k in ['tp','fp','fn','tn']}
        out[isim]={'toplam':sayilardan_metrikler(**tot),'gruplar':{g:sayilardan_metrikler(**v) for g,v in gr.items()},'goruntuler':per}
    return out


def tablo(out,baslik):
    print(f'\n### {baslik}')
    print(f"{'aday':<11}{'yanlış kapatılan açık (FP)':>27}{'kaçırılan engel (FN)':>22}{'F1':>8}{'IoU':>8}{'açık IoU':>10}")
    for isim,o in out.items():
        t=o['toplam'];print(f"{isim:<11}{t['fp']:>27}{t['fn']:>22}{t['engel_f1']:>8.3f}{t['engel_iou']:>8.3f}{t['acik_iou']:>10.3f}")
        for g,m in o['gruplar'].items():
            if len(o['gruplar'])>1:print(f"  └ {g:<7}{m['fp']:>27}{m['fn']:>22}{(m['engel_f1'] or 0):>8.3f}{(m['engel_iou'] or 0):>8.3f}{(m['acik_iou'] or 0):>10.3f}")


def main():
    mod=sys.argv[1] if len(sys.argv)>1 else 'teshis'
    adaylar,bilgi=adaylari_kur();ev=Degerlendirici();hedef=KOK/'sonuclar/yapi_v3_deney';hedef.mkdir(parents=True,exist_ok=True)
    if mod in ('teshis','nihai'):
        if mod=='teshis':
            rows=[(_resim(r['goruntu'],R2),_maske(R2/r['maske']),Path(r['goruntu']).stem,'yapi') for r in json.loads((R2/'dogrulama.json').read_text(encoding='utf-8'))]
        else:
            rows=[(_resim(r['goruntu'],R3),_maske(R3/r['maske']),Path(r['goruntu']).stem,r['grup']) for r in json.loads((R3/'nihai_test.json').read_text(encoding='utf-8'))]
        out=olc(adaylar,rows,ev);tablo(out,mod)
        (hedef/f'{mod}.json').write_text(json.dumps({'egitim':bilgi,'adaylar':out},ensure_ascii=False,indent=1),encoding='utf-8')
        if mod=='teshis':
            print('\nIndustrial_1430 (bilinen zor örnek):')
            for isim,o in out.items():
                p=[g for g in o['goruntuler'] if g['goruntu']=='Industrial_1430'][0];print(f"  {isim:<11} FP={p['fp']:3d} FN={p['fn']:3d} TP={p['tp']:3d}")
    elif mod=='havuz':
        havuz=sorted((KOK/'ornekler/eurosat_rastgele').glob('*.jpg'));sec=[a for a in sys.argv[2:]] or ['v2','B_veri','C_oz_veri']
        res={a:{} for a in sec}
        for p in havuz:
            sinif=p.stem.split('_')[0];resim=_resim(p.name,p.parent)
            for a in sec:
                engel,neden,*_=ev.maske(resim,*adaylar[a]);d=res[a].setdefault(sinif,np.zeros(7))
                d[:6]+=np.bincount(neden.ravel(),minlength=6);d[6]+=1
        print(f"\n### 200 görüntülük havuz: sınıf başına ortalama piksel yüzdesi (su / bitki / yapı / toplam engel)")
        for sinif in sorted(res[sec[0]]):
            line=f'{sinif:<22}'
            for a in sec:
                d=res[a][sinif];n=d[6]*4096;line+=f" | {a}: {100*d[1]/n:5.1f} {100*d[2]/n:5.1f} {100*d[3]/n:5.1f} {100*d[1:6].sum()/n:5.1f}"
            print(line)
        (hedef/'havuz.json').write_text(json.dumps({a:{s:(100*v[:6]/(v[6]*4096)).tolist() for s,v in r.items()} for a,r in res.items()},indent=1),encoding='utf-8')


if __name__=='__main__':main()
