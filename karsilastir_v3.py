"""v2 ve v3 EuroSAT engel maskelerini aynı referanslarda karşılaştırır; A–B rota gösterimleri üretir.

İki referans seti:
  teshis  ornekler/yapi_referanslari/dogrulama.json — v2'nin 1.108 piksellik 5 görüntüsü
          (Codex görsel işaretlemesi). Hata teşhisi ve aday seçimi burada yapıldı.
  nihai   ornekler/yapi_referanslari_v3/nihai_test.json — 17 görüntü, aday seçiminden
          önce görülmemiş; Claude'un GEÇİCİ GÖRSEL ETİKETLERİ (model çıktısı görülmeden).
Sonuçlar yalnızca işaretli piksellere aittir; tam görüntü veya gerçek erişim doğruluğu değildir.
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from cikarim import modeli_yukle
from eurosat_analizi import analiz_et,rota_hesapla,nokta_oner,gecis_haritasi
from engel_degerlendir import maske_metrikleri,sayilardan_metrikler

KOK=Path(__file__).resolve().parent
SETLER={'teshis':KOK/'ornekler/yapi_referanslari/dogrulama.json','nihai':KOK/'ornekler/yapi_referanslari_v3/nihai_test.json'}
HEDEF=KOK/'sonuclar/yapi_v3'


def _yukle(json_yolu):
    rows=[]
    for r in json.loads(json_yolu.read_text(encoding='utf-8')):
        with Image.open((json_yolu.parent/r['goruntu']).resolve()) as im:resim=im.convert('RGB')
        with Image.open(json_yolu.parent/r['maske']) as im:ref=np.asarray(im).copy()
        rows.append((Path(r['goruntu']).stem,r.get('grup','yapi'),resim,ref))
    return rows


def _ozet(sayac):return sayilardan_metrikler(**sayac)


def _kaplama(ax,resim,maske,baslik,ref=None,rota=None,noktalar=()):
    ax.imshow(resim,interpolation='nearest');ax.axis('off')
    ov=np.zeros((64,64,4));ov[maske]=[.94,.05,.12,.5];ax.imshow(ov,interpolation='nearest')
    if ref is not None:
        yy,xx=np.nonzero(ref==255);ax.scatter(xx,yy,s=3,c='yellow',marker='s',linewidths=0)
        yy,xx=np.nonzero(ref==0);ax.scatter(xx,yy,s=3,c='cyan',marker='s',linewidths=0)
    if rota:
        r=np.array(rota);ax.plot(r[:,0],r[:,1],c='#00ff66',lw=2)
    for (x,y),c in noktalar:ax.scatter([x],[y],s=60,c=c,edgecolors='black',zorder=5)
    ax.set_title(baslik,fontsize=9)


def main():
    HEDEF.mkdir(parents=True,exist_ok=True)
    model,kayit,cihaz=modeli_yukle(KOK/'sonuclar/cnn/en_iyi_model.pt','cpu')
    out={'not':__doc__.strip(),'setler':{}};analizler={}
    for set_adi,yol in SETLER.items():
        rows=_yukle(yol);sonuc={'goruntuler':[]};top={};grp={}
        for ad,grup,resim,ref in rows:
            satir={'goruntu':ad,'grup':grup}
            for s in ['v2','v3']:
                a=analiz_et(resim,model,kayit,cihaz,yapi_surumu=s);analizler[(ad,s)]=(resim,ref,a)
                m=maske_metrikleri(a.engel,ref);satir[s]={k:m[k] for k in ['tp','fp','fn','tn']}
                satir[s+'_tum_goruntu_engel_yuzde']=float(100*a.engel.mean())
                for d in (top.setdefault(s,{}),grp.setdefault((grup,s),{})):
                    for k in ['tp','fp','fn','tn']:d[k]=d.get(k,0)+m[k]
            sonuc['goruntuler'].append(satir)
        sonuc['toplam']={s:_ozet(v) for s,v in top.items()}
        sonuc['gruplar']={f'{g}/{s}':_ozet(v) for (g,s),v in grp.items()}
        out['setler'][set_adi]=sonuc
        print(f'\n## {set_adi}: {len(rows)} görüntü, {sonuc["toplam"]["v2"]["etiketli_piksel"]} etiketli piksel')
        print(f"{'':<16}{'FP (yanlış kapatılan açık)':>28}{'FN (kaçırılan engel)':>22}{'F1':>8}{'IoU':>8}")
        for key,m in [('toplam/'+s,sonuc['toplam'][s]) for s in ['v2','v3']]+sorted(sonuc['gruplar'].items()):
            print(f"{key:<16}{m['fp']:>28}{m['fn']:>22}{(m['engel_f1'] or 0):>8.3f}{(m['engel_iou'] or 0):>8.3f}")

    # Önce/sonra görselleri: bilinen zor örnek (teşhis) + nihai testten en çok hata kalan yapı örneği.
    for ad,dosya,notu in [('Industrial_1430','zor_ornek_1430.png','Teşhis seti (seçimde kullanıldı) · gri çatılar'),
                          ('Industrial_72','zor_ornek_72_nihai.png','Nihai test · seçimden sonra bir kez ölçüldü')]:
        fig,ax=plt.subplots(1,3,figsize=(12,4.6))
        resim,ref,a2=analizler[(ad,'v2')];_,_,a3=analizler[(ad,'v3')]
        ax[0].imshow(resim,interpolation='nearest');ax[0].axis('off');ax[0].set_title(ad+' · 64×64 kaynak',fontsize=9)
        for t,a,s in [(ax[1],a2,'v2 (önce)'),(ax[2],a3,'v3 (sonra)')]:
            m=maske_metrikleri(a.engel,ref)
            _kaplama(t,resim,a.engel,f"{s} · FP={m['fp']} FN={m['fn']} · kapalı %{100*a.engel.mean():.0f}",ref)
        fig.suptitle(f'{ad} — kırmızı: tahmini engel · sarı: referans çatı · camgöbeği: referans açık',fontsize=11)
        fig.text(.5,.02,notu+'. Referanslar kısmi görsel etikettir; genel başarı oranı değildir.',ha='center',fontsize=9)
        fig.tight_layout(rect=(0,.05,1,.93));fig.savefig(HEDEF/dosya,dpi=140);plt.close(fig)

    # A–B gösterimleri: varsayılan v2 maskesi ve deneysel v3 maskesi.
    ornekler=[]
    for ad,surum in [(ad,s) for ad in ['Industrial_1430','Industrial_72','Highway_2279'] for s in ['v2','v3']]:
        resim,ref,a=analizler[(ad,surum)]
        maske=gecis_haritasi(a);A,B=nokta_oner(maske)
        acik,_=rota_hesapla(a,A,B)
        yy,xx=np.nonzero(a.engel&(ref==255))            # referansta çatı olan ve kapalı tahmin edilen hedef
        kapali_hedef=(int(xx[len(xx)//2]),int(yy[len(yy)//2]))
        red,_=rota_hesapla(a,A,kapali_hedef)
        # Elle düzeltme 1: rotanın ortasına engel çiz -> rota değişmeli ya da kesilmeli.
        ek=np.zeros((64,64),bool);r=np.array(acik['rota']);mx,my=r[len(r)//2]
        ek[max(0,my-2):my+3,max(0,mx-2):mx+3]=True
        ek[A[1],A[0]]=ek[B[1],B[0]]=False
        cizili,_=rota_hesapla(a,A,B,ek_engel=ek)
        # Elle düzeltme 2: yanlış tahmini sil/aç -> reddedilen hedefe rota açılmalı.
        gecit=np.zeros((64,64),bool);gecit[a.engel]=True   # kullanıcının hedef çevresindeki engeli silmesi
        x0,y0=kapali_hedef;sil=np.zeros((64,64),bool);sil[max(0,y0-3):y0+4,max(0,x0-3):x0+4]=True;gecit&=sil
        acildi,_=rota_hesapla(a,A,kapali_hedef,ek_gecit=gecit)
        satir={'goruntu':ad,'yapi_surumu':surum,'A':list(A),'B':list(B),'acik_koridor':{k:acik.get(k) for k in ['durum','uzunluk_piksel']},
               'kapali_hedef':{'nokta':list(kapali_hedef),'durum':red['durum'],'aciklama':red['aciklama']},
               'elle_engel':{'piksel':int(ek.sum()),'durum':cizili['durum'],'uzunluk_piksel':cizili.get('uzunluk_piksel'),
                             'rota_degisti':cizili.get('rota')!=acik['rota'],'rota_engelden_gecmiyor':not any(ek[y,x] for x,y in cizili.get('rota',[]))},
               'elle_silme':{'acilan_piksel':int(gecit.sum()),'durum':acildi['durum'],'uzunluk_piksel':acildi.get('uzunluk_piksel')}}
        ornekler.append(satir)
        fig,ax=plt.subplots(1,4,figsize=(15,4.4))
        _kaplama(ax[0],resim,a.engel,f"Açık koridor: {acik['durum']} · {acik.get('uzunluk_piksel',0):.1f} px",rota=acik['rota'],noktalar=[(A,'white'),(B,'black')])
        _kaplama(ax[1],resim,a.engel,f"Kapalı hedef {kapali_hedef}: {red['durum']}",noktalar=[(A,'white'),(kapali_hedef,'magenta')])
        _kaplama(ax[2],resim,~gecis_haritasi(a,ek_engel=ek),f"Engel çiz ({int(ek.sum())} px): {cizili['durum']} · {cizili.get('uzunluk_piksel',0):.1f} px",rota=cizili.get('rota'),noktalar=[(A,'white'),(B,'black')])
        _kaplama(ax[3],resim,~gecis_haritasi(a,ek_gecit=gecit),f"Engeli sil/aç ({int(gecit.sum())} px): {acildi['durum']}",rota=acildi.get('rota'),noktalar=[(A,'white'),(kapali_hedef,'magenta')])
        fig.suptitle(f'{ad} · {surum} maskesinde A–B rota ve elle düzeltme',fontsize=12)
        fig.tight_layout(rect=(0,0,1,.93));fig.savefig(HEDEF/f'rota_{ad}_{surum}.png',dpi=120);plt.close(fig)
        print(f"\nRota {ad} [{surum}]: açık={acik['durum']} ({acik.get('uzunluk_piksel',0):.1f}px) | kapalı hedef={red['durum']} | "
              f"engel çiz={cizili['durum']} ({cizili.get('uzunluk_piksel',0):.1f}px, değişti={satir['elle_engel']['rota_degisti']}, engelden geçmiyor={satir['elle_engel']['rota_engelden_gecmiyor']}) | sil/aç={acildi['durum']}")
    out['rota_gosterimleri']=ornekler
    (HEDEF/'karsilastirma.json').write_text(json.dumps(out,ensure_ascii=False,indent=2),encoding='utf-8')


if __name__=='__main__':main()
