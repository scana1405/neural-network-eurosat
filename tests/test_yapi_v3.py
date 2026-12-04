import hashlib
import json
import unittest

import numpy as np
from PIL import Image

from cikarim import modeli_yukle
from engel_degerlendir import maske_metrikleri
from eurosat_analizi import analiz_et,rgb_doku_haritasi,rota_hesapla,gecis_haritasi,nokta_oner,SURUM
from yapi_ayirici import tahmin_et,model_bilgisi,oznitelikler_v3
from veri import KOK

R2=KOK/'ornekler/yapi_referanslari';R3=KOK/'ornekler/yapi_referanslari_v3'


def _resim(ad):
    with Image.open(KOK/'ornekler/eurosat_rastgele'/ad) as im:return im.convert('RGB')


class YapiV3Testleri(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model,cls.kayit,cls.cihaz=modeli_yukle(KOK/'sonuclar/cnn/en_iyi_model.pt','cpu')

    def test_varsayilan_v2_ve_v3_istege_bagli(self):
        # Nihai testte tutarlı iyileşme görülmediği için varsayılan v2 kalır.
        self.assertEqual(SURUM,'eurosat-cam-yapi-v2')
        self.assertEqual(model_bilgisi()['yapi_modeli_surumu'],'v2')
        self.assertEqual(model_bilgisi('v3')['yapi_modeli_sha256'],'1ca37364d08d9e273cbc0fdcef3da644f15ef94365009220eb968a858100f5f0')
        self.assertEqual(model_bilgisi('v2')['yapi_modeli_sha256'],'371533d6fe62a1baaf6a606ab2eb589821c78f72eebdb5b4b39e5812dd209478')
        self.assertEqual(oznitelikler_v3(_resim('Industrial_173.jpg')).shape,(4096,38))
        a=analiz_et(_resim('Industrial_173.jpg'),self.model,self.kayit,self.cihaz,yapi_surumu='v3')
        b=analiz_et(_resim('Industrial_173.jpg'),self.model,self.kayit,self.cihaz)
        self.assertEqual(a.bilgi['surum'],'eurosat-cam-yapi-v3');self.assertEqual(b.bilgi['surum'],'eurosat-cam-yapi-v2')
        with self.assertRaises(ValueError):analiz_et(_resim('Industrial_173.jpg'),self.model,self.kayit,self.cihaz,yapi_surumu='v9')

    def test_v3_puan_sonlu_ve_tekrarlanabilir(self):
        im=_resim('Industrial_1430.jpg');a=tahmin_et(im,'v3');b=tahmin_et(im,'v3')
        self.assertTrue(np.isfinite(a).all() and ((a>=0)&(a<=1)).all());np.testing.assert_array_equal(a,b)

    def test_v3_teshis_setinde_v2den_kotu_degil(self):
        top={s:np.zeros(4,int) for s in ['v2','v3']}
        for r in json.loads((R2/'dogrulama.json').read_text(encoding='utf-8')):
            with Image.open((R2/r['goruntu']).resolve()) as im:resim=im.convert('RGB')
            ref=np.asarray(Image.open(R2/r['maske']))
            for s in top:
                m=maske_metrikleri(analiz_et(resim,self.model,self.kayit,self.cihaz,yapi_surumu=s).engel,ref)
                top[s]+=[m['tp'],m['fp'],m['fn'],m['tn']]
        self.assertEqual(top['v2'].tolist()[1:3],[95,51])
        self.assertLessEqual(top['v3'][1],top['v2'][1]);self.assertLessEqual(top['v3'][2],top['v2'][2])

    def test_yeni_referanslar_ayrik_ve_gecerli_kodlu(self):
        eski={(R2/r['goruntu']).resolve().name for f in ['egitim.json','dogrulama.json'] for r in json.loads((R2/f).read_text(encoding='utf-8'))}
        ek=[r for r in json.loads((R3/'egitim_ek.json').read_text(encoding='utf-8'))]
        test=[r for r in json.loads((R3/'nihai_test.json').read_text(encoding='utf-8'))]
        ad=lambda rs:{(R3/r['goruntu']).resolve().name for r in rs}
        self.assertFalse(ad(ek)&ad(test));self.assertFalse(ad(test)&eski);self.assertFalse(ad(ek)&eski)
        sha=[hashlib.sha256(_resim(n).tobytes()).hexdigest() for n in ad(test)];self.assertEqual(len(set(sha)),len(sha))
        for r in ek+test:
            with Image.open(R3/r['maske']) as im:
                self.assertEqual(im.mode,'L');m=np.asarray(im)
            self.assertEqual(m.shape,(64,64));self.assertTrue(np.isin(m,[0,128,255]).all());self.assertTrue((m!=128).any())

    def test_bilinmeyen_kapi_reddedilir(self):
        im=Image.new('RGB',(64,64),(120,120,120))
        with self.assertRaises(ValueError):rgb_doku_haritasi(im,np.full((10,64,64),.1),np.full(10,.1),np.zeros((64,64)),'yok')

    def test_zor_ornekte_rota_kapali_hedef_ve_elle_duzeltme(self):
      for surum in ['v2','v3']:
        a=analiz_et(_resim('Industrial_1430.jpg'),self.model,self.kayit,self.cihaz,yapi_surumu=surum)
        A,B=nokta_oner(gecis_haritasi(a));s,_=rota_hesapla(a,A,B)
        self.assertEqual(s['durum'],'rota_hazir');self.assertTrue(all(gecis_haritasi(a)[y,x] for x,y in s['rota']))
        ref=np.asarray(Image.open(R2/'Industrial_1430_referans.png'))
        yy,xx=np.nonzero(a.engel&(ref==255));hedef=(int(xx[0]),int(yy[0]))
        self.assertEqual(rota_hesapla(a,A,hedef)[0]['durum'],'nokta_kapali')
        gecit=np.zeros((64,64),bool);gecit[a.engel]=True;sil=np.zeros_like(gecit);sil[max(0,hedef[1]-3):hedef[1]+4,max(0,hedef[0]-3):hedef[0]+4]=True
        self.assertEqual(rota_hesapla(a,A,hedef,ek_gecit=gecit&sil)[0]['durum'],'rota_hazir')
        r=np.array(s['rota']);mx,my=r[len(r)//2];ek=np.zeros((64,64),bool);ek[my-2:my+3,mx-2:mx+3]=True
        s2,_=rota_hesapla(a,A,B,ek_engel=ek)
        self.assertNotEqual(s2.get('rota'),s['rota']);self.assertFalse(any(ek[y,x] for x,y in s2.get('rota',[])))


if __name__=='__main__':unittest.main()
