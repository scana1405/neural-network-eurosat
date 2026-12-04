import json
import unittest

import numpy as np
from PIL import Image

from cikarim import modeli_yukle
from eurosat_analizi import analiz_et,rgb_doku_haritasi
from yapi_ayirici import oznitelikler,tahmin_et,model_bilgisi
from veri import KOK,SINIFLAR


class YapiAyiriciTestleri(unittest.TestCase):
    def test_guvenli_sayisal_model_sonlu_ve_tekrarlanabilir(self):
        im=Image.open(KOK/'ornekler/eurosat_rastgele/Industrial_173.jpg').convert('RGB')
        a=tahmin_et(im);b=tahmin_et(im)
        self.assertEqual(a.shape,(64,64));self.assertTrue(np.isfinite(a).all())
        self.assertTrue(((a>=0)&(a<=1)).all());np.testing.assert_array_equal(a,b)
        self.assertEqual(model_bilgisi()['egitim_goruntu_sayisi'],4)

    def test_referans_goruntuleri_egitim_ve_dogrulamada_ayri(self):
        meta=json.loads((KOK/'ornekler/yapi_referanslari/referanslar.json').read_text(encoding='utf-8'))
        train={r['goruntu_sha256'] for r in meta['goruntuler'] if r['bolme']=='egitim'}
        val={r['goruntu_sha256'] for r in meta['goruntuler'] if r['bolme']=='dogrulama'}
        self.assertEqual(len(train),4);self.assertEqual(len(val),5);self.assertFalse(train&val)

    def test_boyut_kontrolu(self):
        with self.assertRaises(ValueError):oznitelikler(Image.new('RGB',(128,128)))

    def test_yapi_maskesi_komsu_acik_zemine_sisirilmez(self):
        im=Image.new('RGB',(64,64),(140,140,140));p=np.zeros((10,64,64));g=np.zeros(10)
        p[SINIFLAR.index('Industrial')]=1;g[SINIFLAR.index('Industrial')]=1
        roof=np.zeros((64,64));roof[20:25,20:25]=1
        e,*_=rgb_doku_haritasi(im,p,g,roof)
        self.assertTrue(e[22,22]);self.assertFalse(e[19,22]);self.assertFalse(e[25,22])

    def test_ilk_sanayi_orneginde_yol_acik_cati_kapali(self):
        model,kayit,cihaz=modeli_yukle(KOK/'sonuclar/cnn/en_iyi_model.pt','cpu')
        im=Image.open(KOK/'ornekler/eurosat_rastgele/Industrial_173.jpg').convert('RGB')
        a=analiz_et(im,model,kayit,cihaz)
        self.assertFalse(a.engel[31,12]);self.assertFalse(a.engel[13,32])
        self.assertTrue(a.engel[37,26]);self.assertTrue(a.engel[50,19])


if __name__=='__main__':unittest.main()
