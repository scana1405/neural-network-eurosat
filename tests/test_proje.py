"""Rota optimalitesi, hata durumları ve kaydedilmiş CNN ile çıkarım kontrolleri."""
import math
from pathlib import Path
import tempfile
import unittest

import networkx as nx
import numpy as np
from PIL import Image

from cikarim import goruntu_hazirla, modeli_yukle, tahmin_et
from rota import en_kisa_rota, maske_yukle
from veri import KOK, SINIFLAR


class RotaTestleri(unittest.TestCase):
    def test_bos_alanda_uzunluk(self):
        m = np.ones((7, 7), dtype=bool)
        for komsuluk, beklenen in [(4, 12), (8, 6 * math.sqrt(2))]:
            yol, uzunluk = en_kisa_rota(m, (0, 0), (6, 6), komsuluk)
            self.assertAlmostEqual(uzunluk, beklenen)
            self.assertEqual((yol[0], yol[-1]), ((0, 0), (6, 6)))

    def test_ayni_nokta(self):
        self.assertEqual(en_kisa_rota(np.ones((1, 1)), (0, 0), (0, 0)), ([(0, 0)], 0))

    def test_yuksek_cozunurluklu_ornekte_yol_koridorundan_cikilmaz(self):
        with Image.open(KOK / 'ornekler/phoenix_1280.png') as im:
            self.assertEqual(im.size, (1280, 1280))
        m = maske_yukle(KOK / 'ornekler/phoenix_yol_maskesi.png', (1280, 1280))
        yol, uzunluk = en_kisa_rota(m, (80, 160), (1170, 790))
        self.assertEqual((yol[0], yol[-1]), ((80, 160), (1170, 790)))
        self.assertTrue(all(m[y, x] for x, y in yol))
        self.assertGreater(uzunluk, math.dist(yol[0], yol[-1]))

    def test_kose_kesme_yok(self):
        with self.assertRaisesRegex(ValueError, "rota yok"):
            en_kisa_rota([[1, 0], [0, 1]], (0, 0), (1, 1))

    def test_engeli_dolas(self):
        m = np.ones((5, 7), dtype=bool)
        m[:4, 3] = False
        yol, uzunluk = en_kisa_rota(m, (0, 0), (6, 0), 4)
        self.assertEqual(uzunluk, 14)
        self.assertIn((3, 4), yol)
        self.assertTrue(all(m[y, x] for x, y in yol))

    def test_gecersiz_noktalar(self):
        for a, b in [((-1, 0), (1, 1)), ((2, 0), (1, 1)), ((0.5, 0), (1, 1))]:
            with self.subTest(a=a), self.assertRaises(ValueError):
                en_kisa_rota(np.ones((2, 2)), a, b)
        with self.assertRaisesRegex(ValueError, "engel"):
            en_kisa_rota([[0, 1], [1, 1]], (0, 0), (1, 1))

    def test_gecersiz_maske_ve_komsuluk(self):
        for m in [[], [1, 0], np.zeros((0, 2))]:
            with self.assertRaises(ValueError):
                en_kisa_rota(m, (0, 0), (0, 0))
        with self.assertRaises(ValueError):
            en_kisa_rota([[1]], (0, 0), (0, 0), 6)

    def test_maske_boyutu_ve_esik(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "mask.png"
            Image.fromarray(np.array([[0, 127], [128, 255]], dtype=np.uint8)).save(p)
            np.testing.assert_array_equal(maske_yukle(p, (2, 2)), [[False, False], [True, True]])
            with self.assertRaises(ValueError):
                maske_yukle(p, (3, 3))

    def test_astar_networkx_dijkstra_ile_150_haritada_ayni(self):
        rng = np.random.default_rng(42)
        for i in range(150):
            m = rng.random((8, 9)) > 0.28
            m[0, 0] = m[-1, -1] = True
            a, b = (0, 0), (8, 7)
            komsuluk = 4 if i % 2 else 8
            graph = nx.Graph()
            for y, x in np.argwhere(m):
                graph.add_node((int(x), int(y)))
            for x, y in list(graph.nodes):
                for nx_, ny in list(graph.nodes):
                    dx, dy = abs(x - nx_), abs(y - ny)
                    if dx + dy == 1:
                        graph.add_edge((x, y), (nx_, ny), weight=1.0)
                    elif komsuluk == 8 and dx == dy == 1 and m[y, nx_] and m[ny, x]:
                        graph.add_edge((x, y), (nx_, ny), weight=math.sqrt(2))
            with self.subTest(harita=i):
                if nx.has_path(graph, a, b):
                    yol, uzunluk = en_kisa_rota(m, a, b, komsuluk)
                    self.assertAlmostEqual(uzunluk, nx.dijkstra_path_length(graph, a, b))
                    self.assertTrue(all(graph.has_edge(u, v) for u, v in zip(yol, yol[1:])))
                else:
                    with self.assertRaisesRegex(ValueError, "rota yok"):
                        en_kisa_rota(m, a, b, komsuluk)


class CikarimTestleri(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model, cls.kayit, cls.cihaz = modeli_yukle(KOK / "sonuclar/cnn/en_iyi_model.pt", "cpu")

    def test_kayitli_cnn_yuklenir(self):
        self.assertTrue(self.kayit["ayar"]["cnn"])
        self.assertEqual(self.kayit["tur"], 95)
        self.assertFalse(self.model.training)

    def test_veri_klasoru_gerekmeden_tahmin(self):
        sonuc = tahmin_et(Image.new("RGB", (64, 64), (70, 120, 50)), self.model, self.kayit, self.cihaz)
        self.assertEqual({s["sinif"] for s in sonuc}, set(SINIFLAR))
        self.assertAlmostEqual(sum(s["softmax_skoru"] for s in sonuc), 1, places=5)
        self.assertGreaterEqual(sonuc[0]["softmax_skoru"], sonuc[-1]["softmax_skoru"])

    def test_boyut_degisimine_acik_onay(self):
        resim = Image.new("RGB", (128, 80))
        with self.assertRaises(ValueError):
            goruntu_hazirla(resim)
        self.assertEqual(goruntu_hazirla(resim, True).shape, (1, 3, 64, 64))

    def test_gri_goruntu_rgb_olur(self):
        x = goruntu_hazirla(Image.new("L", (64, 64), 90))
        self.assertEqual(x.dtype, np.uint8)
        self.assertTrue(np.all(x == 90))

    def test_olmayan_model(self):
        with self.assertRaises(FileNotFoundError):
            modeli_yukle(KOK / "olmayan_model.pt", "cpu")


if __name__ == "__main__":
    unittest.main(verbosity=2)
