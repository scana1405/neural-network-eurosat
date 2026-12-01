"""İkili geçilebilirlik maskesinde A* ile en kısa ızgara yolu.

Koordinatlar (x, y), başlangıç sol üst (0, 0). True geçilebilir demektir.
8 komşulukta çapraz maliyet sqrt(2); engel köşelerinden çapraz geçilmez.
"""
import heapq
import math

import numpy as np
from PIL import Image


def maske_yukle(yol, boyut):
    with Image.open(yol) as resim:
        if resim.size != boyut:
            raise ValueError("Maske ve görüntü aynı boyutta olmalıdır; maske otomatik ölçeklenmez.")
        return np.asarray(resim.convert("L")) >= 128


def en_kisa_rota(gecilebilir, baslangic, bitis, komsuluk=8, maliyet=None):
    maske = np.asarray(gecilebilir, dtype=bool)
    if maske.ndim != 2 or not maske.size:
        raise ValueError("Maske boş olmayan iki boyutlu bir dizi olmalıdır.")
    if komsuluk not in (4, 8):
        raise ValueError("Komşuluk 4 veya 8 olmalıdır.")
    yukseklik, genislik = maske.shape
    for nokta in (baslangic, bitis):
        if len(nokta) != 2 or any(not isinstance(v, (int, np.integer)) for v in nokta):
            raise ValueError("Koordinatlar iki tamsayı olmalıdır.")
        x, y = nokta
        if not (0 <= x < genislik and 0 <= y < yukseklik):
            raise ValueError(f"Nokta görüntü sınırları dışında: {nokta}")
        if not maske[y, x]:
            raise ValueError(f"Başlangıç veya bitiş engel üzerinde: {nokta}")
    baslangic, bitis = tuple(baslangic), tuple(bitis)
    agirlik = None
    en_az = 1.0
    if maliyet is not None:
        agirlik = np.asarray(maliyet, dtype=np.float64)
        if agirlik.shape != maske.shape or not np.isfinite(agirlik).all() or np.any(agirlik < 1):
            raise ValueError("Arazi maliyetleri maskeyle aynı boyutta, sonlu ve en az 1 olmalıdır.")
        en_az = float(agirlik[maske].min())

    def kestirim(nokta):
        dx, dy = abs(nokta[0] - bitis[0]), abs(nokta[1] - bitis[1])
        return en_az * (dx + dy if komsuluk == 4 else max(dx, dy) + (math.sqrt(2) - 1) * min(dx, dy))

    yonler = [(1, 0), (-1, 0), (0, 1), (0, -1)]
    if komsuluk == 8:
        yonler += [(1, 1), (1, -1), (-1, 1), (-1, -1)]
    maliyetler = {baslangic: 0.0}
    onceki = {}
    kuyruk = [(kestirim(baslangic), 0.0, baslangic)]
    while kuyruk:
        _, maliyet, nokta = heapq.heappop(kuyruk)
        if maliyet > maliyetler.get(nokta, math.inf):
            continue
        if nokta == bitis:
            yol = [nokta]
            while nokta in onceki:
                nokta = onceki[nokta]
                yol.append(nokta)
            return list(reversed(yol)), maliyet
        x, y = nokta
        for dx, dy in yonler:
            nx, ny = x + dx, y + dy
            if not (0 <= nx < genislik and 0 <= ny < yukseklik) or not maske[ny, nx]:
                continue
            if dx and dy and (not maske[y, nx] or not maske[ny, x]):
                continue
            adim_maliyeti = math.sqrt(2) if dx and dy else 1.0
            if agirlik is not None:
                adim_maliyeti *= (agirlik[y,x] + agirlik[ny,nx]) / 2
            yeni = maliyet + adim_maliyeti
            if yeni < maliyetler.get((nx, ny), math.inf):
                maliyetler[nx, ny] = yeni
                onceki[nx, ny] = (x, y)
                heapq.heappush(kuyruk, (yeni + kestirim((nx, ny)), yeni, (nx, ny)))
    raise ValueError("Seçilen maskede A ile B arasında geçilebilir rota yok.")


def rota_uzunlugu(yol):
    return sum(math.dist(a,b) for a,b in zip(yol,yol[1:]))
