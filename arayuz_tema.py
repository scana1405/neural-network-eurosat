"""Dino Atlas renkleri ve harita görünümünün koordinat dönüşümü."""
TEMA = {
    "zemin": "#FFF4F8", "kart": "#FFFFFF", "hero": "#FCE0ED",
    "kenar": "#F0BBD0", "vurgu": "#B92967", "vurgu_uzeri": "#9D2056",
    "metin": "#503245", "ikincil": "#775A6B", "soluk": "#FCECF3",
    "nane": "#E4F5EE", "lila": "#EEE8FA", "pasif": "#E2C8D4",
}


def goruntu_alani(tuval_boyutu, resim_boyutu):
    """Oranı korunan görüntünün tuval içindeki x, y, genişlik, yüksekliği."""
    cw, ch = tuval_boyutu
    iw, ih = resim_boyutu
    oran = min(cw / iw, ch / ih)
    w, h = max(1, round(iw * oran)), max(1, round(ih * oran))
    return (cw - w) // 2, (ch - h) // 2, w, h


def piksel_noktasi(x, y, alan, resim_boyutu):
    """Kenar boşluğundaki tıklama None döndürür; görüntü içi piksele çevrilir."""
    ox, oy, w, h = alan
    iw, ih = resim_boyutu
    if not (ox <= x < ox + w and oy <= y < oy + h):
        return None
    return min(iw-1, int((x-ox) * iw / w)), min(ih-1, int((y-oy) * ih / h))
