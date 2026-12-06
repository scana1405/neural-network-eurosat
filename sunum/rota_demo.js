(() => {
  const byId = id => document.getElementById(id);
  const slide = byId('rota-demo');
  const api = location.protocol === 'file:' ? 'http://127.0.0.1:8088' : '';
  const select = byId('rota-ornek');
  const randomButton = byId('rota-rastgele');
  const blockedButton = byId('rota-kapali');
  const map = byId('rota-harita');
  const maskToggle = byId('rota-maskeyi-goster');
  const errorToggle = byId('rota-hatalari-goster');
  const aButton = byId('rota-a');
  const bButton = byId('rota-b');
  const format = new Intl.NumberFormat('tr-TR', {maximumFractionDigits: 1});
  let options = [];
  let remaining = [];
  let activePoint = 'b';
  let example, a, b;
  let revision = 0;
  let loadingExamples = false;

  async function getJson(path, params) {
    const query = params ? '?' + new URLSearchParams(params) : '';
    const response = await fetch(api + path + query);
    if (!response.headers.get('content-type')?.includes('application/json')) {
      throw new Error('Canlı rota için sunum başlatıcısını çalıştırın.');
    }
    const result = await response.json();
    if (!response.ok) throw new Error(result.hata || 'Rota bilgisi alınamadı.');
    return result;
  }

  function status(title, detail, state = '') {
    byId('rota-sonuc').dataset.state = state;
    byId('rota-durum').textContent = title;
    byId('rota-aciklama').textContent = detail;
  }

  function showLayers() {
    byId('rota-maske').hidden = !example || !maskToggle.checked;
    byId('rota-hatalar').hidden = !example || !errorToggle.checked;
    byId('rota-hata-aciklama').hidden = !errorToggle.checked;
  }

  function showPoints() {
    for (const [key, point, button] of [['a', a, aButton], ['b', b, bButton]]) {
      button.setAttribute('aria-pressed', String(activePoint === key));
      button.textContent = point ? key.toUpperCase() + ' (' + point.join(', ') + ')' : key.toUpperCase();
      const marker = byId('rota-isaret-' + key);
      marker.style.display = point ? '' : 'none';
      if (point) marker.setAttribute('transform', 'translate(' + (point[0] + .5) + ' ' + (point[1] + .5) + ')');
    }
  }

  function showRoute(result) {
    byId('rota-cizgi').setAttribute('points', result.rota.map(([x, y]) => (x + .5) + ',' + (y + .5)).join(' '));
    if (result.durum === 'rota_hazir') {
      status('Rota hazır', format.format(result.uzunluk_piksel) + ' piksel · Maliyet ' + format.format(result.arazi_maliyeti), 'ok');
    } else {
      status('Rota bulunamadı', result.aciklama, 'blocked');
    }
  }

  async function openExample(id) {
    const request = ++revision;
    example = a = b = null;
    blockedButton.disabled = aButton.disabled = bButton.disabled = true;
    map.hidden = true;
    byId('rota-bos').hidden = false;
    byId('rota-cizgi').setAttribute('points', '');
    byId('rota-dogruluk').textContent = '—';
    byId('rota-olcum').textContent = '';
    byId('rota-kapsam').textContent = '';
    byId('rota-fp').textContent = '—';
    byId('rota-fn').textContent = '—';
    byId('rota-kimlik').textContent = id + ' · 64×64';
    showLayers();
    showPoints();
    status('Engeller tahmin ediliyor…', 'Görüntüden maske çıkarılıyor.');
    try {
      const data = await getJson('/api/rota-ornek', {ornek: id});
      if (request !== revision) return;
      example = data;
      a = data.a;
      b = data.b;
      select.value = id;
      byId('rota-gorsel').src = data.gorsel;
      byId('rota-gorsel').alt = data.baslik + ' · 64×64 EuroSAT görüntüsü';
      byId('rota-maske').src = data.maske;
      byId('rota-hatalar').src = data.hatalar;
      byId('rota-kimlik').textContent = data.kimlik + ' · 64×64';
      map.hidden = false;
      byId('rota-bos').hidden = true;
      aButton.disabled = bButton.disabled = false;
      blockedButton.disabled = !data.kapali_b;
      const m = data.metrik;
      byId('rota-dogruluk').textContent = '%' + format.format(m.dogruluk * 100);
      byId('rota-olcum').textContent = m.etiketli_piksel.toLocaleString('tr-TR') + ' işaretli piksel';
      byId('rota-kapsam').textContent = data.kapsam;
      byId('rota-fp').textContent = m.fp;
      byId('rota-fn').textContent = m.fn;
      showLayers();
      showPoints();
      showRoute(data.rota);
    } catch (error) {
      if (request === revision) status('Örnek yüklenemedi', error.message, 'blocked');
    }
  }

  async function start() {
    if (loadingExamples || options.length) return;
    loadingExamples = true;
    try {
      ({ornekler: options} = await getJson('/api/rota-ornekleri'));
      select.replaceChildren(...options.map(item => new Option(item.ad, item.kimlik)));
      select.disabled = randomButton.disabled = false;
      await openExample(options[0].kimlik);
    } catch (error) {
      status('Canlı demo kapalı', 'Sunum başlatıcısını çalıştırıp sayfayı yenileyin.', 'blocked');
    } finally {
      loadingExamples = false;
    }
  }

  randomButton.addEventListener('click', () => {
    if (!remaining.length || (remaining.length === 1 && remaining[0] === select.value)) {
      remaining = options.map(item => item.kimlik);
      for (let i = remaining.length - 1; i > 0; i--) {
        const j = Math.floor(Math.random() * (i + 1));
        [remaining[i], remaining[j]] = [remaining[j], remaining[i]];
      }
    }
    const index = remaining.findIndex(id => id !== select.value);
    const [next] = remaining.splice(index, 1);
    select.value = next;
    openExample(next);
  });
  select.addEventListener('change', () => openExample(select.value));
  maskToggle.addEventListener('change', showLayers);
  errorToggle.addEventListener('change', showLayers);
  aButton.addEventListener('click', () => { activePoint = 'a'; showPoints(); });
  bButton.addEventListener('click', () => { activePoint = 'b'; showPoints(); });

  async function movePoint(key, point) {
    if (!example) return;
    if (key === 'a') a = point;
    else b = point;
    showPoints();
    byId('rota-cizgi').setAttribute('points', '');
    status('Rota hesaplanıyor…', '');
    const request = ++revision;
    try {
      const result = await getJson('/api/rota', {ornek: example.kimlik, ax: a[0], ay: a[1], bx: b[0], by: b[1]});
      if (request === revision) showRoute(result);
    } catch (error) {
      if (request === revision) status('Rota hesaplanamadı', error.message, 'blocked');
    }
  }

  blockedButton.addEventListener('click', () => {
    if (example?.kapali_b) movePoint('b', example.kapali_b);
  });
  const clamp = coord => Math.min(63, Math.max(0, coord));
  map.addEventListener('click', event => {
    const rect = map.getBoundingClientRect();
    const point = [
      clamp(Math.floor((event.clientX - rect.left) * 64 / rect.width)),
      clamp(Math.floor((event.clientY - rect.top) * 64 / rect.height))
    ];
    movePoint(activePoint, point);
  });
  map.addEventListener('keydown', event => {
    const offsets = {ArrowLeft: [-1, 0], ArrowRight: [1, 0], ArrowUp: [0, -1], ArrowDown: [0, 1]};
    const offset = offsets[event.key];
    if (!example || !offset) return;
    event.preventDefault();
    event.stopPropagation();
    const point = activePoint === 'a' ? a : b;
    movePoint(activePoint, point.map((coord, i) => clamp(coord + offset[i])));
  });

  function onSlide() {
    if (slide.classList.contains('active')) start();
  }
  window.addEventListener('hashchange', onSlide);
  onSlide();
})();
