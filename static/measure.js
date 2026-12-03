/* Measure an image: how much of a frame does a window of a given size cover?
 *
 * A look-only tool. An image (opened, dropped, or the frame open in the labeller) is shown with
 * rulers in image pixels along the top and left, and a window - 1280 x 720 by default - sits on
 * it. Drag the window to place it; the panel says what share of the width, height and area it
 * covers, and what resizing the whole image to that size would give instead. Nothing is cropped,
 * resized or saved.
 *
 * Uses $ and a few globals (cur, folder, setView, esc) from app.js. */
(() => {
  const RULER_BG = '#f2f4f7', INK = '#1b2230', DIM = '#8b97a7', ACCENT = '#f5c518', ACCENT_EDGE = '#e0ae00';
  const CANVAS_BG = '#eceff3';

  const stage = $('#m-stage'), cv = $('#m-cv'), g = cv.getContext('2d');
  const rx = $('#m-rx'), ry = $('#m-ry'), corner = $('#m-corner');
  let img = null, iw = 0, ih = 0, imName = '', objUrl = null;
  let win = {w: 1280, h: 720, x: 0, y: 0};
  let vp = {x: 0, y: 0, s: 1};                  // screen = image * s + (x, y), in CSS pixels
  let drag = null, hover = null, prevView = 'browse';

  const toImg = (px, py) => [(px - vp.x) / vp.s, (py - vp.y) / vp.s];
  const toScr = (ix, iy) => [ix * vp.s + vp.x, iy * vp.s + vp.y];
  const dpr = () => window.devicePixelRatio || 1;

  function sizeCanvas(c) {
    const r = c.getBoundingClientRect(), d = dpr();
    const w = Math.max(1, Math.round(r.width * d)), h = Math.max(1, Math.round(r.height * d));
    if (c.width !== w || c.height !== h) { c.width = w; c.height = h; }
    const x = c.getContext('2d');
    x.setTransform(d, 0, 0, d, 0, 0);
    return [r.width, r.height, x];
  }

  /* ---------------------------------------------------------------- the window */
  // Inside the image when it fits; when it is bigger than the image on a side, it may only move
  // so far that the image stays inside it.
  function clampWin() {
    const lim = (v, size, full) => size <= full ? Math.min(Math.max(0, v), full - size)
                                                : Math.min(Math.max(full - size, v), 0);
    win.x = Math.round(lim(win.x, win.w, iw));
    win.y = Math.round(lim(win.y, win.h, ih));
  }
  function centreWin() { win.x = Math.round((iw - win.w) / 2); win.y = Math.round((ih - win.h) / 2); clampWin(); }
  function setWinSize(w, h) {
    const cx = win.x + win.w / 2, cy = win.y + win.h / 2;   // keep it where it was, by its centre
    win.w = Math.max(1, Math.round(w)); win.h = Math.max(1, Math.round(h));
    win.x = Math.round(cx - win.w / 2); win.y = Math.round(cy - win.h / 2);
    if (img) clampWin();
    $('#m-w').value = win.w; $('#m-h').value = win.h;
    const key = `${win.w}x${win.h}`;
    $('#m-preset').value = [...$('#m-preset').options].some(o => o.value === key) ? key : 'custom';
    draw(); stats();
  }

  /* ---------------------------------------------------------------- view */
  function fit() {
    if (!img) return;
    const [W, H] = [stage.clientWidth, stage.clientHeight];
    vp.s = Math.min(W / iw, H / ih) * 0.92;
    vp.x = (W - iw * vp.s) / 2; vp.y = (H - ih * vp.s) / 2;
    draw();
  }

  function draw() {
    const [W, H, c] = sizeCanvas(cv);
    c.fillStyle = CANVAS_BG; c.fillRect(0, 0, W, H);
    if (img) {
      c.imageSmoothingEnabled = vp.s < 2;
      c.drawImage(img, vp.x, vp.y, iw * vp.s, ih * vp.s);
      const [x0, y0] = toScr(win.x, win.y), [x1, y1] = toScr(win.x + win.w, win.y + win.h);
      // everything outside the window is dimmed, so the covered part reads at a glance
      c.save();
      c.beginPath(); c.rect(0, 0, W, H); c.rect(x0, y0, x1 - x0, y1 - y0);
      c.fillStyle = 'rgba(20,26,36,.45)'; c.fill('evenodd');
      c.restore();
      // the window: a dark line under a yellow one stays visible on sky and shadow alike
      const over = win.w > iw || win.h > ih;
      c.lineWidth = 3; c.strokeStyle = 'rgba(16,20,26,.55)'; c.strokeRect(x0, y0, x1 - x0, y1 - y0);
      c.lineWidth = 2; c.strokeStyle = over ? '#d4493c' : ACCENT; c.strokeRect(x0, y0, x1 - x0, y1 - y0);
      // its size, on a tag at the top-left corner
      const tag = `${win.w} × ${win.h}`;
      c.font = '600 12px ui-monospace, monospace';
      const tw = c.measureText(tag).width + 12;
      const ty = y0 - 22 >= 0 ? y0 - 22 : y0 + 4;
      c.fillStyle = over ? '#d4493c' : ACCENT; c.fillRect(x0, ty, tw, 18);
      c.fillStyle = over ? '#fff' : INK; c.fillText(tag, x0 + 6, ty + 13);
      // a faint cross through its centre
      c.setLineDash([4, 5]); c.lineWidth = 1; c.strokeStyle = 'rgba(255,255,255,.55)';
      const mx = (x0 + x1) / 2, my = (y0 + y1) / 2;
      c.beginPath(); c.moveTo(mx, y0); c.lineTo(mx, y1); c.moveTo(x0, my); c.lineTo(x1, my); c.stroke();
      c.setLineDash([]);
    }
    drawRuler(rx, true); drawRuler(ry, false); drawCorner();
  }

  // A step for labelled ticks that keeps them about 80 screen px apart: 1, 2, 5, 10, 20, 50 ...
  function niceStep(minPx) {
    const raw = minPx / vp.s, p = Math.pow(10, Math.floor(Math.log10(raw)));
    for (const m of [1, 2, 5, 10]) if (m * p >= raw) return m * p;
    return 10 * p;
  }

  function drawRuler(canvas, horiz) {
    const [W, H, c] = sizeCanvas(canvas);
    c.fillStyle = RULER_BG; c.fillRect(0, 0, W, H);
    const len = horiz ? W : H, thick = horiz ? H : W;
    if (img) {
      const off = horiz ? vp.x : vp.y, full = horiz ? iw : ih;
      const at = v => v * vp.s + off;
      // the image's extent in white, the window's span in yellow
      c.fillStyle = '#fff';
      horiz ? c.fillRect(at(0), 0, full * vp.s, H) : c.fillRect(0, at(0), W, full * vp.s);
      c.fillStyle = 'rgba(245,197,24,.35)';
      const a = horiz ? win.x : win.y, b = a + (horiz ? win.w : win.h);
      horiz ? c.fillRect(at(a), 0, (b - a) * vp.s, H) : c.fillRect(0, at(a), W, (b - a) * vp.s);
      c.fillStyle = ACCENT_EDGE;
      for (const v of [a, b]) horiz ? c.fillRect(at(v) - 1, 0, 2, H) : c.fillRect(0, at(v) - 1, W, 2);
      // ticks
      const step = niceStep(80), minor = step / (String(step)[0] === '2' ? 4 : 5);
      const first = Math.floor(((0 - off) / vp.s) / minor) * minor;
      const last = (len - off) / vp.s;
      c.strokeStyle = DIM; c.fillStyle = '#4a5566'; c.lineWidth = 1;
      c.font = '10px ui-monospace, monospace';
      for (let v = first; v <= last; v += minor) {
        const p = Math.round(at(v)) + .5, major = Math.abs(v / step - Math.round(v / step)) < 1e-6;
        const tl = major ? thick * .55 : thick * .25;
        c.beginPath();
        if (horiz) { c.moveTo(p, H); c.lineTo(p, H - tl); } else { c.moveTo(W, p); c.lineTo(W - tl, p); }
        c.stroke();
        if (major) {
          const label = String(Math.round(v));
          if (horiz) c.fillText(label, p + 3, 10);
          else { c.save(); c.translate(10, p - 3); c.rotate(-Math.PI / 2); c.fillText(label, 0, 0); c.restore(); }
        }
      }
      // where the pointer is
      if (hover) {
        const p = Math.round(horiz ? hover.sx : hover.sy) + .5;
        c.strokeStyle = '#d4493c';
        c.beginPath();
        if (horiz) { c.moveTo(p, 0); c.lineTo(p, H); } else { c.moveTo(0, p); c.lineTo(W, p); }
        c.stroke();
      }
    }
    c.fillStyle = '#d5dbe3';
    horiz ? c.fillRect(0, H - 1, W, 1) : c.fillRect(W - 1, 0, 1, H);
  }

  function drawCorner() {
    const [W, H, c] = sizeCanvas(corner);
    c.fillStyle = RULER_BG; c.fillRect(0, 0, W, H);
    c.fillStyle = DIM; c.font = '9px ui-monospace, monospace'; c.fillText('px', 6, H - 6);
    c.fillStyle = '#d5dbe3'; c.fillRect(W - 1, 0, 1, H); c.fillRect(0, H - 1, W, 1);
  }

  /* ---------------------------------------------------------------- numbers */
  const pct = v => `${(v * 100).toFixed(1)}%`;
  function bar(label, value, detail) {
    const v = Math.max(0, Math.min(1, value));
    return `<div class="m-stat"><div class="m-sl"><span>${label}</span><b>${pct(value)}</b></div>
      <div class="m-bar"><i style="width:${v * 100}%"></i></div><div class="m-sd">${detail}</div></div>`;
  }
  function stats() {
    const el = $('#m-stats');
    if (!img) { el.innerHTML = '<p class="m-info">Open an image to measure.</p>'; return; }
    const cw = Math.min(win.w, iw), ch = Math.min(win.h, ih);
    // resizing the whole image to fit inside the window, for comparison with cropping
    const k = Math.min(win.w / iw, win.h / ih);
    const rw = Math.round(iw * k), rh = Math.round(ih * k);
    const over = [];
    if (win.w > iw) over.push(`${win.w - iw} px wider`);
    if (win.h > ih) over.push(`${win.h - ih} px taller`);
    el.innerHTML =
      bar('Width', cw / iw, `${cw} of ${iw} px`) +
      bar('Height', ch / ih, `${ch} of ${ih} px`) +
      bar('Area', (cw * ch) / (iw * ih), `${(cw * ch / 1e6).toFixed(2)} of ${(iw * ih / 1e6).toFixed(2)} MP`) +
      `<div class="m-kv"><span>Window at</span><b>${win.x}, ${win.y} → ${win.x + win.w}, ${win.y + win.h}</b></div>` +
      `<div class="m-kv"><span>Whole image resized to fit it</span><b>${rw} × ${rh} (${pct(k)})</b></div>` +
      (over.length ? `<div class="m-warn">The window is ${over.join(' and ')} than the image, so it cannot be filled.</div>` : '');
  }

  /* ---------------------------------------------------------------- loading */
  function load(src, name) {
    const im = new Image();
    im.onload = () => {
      img = im; iw = im.naturalWidth; ih = im.naturalHeight; imName = name;
      $('#m-drop').hidden = true;
      $('#m-iminfo').innerHTML = `<b>${esc(name)}</b><br>${iw} × ${ih} px`;
      $('#m-iminfo').title = name;
      centreWin(); fit(); stats();
    };
    im.onerror = () => toast(`Could not open ${name} as an image`, 'err');
    im.src = src;
  }
  function loadFile(file) {
    if (!file || !/^image\//.test(file.type)) { toast('That is not an image file', 'err'); return; }
    if (objUrl) URL.revokeObjectURL(objUrl);
    objUrl = URL.createObjectURL(file);
    load(objUrl, file.name);
  }

  /* ---------------------------------------------------------------- open / close */
  function openMeasure() {
    prevView = document.body.dataset.view || 'browse';
    setView('measure');
    const haveFrame = !!(typeof cur !== 'undefined' && cur && folder);
    $('#m-frame').hidden = !haveFrame;
    if (haveFrame) $('#m-frame').title = `Measure ${cur}`;
    $('#m-w').value = win.w; $('#m-h').value = win.h;
    requestAnimationFrame(() => { img ? fit() : draw(); stats(); });
  }
  $('#open-measure').onclick = openMeasure;
  $('#m-back').onclick = () => setView(prevView === 'measure' ? 'browse' : prevView);
  $('#m-file').onchange = e => { loadFile(e.target.files[0]); e.target.value = ''; };
  $('#m-frame').onclick = () => {
    if (!cur || !folder) return;
    load(`/api/image?folder=${encodeURIComponent(folder)}&name=${encodeURIComponent(cur)}`, cur);
  };
  stage.addEventListener('dragover', e => { e.preventDefault(); stage.classList.add('over'); });
  stage.addEventListener('dragleave', () => stage.classList.remove('over'));
  stage.addEventListener('drop', e => {
    e.preventDefault(); stage.classList.remove('over');
    loadFile(e.dataTransfer.files[0]);
  });

  $('#m-preset').onchange = e => {
    if (e.target.value === 'custom') { $('#m-w').focus(); return; }
    const [w, h] = e.target.value.split('x').map(Number);
    setWinSize(w, h);
  };
  for (const id of ['#m-w', '#m-h']) $(id).addEventListener('input', () => {
    const w = +$('#m-w').value, h = +$('#m-h').value;
    if (w > 0 && h > 0) setWinSize(w, h);
  });
  $('#m-center').onclick = () => { if (img) { centreWin(); draw(); stats(); } };
  $('#m-swap').onclick = () => setWinSize(win.h, win.w);

  /* ---------------------------------------------------------------- pointer */
  const inWin = (ix, iy) => ix >= win.x && ix <= win.x + win.w && iy >= win.y && iy <= win.y + win.h;
  function local(e) { const r = cv.getBoundingClientRect(); return [e.clientX - r.left, e.clientY - r.top]; }
  cv.addEventListener('mousedown', e => {
    if (!img || e.button !== 0) return;
    const [sx, sy] = local(e), [ix, iy] = toImg(sx, sy);
    drag = inWin(ix, iy) ? {mode: 'win', dx: ix - win.x, dy: iy - win.y}
                         : {mode: 'pan', sx, sy, vx: vp.x, vy: vp.y};
    cv.style.cursor = drag.mode === 'win' ? 'move' : 'grabbing';
    e.preventDefault();
  });
  window.addEventListener('mousemove', e => {
    if (document.body.dataset.view !== 'measure' || !img) return;
    const [sx, sy] = local(e), [ix, iy] = toImg(sx, sy);
    if (drag && drag.mode === 'win') {
      win.x = Math.round(ix - drag.dx); win.y = Math.round(iy - drag.dy); clampWin(); stats();
    } else if (drag && drag.mode === 'pan') {
      vp.x = drag.vx + sx - drag.sx; vp.y = drag.vy + sy - drag.sy;
    } else {
      cv.style.cursor = inWin(ix, iy) ? 'move' : 'grab';
    }
    const onImg = ix >= 0 && iy >= 0 && ix <= iw && iy <= ih;
    hover = e.target === cv || drag ? {sx, sy} : null;
    const pos = $('#m-pos');
    pos.hidden = !hover || !onImg;
    if (!pos.hidden) pos.textContent = `x ${Math.floor(ix)}   y ${Math.floor(iy)}`;
    draw();
  });
  window.addEventListener('mouseup', () => {
    if (!drag) return;
    drag = null; cv.style.cursor = 'grab';
  });
  cv.addEventListener('mouseleave', () => { if (!drag) { hover = null; $('#m-pos').hidden = true; draw(); } });
  cv.addEventListener('wheel', e => {
    if (!img) return;
    e.preventDefault();
    const [sx, sy] = local(e), [ix, iy] = toImg(sx, sy);
    vp.s = Math.max(0.02, Math.min(40, vp.s * (e.deltaY < 0 ? 1.15 : 1 / 1.15)));
    vp.x = sx - ix * vp.s; vp.y = sy - iy * vp.s;
    draw();
  }, {passive: false});

  document.addEventListener('keydown', e => {
    if (document.body.dataset.view !== 'measure') return;
    if (/INPUT|SELECT|TEXTAREA/.test(e.target.tagName)) return;
    const k = e.key, n = e.shiftKey ? 10 : 1;
    if (k === '0' || k === 'f' || k === 'F') { fit(); return; }
    if (k === 'c' || k === 'C') { $('#m-center').click(); return; }
    if (k === 'Escape') { $('#m-back').click(); return; }
    const d = {ArrowLeft: [-n, 0], ArrowRight: [n, 0], ArrowUp: [0, -n], ArrowDown: [0, n]}[k];
    if (d && img) { e.preventDefault(); win.x += d[0]; win.y += d[1]; clampWin(); draw(); stats(); }
  });

  new ResizeObserver(() => { if (document.body.dataset.view === 'measure') draw(); }).observe(stage);
  stats();
})();
