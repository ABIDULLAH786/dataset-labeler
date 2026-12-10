/*
 * Dataset Labeler - browser side.
 *
 * Three views, switched by setView: browse (pick a folder), gallery (cards, tabs, pages) and
 * annotate (canvas). The gallery exists because scanning a folder one frame at a time tells you
 * nothing about the folder; the annotate view exists because an 8 px target cannot be judged
 * from a card.
 *
 * A box is [x0, y0, x1, y1, cls] in IMAGE pixels. The first four indices are the geometry the
 * canvas code works in; the fifth is the class index, which is what goes in column one of the
 * YOLO label. Conversion to and from the server's object form happens only at the boundary.
 */
const $ = s => document.querySelector(s);
const $$ = s => Array.from(document.querySelectorAll(s));
const cv = $('#cv'), ctx = cv.getContext('2d');
const lp = $('#lp'), lctx = lp.getContext('2d');

let base = null, root = null;
let browsePath = null, browseSelf = null;
let folder = null, folders = [], frames = [], cur = null;
let status_ = 'all', page = 1, per = 60, query = '';
let counts = {}, pages = 1, selected = new Set();
let total = 0, pagePer = 60;                     // frames in the whole filtered list, page size
let wasF = '', wasCounts = {};
// The gallery can show one folder, or every folder under a path at once ("" = the whole root).
// group is that path, or null for one folder; groupFolders lists the folders it gathered.
let group = null, groupFolders = null;                   // Deleted tab: "was annotated" etc. filter
let pendingCopy = null;                          // copied labels awaiting Keep/Undo: {from, refs, before, wasDirty, n, dup}
let curNeighbours = {prev: null, next: null};    // the open frame's neighbours in name order
let classes = [], activeClass = 0, classHi = 0;

let img = new Image(), iw = 0, ih = 0;
let viewport = {x: 0, y: 0, s: 1};
let boxes = [], sel = -1, cands = [], candHi = -1;
let draw_ = null, pan = null, grab = null, space = false;
let enhance = 0, dirty = false, busy = false;   // 0 off, 1 CLAHE, 2 high pass
let gridMode = localStorage.getItem('dl-view') || 'grid';
let bright = 0;
let loupeOn = localStorage.getItem('dl-loupe') !== 'off';
// Magnifier strength. 100% is the full 8x; 75/50/25% are 6x/4x/2x, wider and less enlarged.
const LOUPE_MAX = 8, LOUPE_STEPS = [25, 50, 75, 100];
let loupePct = (() => {
  try { const v = +localStorage.getItem('dl-loupe-pct'); return LOUPE_STEPS.includes(v) ? v : 100; }
  catch { return 100; }
})();
// Undo stack of whole box-lists. A frame holds a handful of boxes, so snapshotting the lot is
// simpler and less error-prone than recording deltas, and the memory is nothing.
let past = [], future = [];

const HANDLES = ['nw', 'n', 'ne', 'e', 'se', 's', 'sw', 'w'];
const HS = 7;                                   // handle hit size, screen px
const DRAG_MIN = 5;                             // px of drag before a box is created at all
const STATUSES = [['all', 'All'], ['unassigned', 'Unassigned'], ['annotated', 'Annotated'],
                  ['null', 'Null'], ['rejected', 'Rejected'], ['deleted', 'Deleted']];
// shown as words in the list view, where there is room to say what the dot means
const STATUS_LABEL = {unassigned: 'Unassigned', annotated: 'Annotated', null: 'Null',
                      rejected: 'Rejected', deleted: 'Deleted'};
const WAS = [['', 'any state'], ['annotated', 'annotated'], ['unassigned', 'unassigned'],
             ['null', 'null'], ['rejected', 'rejected']];
// must match PALETTE in server.py, so a class is the same colour on a card and on the canvas
const PALETTE = ['#f5c518', '#2fb673', '#3c90e0', '#9b5fd0', '#e0614f', '#17a8a0', '#e0699f',
                 '#6b7fa8', '#c08a3e', '#7cb342'];

/* ---------------------------------------------------------------- plumbing */
function toast(msg, kind) {
  // the same message already on screen is not shown again - a key pressed ten times against
  // a failing server used to stack ten identical errors down the side of the page
  for (const t of $('#toasts').children) if (t.textContent === msg) return;
  const el = document.createElement('div');
  el.className = 'toast' + (kind ? ' ' + kind : '');
  el.textContent = msg;
  $('#toasts').appendChild(el);
  setTimeout(() => el.remove(), 3600);
}

async function api(path, opts) {
  const r = await fetch(path, opts);
  if (!r.ok) {
    const detail = (await r.json().catch(() => ({}))).detail;
    // A 404 on an endpoint itself (not "no such frame") means the page is newer than the
    // server: the browser reloads the script, but Python keeps running the old server.py.
    if (r.status === 404 && (!detail || detail === 'Not Found'))
      throw new Error('the server is running older code than this page - ' +
                      'stop labeller (Ctrl+C), start it again, then reload');
    throw new Error(detail || r.statusText);
  }
  return r.json();
}

const post = (path, body) => api(path, {
  method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify(body)});

function confirmDialog({title, body, okLabel = 'Delete', danger = true}) {
  return new Promise(resolve => {
    $('#mt').textContent = title;
    $('#mb').innerHTML = body;
    const ok = $('#mok');
    ok.textContent = okLabel;
    ok.className = 'btn ' + (danger ? 'destroy' : 'pri');
    $('#veil').classList.add('on');
    const done = v => {
      $('#veil').classList.remove('on');
      ok.onclick = null; $('#mcancel').onclick = null;
      document.removeEventListener('keydown', key, true);
      resolve(v);
    };
    const key = e => {
      if (e.key === 'Escape') { e.stopPropagation(); done(false); }
      if (e.key === 'Enter') { e.stopPropagation(); done(true); }
    };
    ok.onclick = () => done(true);
    $('#mcancel').onclick = () => done(false);
    document.addEventListener('keydown', key, true);
    ok.focus();
  });
}

function setView(v) {
  const prev = document.body.dataset.view;
  $$('.view').forEach(s => s.classList.remove('on'));
  $('#view-' + v).classList.add('on');
  document.body.dataset.view = v;
  if (v === 'annotate') requestAnimationFrame(() => { fitView(); render(); });
  // Switching between gallery and annotate is a new history entry, so Back returns to it.
  if (v === 'gallery' || v === 'annotate')
    syncUrl(prev !== v && (prev === 'gallery' || prev === 'annotate'));
}

/* ---------------------------------------------------------------- address bar
 * The URL carries where you are - view, folder, tab, page, open frame - so a reload (even a
 * hard one) comes back to the same frame instead of the gallery:
 *   #annotate?folder=1_fires&status=all&page=2&per=60&frame=f4_b1_00126.jpg          */
let restoring = false;
function syncUrl(push) {
  if (!folder) return;
  const view = document.body.dataset.view === 'annotate' ? 'annotate' : 'gallery';
  const p = new URLSearchParams({folder, status: status_, page, per});
  if (query) p.set('q', query);
  if (group !== null && view === 'gallery') p.set('group', group);
  if (wasF && status_ === 'deleted') p.set('was', wasF);
  // gallery filters, so a reload or a shared link keeps them:
  //   cls=1,2  only=0 (frames may also hold unticked classes)  match=all  size=lt20 | custom
  //   cop=lt|ge  cw=30  ch=20 (custom W x H)
  if (fcls !== '') {
    p.set('cls', fcls);
    if (!fclsOnly) p.set('only', '0');
    if (fclsAll && fcls.includes(',')) p.set('match', 'all');
  }
  if (fsize) {
    p.set('size', fsize);
    if (fsize === 'custom') {
      p.set('cop', fcop);
      if (num(fw)) p.set('cw', num(fw));
      if (num(fh)) p.set('ch', num(fh));
    }
  }
  if (view === 'annotate' && cur) p.set('frame', cur);
  const url = `#${view}?${p}`;
  if (location.hash === url) return;
  history[push && !restoring ? 'pushState' : 'replaceState'](null, '', url);
}

async function restoreFromUrl() {
  const [view, qs] = location.hash.slice(1).split('?');
  const u = new URLSearchParams(qs || '');
  restoring = true;
  try {
    if (dirty && cur) await save(true);
    const want = folders.find(f => f.name === u.get('folder'));
    folder = want ? want.name : folders[0].name;
    group = view === 'gallery' && u.has('group') ? u.get('group') : null;
    status_ = STATUSES.some(s => s[0] === u.get('status')) ? u.get('status') : 'all';
    per = +u.get('per') || per;
    page = +u.get('page') || 1;
    query = u.get('q') || '';
    wasF = WAS.some(w => w[0] === u.get('was')) ? u.get('was') : '';
    readFiltersFromUrl(u);
    $('#search').value = query;
    $('#per').value = String(per);
    selected.clear();
    renderFolders();
    await loadFrames();
    if (view === 'annotate' && frames.length) {
      const f = frames.find(x => x.name === u.get('frame')) || frames[0];
      await openFrame(f.name, true);
    } else {
      setView('gallery');
    }
  } finally { restoring = false; }
}
function readFiltersFromUrl(u) {
  const ids = (u.get('cls') || '').split(',').filter(x => /^\d+$/.test(x));
  fcls = [...new Set(ids.map(Number))].sort((a, b) => a - b).join(',');
  fclsOnly = u.get('only') !== '0';
  fclsAll = u.get('match') === 'all';
  fclsNone = false;
  const sz = u.get('size') || '';
  fsize = sz === 'custom' || SIZE_BANDS[sz] ? sz : '';
  fcop = u.get('cop') === 'ge' ? 'ge' : 'lt';
  fw = u.get('cw') || ''; fh = u.get('ch') || '';
  $('#fsize').value = fsize; $('#fcop').value = fcop; $('#fw').value = fw; $('#fh').value = fh;
  fillClassFilter(); syncFilterBar();
}
window.addEventListener('popstate', () => { if (folders.length) restoreFromUrl(); });

const esc = s => String(s).replace(/[&<>"]/g, c =>
  ({'&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;'}[c]));

/* ---------------------------------------------------------------- browse */
async function openBrowse(path) {
  let r;
  try {
    r = await api('/api/browse?path=' + encodeURIComponent(path || ''));
  } catch (e) {
    // Browsing is bounded by the base so a stray URL cannot walk the disk. A path chosen from
    // the desktop dialog, or typed in, is deliberate - move the base to it and try again.
    const w = await post('/api/base', {path});
    base = w.base;
    r = await api('/api/browse?path=' + encodeURIComponent(path));
  }
  browsePath = r.path; browseSelf = r.self;
  setView('browse');

  const parts = r.path.split('/').filter(Boolean);
  let acc = '';
  const crumbs = [`<a data-p="/">/</a>`].concat(parts.map(p => {
    acc += '/' + p;
    return `<a data-p="${esc(acc)}">${esc(p)}</a>`;
  }));
  $('#crumbs').innerHTML = crumbs.join('<i>›</i>');
  $('#crumbs').querySelectorAll('a').forEach(a =>
    a.onclick = () => openBrowse(a.dataset.p));

  const up = r.parent ? `<div class="dir up" data-p="${esc(r.parent)}">
      <div class="dn">↑ up one level</div></div>` : '';
  $('#dirlist').innerHTML = up + (r.dirs.length ? r.dirs.map(d => {
    if (d.role)                                   // part of this folder's layout, not a target
      return `<div class="dir part"><div class="dn">${esc(d.name)}</div>
                <div class="dt"><span class="tag dimtag">${esc(d.role)}</span></div></div>`;
    const badge = d.layout
      ? `<span class="tag ok">${d.images} images</span>
         <span class="tag">${d.labelled} labelled</span>
         <span class="tag dimtag">${esc(d.layout)}</span>`
      : (d.deep_images ? `<span class="tag dimtag">${d.deep_images} images deeper in</span>`
                       : `<span class="tag dimtag">no images</span>`);
    return `<div class="dir${d.layout ? ' has' : ''}" data-p="${esc(d.path)}">
              <div class="dn">${esc(d.name)}</div><div class="dt">${badge}</div></div>`;
  }).join('') : '<div class="empty">Nothing in here.</div>');

  $('#dirlist').querySelectorAll('.dir[data-p]').forEach(el =>
    el.onclick = () => openBrowse(el.dataset.p));

  const s = r.self;
  $('#selfinfo').textContent = s.layout
    ? `${r.path} — ${s.images} images, ${s.labelled} already labelled, ${s.layout} layout`
    : `${r.path} — no images directly here, but subfolders may hold them`;
  $('#usehere').textContent = s.layout ? 'Use this folder' : 'Use this folder anyway';
}

$('#usehere').onclick = async () => {
  const r = await post('/api/root', {path: browsePath});
  root = r.root; folders = r.folders;
  $('#rootpath').textContent = root;
  await loadClasses();
  if (!folders.length) {
    toast('No images found under that folder', 'err');
    return;
  }
  await selectFolder(folders[0].name);
};

$('#pick').onclick = () => openBrowse(root || base);

$('#osdialog').onclick = async () => {
  $('#osdialog').disabled = true;
  $('#osdialog').textContent = 'Dialog open…';
  try {
    const r = await post('/api/pick', {});
    if (r.path) await openBrowse(r.path);
  } catch (e) {
    toast(e.message, 'err');
  } finally {
    $('#osdialog').disabled = false;
    $('#osdialog').textContent = 'Browse…';
  }
};

$('#pathbox').addEventListener('keydown', async e => {
  if (e.key !== 'Enter') return;
  const p = $('#pathbox').value.trim();
  if (!p) return;
  try { await openBrowse(p); $('#pathbox').value = ''; }
  catch (err) { toast(err.message, 'err'); }
});

/* ---------------------------------------------------------------- classes */
/* The class new boxes are drawn in is remembered per folder. It used to start at class 0 on
 * every load, so after a reload a run of birds was quietly saved as "drone" until someone
 * noticed. */
const classKey = () => 'dl-class:' + (root || '');
function savedClass() {
  try { const v = localStorage.getItem(classKey()); return v === null ? null : +v; } catch { return null; }
}
async function loadClasses() {
  const r = await api('/api/classes');
  classes = r.classes;
  const kept = savedClass();
  if (kept !== null && kept >= 0 && kept < classes.length) activeClass = kept;
  if (activeClass >= classes.length) activeClass = 0;
  classHi = activeClass;
  renderClassBar();
  renderClassList();
}

/* ---- recent classes: the last few picked, per folder, shown first wherever a class is chosen */
const recentKey = () => 'dl-recent:' + (root || '');
function recentClasses() {
  try { return (JSON.parse(localStorage.getItem(recentKey()) || '[]')).filter(i => i < classes.length); }
  catch { return []; }
}
function pushRecent(id) {
  const r = [id, ...recentClasses().filter(x => x !== id)].slice(0, 5);
  try { localStorage.setItem(recentKey(), JSON.stringify(r)); } catch {}
}

/* The classes to show for a search, as [{section, ids}]. With a handful of classes there is one
 * plain list in class order; with many, recent ones come first so the usual pick is near the
 * top, and typing narrows the whole list by name. */
const MANY = 5;                                  // up to 5 classes: a plain list; from 6, search + recent
function classSections(q) {
  q = (q || '').trim().toLowerCase();
  if (q) {
    const hit = classes.filter(c => c.name.toLowerCase().includes(q))
      .sort((a, b) => a.name.toLowerCase().indexOf(q) - b.name.toLowerCase().indexOf(q) || a.id - b.id);
    return [{section: `${hit.length} match${hit.length === 1 ? '' : 'es'}`, ids: hit.map(c => c.id)}];
  }
  if (classes.length <= MANY) return [{section: '', ids: classes.map(c => c.id)}];
  const rec = recentClasses();
  return [...(rec.length ? [{section: 'Recent', ids: rec}] : []),
          {section: `All ${classes.length} classes`, ids: classes.map(c => c.id)}];
}
const keyHint = id => id < 8 ? String(id + 2) : '';

/* Header: one class picker beside "Classes", however many classes there are. It shows the class
 * new boxes get, and opens a searchable list (also on the C key while annotating). */
function renderClassBar() {
  if (!classes.length) {
    $('#classbar').innerHTML =
      `<button class="chip need" id="firstclass">No classes yet - create one</button>`;
    $('#firstclass').onclick = () => {
      setView(document.body.dataset.view);
      $('#classfilter') && $('#classfilter').focus();
      $('#editclasses').click();
    };
    renderDrawAs();
    return;
  }
  const c = classes[activeClass] || classes[0];
  if (!$('#cp-btn')) {
    $('#classbar').innerHTML = `
      <div class="classpick">
        <button id="cp-btn" class="cpbtn" aria-haspopup="listbox" aria-expanded="false"
                title="Class for new boxes - click or press C to change"><i></i><span></span>
          <svg class="caret" viewBox="0 0 24 24" aria-hidden="true"><path d="M6 9l6 6 6-6"/></svg></button>
        <div id="cp-pop" class="cppop" hidden>
          <input id="cp-q" class="inp" placeholder="Search classes…" autocomplete="off" spellcheck="false">
          <div id="cp-list" role="listbox" aria-label="Classes" tabindex="0"></div>
          <div class="cpfoot"><span>↑↓ move · Enter pick · Esc close</span>
            <button id="cp-manage" type="button">Manage…</button></div>
        </div>
      </div>`;
    $('#cp-btn').onclick = () => $('#cp-pop').hidden ? openClassPick() : closeClassPick();
    $('#cp-q').oninput = () => { cpHi = 0; renderClassPick(); };
    $('#cp-q').onkeydown = classPickKeys;
    $('#cp-list').onkeydown = classPickKeys;
    $('#cp-manage').onclick = () => { closeClassPick(); $('#editclasses').click(); };
    document.addEventListener('mousedown', e => {
      if (!e.target.closest('.classpick')) closeClassPick();
    }, true);
  }
  const btn = $('#cp-btn');
  btn.style.setProperty('--c', c.color);
  btn.querySelector('span').textContent = c.name;
  if (!$('#cp-pop').hidden) renderClassPick();
  renderDrawAs();
}

let cpHi = 0;                                   // highlighted row in the open picker
function pickIds() { return [...new Set(classSections($('#cp-q').value).flatMap(s => s.ids))]; }
function renderClassPick() {
  const ids = pickIds();
  cpHi = Math.max(0, Math.min(cpHi, ids.length - 1));
  let n = 0;
  $('#cp-list').innerHTML = classSections($('#cp-q').value).map(sec =>
    (sec.section ? `<div class="cpsec">${esc(sec.section)}</div>` : '') +
    sec.ids.map(id => {
      const c = classes[id], k = keyHint(id), mine = n++;
      return `<div class="cprow${id === activeClass ? ' cur' : ''}${ids[cpHi] === id && mine === firstIndex(id) ? ' hi' : ''}"
                   role="option" aria-selected="${id === activeClass}" data-c="${id}">
                <i style="--c:${c.color}"></i><span>${esc(c.name)}</span>${k ? `<kbd>${k}</kbd>` : ''}</div>`;
    }).join('')).join('') || '<div class="cpnone">No class matches</div>';
  $('#cp-list').querySelectorAll('.cprow').forEach(r => r.onclick = () => {
    setActiveClass(+r.dataset.c); closeClassPick();
  });
  const hi = $('#cp-list .cprow.hi');
  if (hi) hi.scrollIntoView({block: 'nearest'});
}
// a class can appear twice (Recent and All); only its first row is highlighted
function firstIndex(id) {
  let n = 0;
  for (const sec of classSections($('#cp-q').value)) for (const x of sec.ids) { if (x === id) return n; n++; }
  return -1;
}
function openClassPick() {
  if (!classes.length || !$('#cp-pop')) return;
  closeBoxMenu();
  $('#cp-pop').hidden = false;
  $('#cp-btn').setAttribute('aria-expanded', 'true');
  $('#cp-q').value = '';
  $('#cp-q').classList.toggle('hidden', classes.length <= MANY);
  cpHi = Math.max(0, pickIds().indexOf(activeClass));
  renderClassPick();
  (classes.length > MANY ? $('#cp-q') : $('#cp-list')).focus();
}
function closeClassPick() {
  const pop = $('#cp-pop');
  if (!pop || pop.hidden) return;
  // focus left inside the hidden list would swallow every shortcut after it: give it back
  const hadFocus = pop.contains(document.activeElement);
  pop.hidden = true;
  $('#cp-btn').setAttribute('aria-expanded', 'false');
  if (hadFocus) $('#cp-btn').focus({preventScroll: true});
}
function classPickKeys(e) {
  e.stopPropagation();                           // keys belong to the picker while it is open
  const ids = pickIds();
  if (e.key === 'ArrowDown' || e.key === 'ArrowUp') {
    e.preventDefault(); e.stopPropagation();
    cpHi = (cpHi + (e.key === 'ArrowDown' ? 1 : -1) + ids.length) % Math.max(1, ids.length);
    renderClassPick();
  } else if (e.key === 'Enter') {
    e.preventDefault(); e.stopPropagation();
    if (ids.length) { setActiveClass(ids[cpHi]); closeClassPick(); }
  } else if (e.key === 'Escape') {
    e.preventDefault(); e.stopPropagation(); closeClassPick();
  }
}

// Always on screen, on the canvas toolbar: the class the next box will get.
function renderDrawAs() {
  const el = $('#drawas');
  if (!el) return;
  const c = classes[activeClass];
  el.classList.toggle('hidden', !c);
  if (!c) return;
  el.style.setProperty('--c', c.color);
  el.querySelector('span').textContent = c.name;
}

// `how` is 'key' when a shortcut did it: a change you did not look at is announced.
function setActiveClass(id, how) {
  const was = activeClass;
  activeClass = id; classHi = id;
  try { localStorage.setItem(classKey(), String(id)); } catch {}
  pushRecent(id);
  renderClassBar(); renderClassList();
  let boxChanged = false;
  if (sel >= 0 && boxes[sel][4] !== id) {
    remember(); boxes[sel][4] = id; dirty = true; renderBoxes(); render();
    boxChanged = true;
  }
  if (how === 'key' && (was !== id || boxChanged))
    toast(boxChanged ? `Selected box is now ${nameOf(id)} — new boxes too` : `New boxes: ${nameOf(id)}`);
  if (was !== id) {
    const el = $('#drawas');
    if (el) { el.classList.remove('flash'); void el.offsetWidth; el.classList.add('flash'); }
  }
}

function renderClassList() {
  const q = ($('#classfilter').value || '').toLowerCase();
  const hits = classes.filter(c => c.name.toLowerCase().includes(q));
  const mk = c => `<div class="cl${c.id === classHi ? ' hi' : ''}${c.id === activeClass ? ' act' : ''}"
       data-c="${c.id}" style="--c:${c.color}" title="class ${c.id}${c.id < 8 ? ` · key ${c.id + 2}` : ''}"><i></i>${esc(c.name)}</div>`;
  let html = hits.map(mk).join('');
  if (q && !classes.some(c => c.name.toLowerCase() === q))
    html += `<div class="cl create" data-new="1">+ create class “${esc($('#classfilter').value)}”</div>`;
  if (!classes.length && !q)
    html = '<div class="empty">No classes yet. Type a name above and press Enter.</div>';
  $('#classlist').innerHTML = html || '<div class="empty">No class matches.</div>';
  $('#classlist').querySelectorAll('.cl').forEach(el => el.onclick = () => {
    if (el.dataset.new) addClass($('#classfilter').value);
    else setActiveClass(+el.dataset.c);
  });
}

async function addClass(name) {
  name = (name || '').trim();
  if (!name) return;
  if (classes.some(c => c.name.toLowerCase() === name.toLowerCase())) {
    toast(`“${name}” already exists`, 'err');
    return;
  }
  // The endpoint takes {id, name}: the id is the index the class HELD BEFORE, and null means
  // new. Sending bare strings, as this used to, is rejected outright - which is why clicking
  // "create class" appeared to do nothing at all.
  const payload = classes.map(c => ({id: c.id, name: c.name})).concat([{id: null, name}]);
  try {
    const r = await post('/api/classes', {classes: payload, apply_to_labels: false});
    classes = r.classes;
    $('#classfilter').value = '';
    setActiveClass(classes.length - 1);
    renderClassBar();
    toast(`Class “${name}” created as index ${classes.length - 1}`, 'ok');
  } catch (e) { toast('Could not create the class: ' + e.message, 'err'); }
}

$('#classfilter').addEventListener('input', renderClassList);
$('#classfilter').addEventListener('keydown', e => {
  const hits = classes.filter(c =>
    c.name.toLowerCase().includes(($('#classfilter').value || '').toLowerCase()));
  if (e.key === 'Enter') {
    e.preventDefault();
    if (hits.length) setActiveClass(hits.some(c => c.id === classHi) ? classHi : hits[0].id);
    else addClass($('#classfilter').value);
  } else if (e.key === 'ArrowDown' || e.key === 'ArrowUp') {
    e.preventDefault();
    if (!hits.length) return;
    let i = hits.findIndex(c => c.id === classHi);
    i = (i + (e.key === 'ArrowDown' ? 1 : -1) + hits.length) % hits.length;
    classHi = hits[i].id;
    renderClassList();
  }
  e.stopPropagation();
});

/* ---------------------------------------------------------------- class manager
 * Each row remembers the index its class HELD WHEN THE DIALOG OPENED. That is the whole trick:
 * with it, a renamed row and a deleted-then-added row are distinguishable, so the server can
 * rewrite labels exactly instead of guessing from names. */
let draft = [], usage = {};

function renderDraft() {
  $('#clsrows').innerHTML = draft.map((c, i) => `
    <div class="clsrow" data-i="${i}">
      <i style="--c:${PALETTE[i % PALETTE.length]}"></i>
      <b class="ix">${i}</b>
      <input class="inp nm" value="${esc(c.name)}" placeholder="class name">
      <span class="use">${c.id === null ? 'new'
        : (usage[c.id] ? usage[c.id] + ' boxes' : 'unused')}</span>
      <button class="mv" data-d="-1" title="Move up" ${i === 0 ? 'disabled' : ''}>↑</button>
      <button class="mv" data-d="1" title="Move down" ${i === draft.length - 1 ? 'disabled' : ''}>↓</button>
      <button class="x" title="Delete this class">×</button>
    </div>`).join('');

  $('#clsrows').querySelectorAll('.clsrow').forEach(row => {
    const i = +row.dataset.i;
    row.querySelector('.nm').oninput = e => { draft[i].name = e.target.value; previewImpact(); };
    row.querySelectorAll('.mv').forEach(b => b.onclick = () => {
      const j = i + (+b.dataset.d);
      if (j < 0 || j >= draft.length) return;
      [draft[i], draft[j]] = [draft[j], draft[i]];
      renderDraft(); previewImpact();
    });
    row.querySelector('.x').onclick = () => {
      if (draft.length === 1) { toast('At least one class is needed', 'err'); return; }
      draft.splice(i, 1); renderDraft(); previewImpact();
    };
  });
  previewImpact();
}

function previewImpact() {
  const moved = [], dropped = [];
  draft.forEach((c, i) => { if (c.id !== null && c.id !== i) moved.push(c.name); });
  classes.forEach(c => { if (!draft.some(d => d.id === c.id)) dropped.push(c); });
  const movedBoxes = draft.reduce((n, c, i) =>
    n + (c.id !== null && c.id !== i ? (usage[c.id] || 0) : 0), 0);
  const lostBoxes = dropped.reduce((n, c) => n + (usage[c.id] || 0), 0);

  const bits = [];
  if (movedBoxes) bits.push(`${movedBoxes} box(es) renumbered`);
  if (lostBoxes) bits.push(`${lostBoxes} box(es) deleted`);
  $('#clsimpact').textContent = bits.length ? '— ' + bits.join(', ') : '— nothing to rewrite';

  const w = $('#clswarn');
  if (!moved.length && !dropped.length) { w.classList.add('hidden'); return; }
  w.classList.remove('hidden');
  const apply = $('#clsapply').checked;
  w.innerHTML = apply
    ? `Labels will be rewritten: ${bits.join(', ') || 'no boxes affected'}.` +
      (lostBoxes ? ` Boxes of a deleted class are removed — that cannot be undone.` : '')
    : `Labels will be left alone, so ${movedBoxes + lostBoxes} box(es) will point at the wrong
       class. Tick the box above unless you know you want that.`;
}

$('#clsadd').onclick = () => { draft.push({id: null, name: ''}); renderDraft(); };
$('#clsapply').onchange = previewImpact;
$('#clscancel').onclick = () => $('#clsveil').classList.remove('on');

$('#editclasses').onclick = async () => {
  if (!root) { toast('Pick a folder first', 'err'); return; }
  draft = classes.length ? classes.map(c => ({id: c.id, name: c.name}))
                         : [{id: null, name: ''}];
  usage = {};
  $('#clsveil').classList.add('on');
  renderDraft();
  try {
    const u = await api('/api/class-usage');
    usage = u.usage; renderDraft();
  } catch (e) { /* counts are a nicety; the dialog works without them */ }
};

$('#clssave').onclick = async () => {
  const payload = draft.map(c => ({id: c.id, name: c.name}))
                       .filter(c => c.name.trim());
  if (!payload.length) { toast('At least one class is needed', 'err'); return; }
  try {
    const r = await post('/api/classes',
                         {classes: payload, apply_to_labels: $('#clsapply').checked});
    classes = r.classes;
    if (activeClass >= classes.length) activeClass = 0;
    renderClassBar(); renderClassList();
    $('#clsveil').classList.remove('on');
    const a = r.applied || {};
    if (a.files) toast(`Classes saved — ${a.moved} box(es) renumbered, ` +
                       `${a.dropped} removed, across ${a.files} file(s)`, 'ok');
    else toast(r.warning || 'Classes saved', r.warning ? 'err' : 'ok');
    if (folder) { await refreshFolderCounts(); await loadFrames(); }
    if (cur && document.body.dataset.view === 'annotate') openFrame(cur, true);
  } catch (e) { toast(e.message, 'err'); }
};

/* ---------------------------------------------------------------- folders */
/* The folder pane is a tree with three levels of sections:
 *
 *     dataset  ▸  train  ▸  yt-frames  ▸  f1_folding_quad/1
 *
 * The first three levels open and close; under the third, every image folder is listed flat,
 * named by the rest of its path ("f1_folding_quad/1"), so the pane never indents past
 * readability. "images" is dropped from names - it is where frames sit, not a level of meaning.
 * Every section can be opened and closed on its own; that choice is remembered per browser. */
const MAX_DEPTH = 4;                             // 3 levels of sections + the folder row
const openGroups = (() => {                      // {section key: true|false}, only what was toggled
  try { return JSON.parse(localStorage.getItem('dl-groups') || '{}'); } catch { return {}; }
})();
const saveGroups = () => { try { localStorage.setItem('dl-groups', JSON.stringify(openGroups)); } catch {} };
const shownParts = name => name.split('/').filter(p => p !== 'images');
// "train/images/bird" reads as "train/bird"
const leafName = rel => shownParts(rel).join('/');
const inSection = (key, name) => name !== '.' && (shownParts(name).join('/') + '/').startsWith(key + '/');
// a section starts open only if it holds the folder being worked in; a click remembers otherwise
const isOpen = key => key in openGroups ? openGroups[key] : !!folder && inSection(key, folder);

function folderTree() {
  const root = {key: '', kids: [], items: []};
  for (const f of folders) {
    if (f.name === '.') { root.items.push({f, label: '(this folder)'}); continue; }
    const parts = shownParts(f.name);
    const secs = parts.slice(0, Math.min(parts.length - 1, MAX_DEPTH - 1));
    let node = root;
    for (const p of secs) {
      const key = node.key ? `${node.key}/${p}` : p;
      let k = node.kids.find(x => x.key === key);
      if (!k) { k = {key, name: p, kids: [], items: []}; node.kids.push(k); }
      node = k;
    }
    node.items.push({f, label: parts.slice(secs.length).join('/')});
  }
  // A folder that holds frames itself AND has folders under it goes inside its own section,
  // as "(this folder)", instead of appearing twice side by side.
  (function fold(n) {
    for (const k of n.kids) {
      const i = n.items.findIndex(it => it.label === k.name);
      if (i >= 0) k.items.unshift({...n.items.splice(i, 1)[0], label: '(this folder)'});
      fold(k);
    }
  })(root);
  return root;
}

const allIn = n => n.items.map(it => it.f).concat(...n.kids.map(allIn));
const allKeys = n => n.kids.flatMap(k => [k.key, ...allKeys(k)]);

const countsLine = fs => {
  const sum = k => fs.reduce((a, f) => a + (f[k] || 0), 0);
  return `${sum('count')} images · ${sum('annotated')} annotated · ${sum('unassigned')} unassigned${
    sum('deleted') ? ` · <span class="fdel">${sum('deleted')} deleted</span>` : ''}`;
};

// 42110 -> "42.1k": frame counts get large, folder counts do not
const compact = n => n >= 10000 ? `${(n / 1000).toFixed(n >= 100000 ? 0 : 1)}k` : n.toLocaleString();
const ICON = id => `<svg class="ic" viewBox="0 0 24 24" aria-hidden="true"><use href="#${id}"/></svg>`;
// the real path every folder of a section shares, which is what the server gathers by
function realPrefix(fs) {
  const parts = fs.map(f => f.name.split('/'));
  const out = [];
  for (let i = 0; parts.every(p => i < p.length) && parts.every(p => p[i] === parts[0][i]); i++) out.push(parts[0][i]);
  return out.join('/');
}
const viewingGroup = pre => group !== null && group === pre;

function folderRow(f, label, depth) {
  return `<div class="fo${f.name === folder && group === null ? ' on' : ''}" data-n="${esc(f.name)}" style="--d:${depth}"
            title="${esc(f.name)} — ${esc(f.layout || '')}">
            <span class="fon">${esc(label)}</span>
            <small>${countsLine([f])}</small>
          </div>`;
}

function sectionHtml(n, depth) {
  const fs = allIn(n);
  const open = isOpen(n.key);
  const pre = realPrefix(fs);
  // on the way to the folder being worked in - or, in a combined view, the section shown
  const here = group === null ? fs.some(f => f.name === folder)
    : group !== '' && (pre === group || group.startsWith(pre + '/'));
  const frames_ = fs.reduce((a, f) => a + (f.count || 0), 0);
  // closed, the section still names the open folder, so "where am I" never needs a click
  const rest = here && !open && group === null
    ? (folder === n.key ? '(this folder)' : shownParts(folder).slice(n.key.split('/').length).join('/') || '(this folder)')
    : '';
  const nFolders = fs.length;
  return `<div class="fg${open ? ' open' : ''}${here ? ' here' : ''}${viewingGroup(pre) ? ' viewing' : ''}" data-g="${esc(n.key)}" data-pre="${esc(pre)}" style="--d:${depth}">
      <div class="fgh" title="${esc(n.key)}${here ? ' — you are working in here' : ''}"
           aria-expanded="${open}" role="button" tabindex="0">
        <svg class="chev" viewBox="0 0 24 24" aria-hidden="true"><path d="M9 6l6 6-6 6"/></svg>
        <span class="fgn">${esc(n.name)}</span>
        <span class="fgcounts">
          <span class="fgc" title="${nFolders} image folder${nFolders === 1 ? '' : 's'}">${ICON('i-folder')}${nFolders}</span>
          <span class="fgf" title="${frames_.toLocaleString()} frames">${ICON('i-images')}${compact(frames_)}</span>
          <button class="fgall" type="button" title="Show all ${frames_.toLocaleString()} frames in ${esc(n.name)} in the gallery"
                  aria-label="Show all frames in ${esc(n.name)}">${ICON('i-grid')}</button>
        </span>
        ${rest ? `<span class="fgcur" title="The folder open in the gallery">${esc(rest)}</span>` : ''}
        <small>${countsLine(fs)}</small>
      </div>
      <div class="fgb">${nodeHtml(n, depth + 1)}</div>
    </div>`;
}

function nodeHtml(n, depth) {
  return n.items.map(it => folderRow(it.f, it.label, depth)).join('') +
         n.kids.map(k => sectionHtml(k, depth)).join('');
}

function renderFolders() {
  const tree = folderTree();
  const keys = allKeys(tree);
  const nTop = tree.kids.length;
  $('#folder-n').textContent = folders.length ? (nTop ? `${nTop} · ${folders.length}` : folders.length) : '';
  $('#folder-n').title = nTop ? `${nTop} dataset(s), ${folders.length} image folders` : '';
  $('#fo-all').classList.toggle('hidden', !keys.length);
  $('#fo-all').textContent = keys.some(k => !isOpen(k)) ? 'expand all' : 'collapse all';
  const totalFrames = folders.reduce((a, f) => a + (f.count || 0), 0);
  const allRow = folders.length > 1
    ? `<div class="foall-row${viewingGroup('') ? ' on' : ''}" role="button" tabindex="0"
           title="Show all ${totalFrames.toLocaleString()} frames from every folder in the gallery">
         ${ICON('i-images')}<span class="fon">All folders</span>
         <span class="fgcounts"><span class="fgc">${ICON('i-folder')}${folders.length}</span>
           <span class="fgf">${ICON('i-images')}${compact(totalFrames)}</span></span>
       </div>` : '';
  $('#folders').innerHTML = allRow + nodeHtml(tree, 0);
  const ar = $('#folders .foall-row');
  if (ar) {
    ar.onclick = () => showGroup('');
    ar.onkeydown = e => { if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); showGroup(''); } };
  }
  $('#folders').querySelectorAll('.fgall').forEach(b => b.onclick = e => {
    e.stopPropagation();                         // the header itself opens and closes
    showGroup(b.closest('.fg').dataset.pre);
  });
  $('#folders').querySelectorAll('.fo').forEach(d =>
    d.onclick = () => selectFolder(d.dataset.n));
  $('#folders').querySelectorAll('.fgh').forEach(h => {
    h.onclick = () => {
      const g = h.parentElement.dataset.g;
      openGroups[g] = !isOpen(g); saveGroups(); renderFolders();
    };
    h.onkeydown = e => { if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); h.click(); } };
  });
  const on = $('#folders .fo.on');
  if (on) on.scrollIntoView({block: 'nearest'});
}
$('#fo-all').onclick = () => {
  const keys = allKeys(folderTree());
  const open = keys.some(k => !isOpen(k));
  keys.forEach(k => { openGroups[k] = open; });
  saveGroups(); renderFolders();
};

async function selectFolder(name) {
  group = null; groupFolders = null;
  folder = name;
  page = 1; selected.clear();
  renderFolders();
  await loadFrames();
  setView('gallery');
}

/* ---------------------------------------------------------------- gallery */
/* A gallery frame is identified by folder AND name: a combined view mixes folders, and train/
 * and val/ can both hold an img_001.jpg. Selection stores these keys; every batch action is
 * split back into one request per folder. */
const KSEP = '\u0001';
const fkey = f => `${f.folder ?? folder}${KSEP}${f.name}`;
const splitKey = k => { const i = k.indexOf(KSEP); return [k.slice(0, i), k.slice(i + 1)]; };
function byFolder(keys) {
  const m = new Map();
  for (const k of keys) { const [f, n] = splitKey(k); if (!m.has(f)) m.set(f, []); m.get(f).push(n); }
  return m;
}
async function postEach(path, keys, extra = {}) {   // one request per folder, numbers summed
  const sum = {};
  for (const [f, names] of byFolder(keys)) {
    const r = await post(path, {folder: f, names, ...extra});
    for (const k in r) if (typeof r[k] === 'number') sum[k] = (sum[k] || 0) + r[k];
  }
  return sum;
}
const scopeFolders = () => (group !== null && groupFolders ? groupFolders : [folder]);
async function postScope(path, extra) {              // "all deleted" style actions, per folder
  const sum = {};
  for (const f of scopeFolders()) {
    const r = await post(path, {folder: f, ...extra});
    for (const k in r) if (typeof r[k] === 'number') sum[k] = (sum[k] || 0) + r[k];
  }
  return sum;
}
// Open a frame from a combined view: switch to its own folder, on the page that holds it.
async function openInFolder(f, name) {
  group = null; groupFolders = null; folder = f; selected.clear();
  renderFolders();
  await loadFrames({find: name});
  await openFrame(name);
}
const openCard = fr => (group !== null ? openInFolder(fr.folder, fr.name) : openFrame(fr.name));
// Show every frame under a path (a dataset, train/, yt-frames/ ... or "" for everything).
async function showGroup(prefix) {
  if (dirty && cur) await save(true);
  group = prefix; page = 1; selected.clear();
  renderFolders();
  await loadFrames();
  setView('gallery');
}
function renderScope() {
  const el = $('#gscope');
  el.hidden = group === null;
  if (group === null) return;
  const where = group === '' ? 'all folders' : shownParts(group).join(' ▸ ');
  const n = (groupFolders || []).length;
  el.innerHTML = `<svg class="ic" viewBox="0 0 24 24" aria-hidden="true"><use href="#i-images"/></svg>
    <span>Showing every frame in <b>${esc(where)}</b> · ${n} folder${n === 1 ? '' : 's'}.
    Open a frame to label it in its own folder.</span>`;
}
/* Gallery box filters. SIZE_BANDS keeps the UI values and the query in one place so a new
 * band is one line. Both filters are per BOX and applied together, server side. */
let fcls = '', fsize = '', unfiltered = {};   // fcls: ticked class ids, comma-separated; '' = every class
let fclsOnly = true;                             // leave out frames that also hold an unticked class
let fclsAll = false, fclsNone = false;   // fclsNone: 'All' unticked, nothing ticked yet (no filter)                             // several ticked: frame needs all of them, not any
let fcop = 'lt', fw = '', fh = '';               // custom W x H: under / at least, empty = any
const SIZE_BANDS = {lt10: {szlt: 10}, lt20: {szlt: 20}, ge20: {szge: 20}, ge35: {szge: 35}};
function framesUrl(p, find) {
  const band = SIZE_BANDS[fsize] || {};
  return `/api/frames?folder=${encodeURIComponent(group ?? folder)}&status=${status_}` +
         (group !== null ? '&group=1' : '') + (find ? `&find=${encodeURIComponent(find)}` : '') +
         `&page=${p}&per=${per}&q=${encodeURIComponent(query)}` +
         (status_ === 'deleted' && wasF ? `&was=${wasF}` : '') +
         (fcls !== '' ? `&cls=${encodeURIComponent(fcls)}` + (fclsAll && fcls.includes(',') ? '&clsall=1' : '') + (fclsOnly ? '&clsonly=1' : '') : '') +
         (band.szlt ? `&szlt=${band.szlt}` : '') +
         (band.szge ? `&szge=${band.szge}` : '') + customQuery();
}

// Custom W x H: both sides must pass, an empty side is not checked.
const num = v => (+v > 0 ? Math.round(+v) : 0);
function customQuery() {
  if (fsize !== 'custom') return '';
  const w = num(fw), h = num(fh), p = fcop === 'lt' ? 'lt' : 'ge';
  return (w ? `&w${p}=${w}` : '') + (h ? `&h${p}=${h}` : '');
}
const sizeOn = () => fsize !== '' && (fsize !== 'custom' || !!(num(fw) || num(fh)));
function customWords() {
  const w = num(fw), h = num(fh), op = fcop === 'lt' ? 'under' : 'at least';
  if (w && h) return `${op} ${w} × ${h} px`;
  if (w) return `width ${op} ${w} px`;
  if (h) return `height ${op} ${h} px`;
  return '';
}

// What a filter did, in words: "289 of 652 frames · aerial_object · under 20 px".
const SIZE_WORDS = {lt10: 'under 10 px', lt20: 'under 20 px', ge20: '20 px and over', ge35: '35 px and over'};
function syncFilterBar() {
  const on = fcls !== '' || sizeOn();
  $('#fclear').hidden = !(on || fsize !== '');
  $('#fcustom').hidden = fsize !== 'custom';
  const res = $('#fresult');
  res.hidden = !on;
  if (on) {
    const what = [fcls !== '' ? clsWords() : '',
                  fsize === 'custom' ? customWords() : SIZE_WORDS[fsize] || ''].filter(Boolean).join(' · ');
    const of = unfiltered[status_] ?? unfiltered.all ?? 0;
    res.textContent = total ? `${total} of ${of} frames · ${what}` : `No frames match · ${what}`;
    res.classList.toggle('none', !total);
  }
  $('#searchclr').hidden = !$('#search').value;
  $('#fcls').classList.toggle('active', fcls !== '');
  $('#fsize').classList.toggle('active', sizeOn());
}

/* Class filter: a tick list, like a spreadsheet's column filter.
 *   "All classes" ticked  - no class filter (frames without boxes included); every class shows
 *                           ticked, and unticking one filters to the rest.
 *   "All classes" unticked - clears every tick, so one class can be picked; with nothing ticked
 *                           there is no filter yet.
 * Ticking classes one by one is a real filter, even if every one ends up ticked. Several
 * ticked: frames holding ANY of them, or - "all of them" - every one. */
const clsIds = () => fcls === '' ? [] : fcls.split(',').map(Number);
function clsWords() {
  const ids = clsIds(), names = ids.map(nameOf);
  const w = ids.length <= 2 ? names.join(fclsAll ? ' + ' : ' or ')
                            : `${ids.length} classes (${fclsAll ? 'all' : 'any'})`;
  return fclsOnly ? `only ${w}` : w;
}
function fillClassFilter() {
  const ids = new Set(clsIds());
  $('#fclslist').innerHTML = classes.map((c, i) =>
    `<label><input type="checkbox" value="${i}"${(!ids.size && !fclsNone) || ids.has(i) ? ' checked' : ''}>
       <i class="sw" style="--c:${colorOf(i)}"></i><span>${esc(c.name ?? c)}</span></label>`).join('');
  const all = $('#fclsall');
  all.checked = !ids.size && !fclsNone; all.indeterminate = ids.size > 0;
  $('#fclsmode').hidden = ids.size < 2;
  $('#fclsonlyrow').hidden = !ids.size;
  $('#fclsonly').checked = fclsOnly;
  $('#fclsmode').querySelectorAll('button').forEach(b =>
    b.classList.toggle('on', (b.dataset.m === 'all') === fclsAll));
  const label = !ids.size ? (fclsNone ? 'pick classes…' : 'any class') : ids.size === 1 ? nameOf([...ids][0]) : clsWords();
  $('#fclsl').textContent = label;
  $('#fcls').style.setProperty('--c', ids.size === 1 ? colorOf([...ids][0]) : 'transparent');
}
function setClassFilter(ids) {
  ids = [...new Set(ids)].sort((a, b) => a - b);
  fcls = ids.join(',');
  if (ids.length) fclsNone = false;
  page = 1; fillClassFilter(); syncFilterBar(); loadFrames();
}
$('#fcls').onclick = () => {
  const m = $('#fclsmenu'), open = m.hidden;
  m.hidden = !open; $('#fcls').setAttribute('aria-expanded', open);
};
$('#fclslist').addEventListener('change', () =>
  setClassFilter([...$('#fclslist').querySelectorAll('input:checked')].map(i => +i.value)));
$('#fclsall').addEventListener('change', e => { fclsNone = !e.target.checked; setClassFilter([]); });
$('#fclsonly').addEventListener('change', e => { fclsOnly = e.target.checked; setClassFilter(clsIds()); });
$('#fclsmode').addEventListener('click', e => {
  const b = e.target.closest('button'); if (!b) return;
  fclsAll = b.dataset.m === 'all'; setClassFilter(clsIds());
});
document.addEventListener('mousedown', e => {
  if (!$('#fclsmenu').hidden && !e.target.closest('#clspick')) {
    $('#fclsmenu').hidden = true; $('#fcls').setAttribute('aria-expanded', false);
  }
}, true);
document.addEventListener('keydown', e => {
  if (e.key === 'Escape' && !$('#fclsmenu').hidden) {
    $('#fclsmenu').hidden = true; $('#fcls').setAttribute('aria-expanded', false); $('#fcls').focus();
  }
});

$('#fsize').onchange = e => {
  fsize = e.target.value; page = 1; syncFilterBar(); loadFrames();
  if (fsize === 'custom') $('#fw').focus();      // straight to typing the width
};
// custom W x H: reload a moment after typing stops, or at once on Enter / leaving the field
let fcustTimer = 0;
function customChanged(now) {
  fcop = $('#fcop').value; fw = $('#fw').value; fh = $('#fh').value;
  clearTimeout(fcustTimer);
  const go = () => { page = 1; syncFilterBar(); loadFrames(); };
  if (now) go(); else fcustTimer = setTimeout(go, 400);
}
$('#fcop').onchange = () => customChanged(true);
for (const id of ['#fw', '#fh']) {
  $(id).addEventListener('input', () => customChanged(false));
  $(id).addEventListener('keydown', e => { if (e.key === 'Enter') { e.preventDefault(); customChanged(true); } });
}
$('#fclear').onclick = () => {
  fcls = ''; fclsNone = false; fclsOnly = true; fsize = ''; fillClassFilter(); $('#fsize').value = '';
  fcop = 'lt'; fw = ''; fh = ''; $('#fcop').value = 'lt'; $('#fw').value = ''; $('#fh').value = '';
  page = 1; syncFilterBar(); loadFrames();
};
function clearSearch() {
  if (!$('#search').value) return;
  $('#search').value = ''; query = ''; page = 1;
  syncFilterBar(); $('#search').focus(); loadFrames();
}
$('#searchclr').onclick = clearSearch;
$('#search').addEventListener('keydown', e => { if (e.key === 'Escape') { e.stopPropagation(); clearSearch(); } });
$('#fhelp').onclick  = () => $('#szveil').classList.add('on');
$('#szclose').onclick = () => $('#szveil').classList.remove('on');
$('#szveil').onclick = e => { if (e.target.id === 'szveil') e.currentTarget.classList.remove('on'); };

async function loadFrames(opts = {}) {
  const r = await api(framesUrl(page, opts.find));
  groupFolders = r.group_folders || null;
  frames = r.items; counts = r.counts; pages = r.pages; page = r.page;
  unfiltered = r.unfiltered || r.counts;
  total = r.total; pagePer = r.per; wasCounts = r.was_counts || {};
  syncUrl(false);
  fillClassFilter(); syncFilterBar();
  renderScope(); renderTabs(); renderTrashBar(); renderGrid(); renderPager(); renderFramePager(); renderBatch();
  // the next page's pictures are fetched while this one is being looked at, so paging forward
  // lands on images the browser already has
  clearTimeout(window._pf); window._pf = setTimeout(prefetchNextPage, 900);
}

function renderTabs() {
  $('#tabs').innerHTML = STATUSES.map(([k, label]) =>
    `<button class="tab t-${k}${k === status_ ? ' on' : ''}" data-s="${k}">${label}
       <b>${counts[k] ?? 0}</b></button>`).join('');
  $('#tabs').querySelectorAll('.tab').forEach(b => b.onclick = () => {
    status_ = b.dataset.s; page = 1; wasF = ''; selected.clear(); loadFrames();
  });
}

// The Deleted tab's own toolbar: filter by what the frame was, and act on the whole tab.
function renderTrashBar() {
  const on = status_ === 'deleted';
  $('#trashbar').classList.toggle('hidden', !on);
  if (!on) return;
  const n = counts.deleted ?? 0;
  $('#wasf').innerHTML = WAS.map(([k, label]) =>
    `<option value="${k}"${k === wasF ? ' selected' : ''}>was ${label}${
      k ? ` (${wasCounts[k] ?? 0})` : ` (${n})`}</option>`).join('');
  const filtered = wasF || query;
  $('#t-restore-all').textContent = filtered ? `Restore these ${total}` : `Restore all ${total}`;
  $('#t-empty').textContent = filtered ? `Delete these ${total} forever` : `Delete all ${total} forever`;
  $('#t-restore-all').disabled = $('#t-empty').disabled = !total;
}
$('#wasf').onchange = e => { wasF = e.target.value; page = 1; selected.clear(); loadFrames(); };
$('#t-restore-all').onclick = async () => {
  const r = await postScope('/api/untrash', {all_deleted: true, was: wasF, q: query});
  toast(`${r.restored} frame(s) restored`, 'ok');
  selected.clear();
  await refreshFolderCounts(); await loadFrames();
};
$('#t-empty').onclick = () => purge(null, total);

// Delete forever - the only step that touches the disk, so the only one that asks first.
async function purge(names, n) {
  const ok = await confirmDialog({
    title: `Delete ${n} frame(s) forever?`,
    body: `<p>This removes the image, its label and any annotated/crops copies from disk.</p>
           ${names ? `<ul>${names.slice(0, 8).map(x => `<li>${esc(splitKey(x)[1])}</li>`).join('')}</ul>
           ${names.length > 8 ? `<p class="dim">…and ${names.length - 8} more.</p>` : ''}` : ''}
           <div class="warn">This cannot be undone.</div>`,
    okLabel: 'Delete forever'});
  if (!ok) return;
  const r = names ? await postEach('/api/delete', names)
                  : await postScope('/api/delete', {all_deleted: true, was: wasF, q: query});
  selected.clear();
  toast(`${r.removed} frame(s) deleted forever`, 'ok');
  await refreshFolderCounts(); await loadFrames();
}

// "Today, 14:00 – 15:00": the heading over one hour of deletions.
function hourLabel(t) {
  const d = new Date(t * 1000); d.setMinutes(0, 0, 0);
  const today = new Date(); today.setHours(0, 0, 0, 0);
  const day = new Date(d); day.setHours(0, 0, 0, 0);
  const diff = Math.round((today - day) / 864e5);
  const name = diff === 0 ? 'Today' : diff === 1 ? 'Yesterday'
    : d.toLocaleDateString(undefined, {weekday: 'short', day: 'numeric', month: 'short',
        ...(d.getFullYear() !== today.getFullYear() ? {year: 'numeric'} : {})});
  const hh = h => String(h % 24).padStart(2, '0') + ':00';
  return `${name}, ${hh(d.getHours())} – ${hh(d.getHours() + 1)}`;
}
// local hour, not UTC: a +5:30 timezone must still group on the hour you see on the clock
const hourKey = t => { const d = new Date(t * 1000); d.setMinutes(0, 0, 0); return d.getTime(); };
// "14:29" today, "Yesterday 14:29", "11 Nov 14:29" - 24-hour, like the hour headings
function clock(t) {
  const d = new Date(t * 1000);
  const hm = d.toLocaleTimeString([], {hour: '2-digit', minute: '2-digit', hour12: false});
  const day = new Date(d); day.setHours(0, 0, 0, 0);
  const today = new Date(); today.setHours(0, 0, 0, 0);
  const diff = Math.round((today - day) / 864e5);
  if (diff === 0) return hm;
  if (diff === 1) return `Yesterday ${hm}`;
  return `${d.toLocaleDateString(undefined, {day: 'numeric', month: 'short'})} ${hm}`;
}

function thumbUrl(name, w, fld) {
  return `/api/thumb?folder=${encodeURIComponent(fld ?? folder)}&name=${encodeURIComponent(name)}` +
         `&w=${w || (gridMode === 'list' ? 200 : 320)}`;
}

function classChips(ids) {
  return ids.map(i => {
    const c = classes[i];
    return `<span class="mini" style="--c:${c ? c.color : '#888'}">${
      c ? esc(c.name) : 'class ' + i}</span>`;
  }).join('');
}

function renderGrid() {
  $('#grid').className = gridMode;
  if (!frames.length) {
    $('#grid').innerHTML = `<div class="empty big">${status_ === 'deleted'
      ? 'Nothing deleted. Press <b>Del</b> on a frame while annotating to send it here.'
      : fcls !== '' || sizeOn() ? 'No frames in this tab have a box matching these filters.'
      : 'Nothing in this tab.'}</div>`;
    return;
  }
  const card = f => {
    const gone = f.status === 'deleted';
    return `
    <div class="card${gone ? ' deleted' : ''}${selected.has(fkey(f)) ? ' sel' : ''}" data-k="${esc(fkey(f))}">
      <div class="cbox"><input type="checkbox" ${selected.has(fkey(f)) ? 'checked' : ''}></div>
      <div class="ci"><img loading="lazy" decoding="async" src="${thumbUrl(f.name, undefined, f.folder)}" alt=""></div>
      <div class="cm">
        <span class="dot ${f.status}" title="${gone ? 'deleted - was ' + f.was : f.status}"></span>
        <span class="cn" title="${esc(f.name)}">${esc(f.name)}</span>
        <span class="cb">${f.boxes || ''}</span>
        <span class="lst ${f.status}">${STATUS_LABEL[f.status] || f.status}</span>
        <span class="lbx">${f.boxes ? `${f.boxes} box${f.boxes === 1 ? '' : 'es'}` : '—'}</span>
      </div>
      ${group !== null ? `<div class="cfold" title="${esc(f.folder)}">${esc(shownParts(f.folder).slice(-2).join('/'))}</div>` : ''}
      <div class="cc">${gone
        ? `<span class="mini gone" title="Deleted at ${clock(f.deleted_at)}">was ${f.was} · ${clock(f.deleted_at)}</span>` : ''}${
        classChips(f.classes)}${
        f.note && !gone ? `<span class="mini warn">${esc(f.note.slice(0, 40))}</span>` : ''}</div>
    </div>`;
  };

  if (status_ === 'deleted') {
    // newest first (the server sorts), one section per hour of deletions
    const groups = [];
    for (const f of frames) {
      const k = hourKey(f.deleted_at);
      if (!groups.length || groups[groups.length - 1].k !== k) groups.push({k, t: f.deleted_at, items: []});
      groups[groups.length - 1].items.push(f);
    }
    $('#grid').innerHTML = groups.map(g => {
      const all = g.items.every(f => selected.has(fkey(f)));
      return `<div class="ghead" data-k="${g.k}">
          <label class="selall"><input type="checkbox"${all ? ' checked' : ''}>
            <b>${hourLabel(g.t)}</b></label>
          <span class="dim">${g.items.length} frame${g.items.length === 1 ? '' : 's'}</span>
          <span class="sp"></span>
          <button class="btn sm" data-act="restore">Restore</button>
          <button class="btn sm danger" data-act="purge">Delete forever</button>
        </div>` + g.items.map(card).join('');
    }).join('');
    $('#grid').querySelectorAll('.ghead').forEach(h => {
      const names = groups.find(g => String(g.k) === h.dataset.k).items.map(fkey);
      h.querySelector('input').onchange = e => {
        names.forEach(n => e.target.checked ? selected.add(n) : selected.delete(n));
        renderGrid(); renderBatch();
      };
      h.querySelector('[data-act=restore]').onclick = () => restoreNames(names);
      h.querySelector('[data-act=purge]').onclick = () => purge(names, names.length);
    });
  } else {
    $('#grid').innerHTML = frames.map(card).join('');
  }

  $('#grid').querySelectorAll('.card').forEach(el => {
    const name = el.dataset.k;                   // folder + name
    el.querySelector('.cbox').onclick = e => {
      e.stopPropagation();
      selected.has(name) ? selected.delete(name) : selected.add(name);
      el.classList.toggle('sel', selected.has(name));
      el.querySelector('input').checked = selected.has(name);
      if (status_ === 'deleted') renderGrid();     // keeps the hour's checkbox in step
      renderBatch();
    };
    el.onclick = () => { const [fo, nm] = splitKey(name); openCard({folder: fo, name: nm}); };
  });
}

function renderPager() {
  if (pages <= 1) { $('#pager').innerHTML = ''; return; }
  const btn = (p, label, on) =>
    `<button class="pg${on ? ' on' : ''}" data-p="${p}">${label}</button>`;
  const near = [];
  for (let p = Math.max(1, page - 2); p <= Math.min(pages, page + 2); p++)
    near.push(btn(p, p, p === page));
  $('#pager').innerHTML =
    btn(Math.max(1, page - 1), '‹ prev', false) +
    (page > 3 ? btn(1, '1', false) + '<i>…</i>' : '') +
    near.join('') +
    (page < pages - 2 ? '<i>…</i>' + btn(pages, pages, false) : '') +
    btn(Math.min(pages, page + 1), 'next ›', false) +
    `<label class="goto">go to <input type="number" min="1" max="${pages}" value="${page}"></label>` +
    `<span class="dim">page ${page} of ${pages}</span>`;
  $('#pager').querySelectorAll('.pg').forEach(b => b.onclick = () => {
    page = +b.dataset.p; loadFrames();
  });
  $('#pager .goto input').onkeydown = e => {
    if (e.key !== 'Enter') return;
    const p = clampPage(e.target.value);
    if (p !== page) { page = p; loadFrames(); }
  };
}

const clampPage = v => Math.max(1, Math.min(pages, Math.round(+v) || 1));

// The page controls under the frame list in the annotate view.
function renderFramePager() {
  $('#fpager').classList.toggle('hidden', pages <= 1);
  $('#fp-num').value = page; $('#fp-num').max = pages;
  $('#fp-of').textContent = `/ ${pages}`;
  $('#fp-first').disabled = $('#fp-prev').disabled = page <= 1;
  $('#fp-next').disabled = $('#fp-last').disabled = page >= pages;
}

// Jump to another page while annotating: save the open frame, then open the first frame there.
async function gotoPage(p, openLast) {
  if (copyPending()) return;
  p = clampPage(p);
  if (p === page || stepping) { renderFramePager(); return; }
  stepping = true;
  try {
    if (dirty && cur) await save(true);
    page = p;
    await loadFrames();
    if (frames.length) await openFrame(frames[openLast ? frames.length - 1 : 0].name, true);
  } finally { stepping = false; }
}
$('#fp-first').onclick = () => gotoPage(1);
$('#fp-prev').onclick = () => gotoPage(page - 1);
$('#fp-next').onclick = () => gotoPage(page + 1);
$('#fp-last').onclick = () => gotoPage(pages);
$('#fp-num').onkeydown = e => { if (e.key === 'Enter') { gotoPage(e.target.value); e.target.blur(); } };
$('#fp-num').onblur = e => { e.target.value = page; };

function renderBatch() {
  const n = selected.size;
  $('#batchbar').classList.toggle('hidden', !n);
  $('#nsel').textContent = n;
  const onPage = frames.filter(f => selected.has(fkey(f))).length;
  const box = $('#selall');
  box.checked = frames.length > 0 && onPage === frames.length;
  box.indeterminate = onPage > 0 && onPage < frames.length;
  $('#selall-label').textContent =
    onPage && onPage === frames.length ? 'Clear page' : `Select page (${frames.length})`;
  // In the Deleted tab the only things to do are bring back or remove for good.
  const inTrash = status_ === 'deleted';
  ['#b-null', '#b-reject', '#b-restore', '#b-clear', '#b-del'].forEach(s =>
    $(s).classList.toggle('hidden', inTrash));
  $('#b-untrash').classList.toggle('hidden', !(inTrash || status_ === 'all'));
  $('#b-purge').classList.toggle('hidden', !inTrash);
}

$('#search').addEventListener('input', () => {
  query = $('#search').value; page = 1;
  $('#searchclr').hidden = !query;
  clearTimeout(window._q); window._q = setTimeout(loadFrames, 220);
});
$('#per').onchange = () => { per = +$('#per').value; page = 1; loadFrames(); };
// One checkbox for the page, with the three states a page can actually be in: none, some,
// all. A button that only ever adds cannot express "clear the page again", which is the thing
// you want straight after selecting it by mistake.
$('#selall').onchange = e => {
  if (e.target.checked) frames.forEach(f => selected.add(fkey(f)));
  else frames.forEach(f => selected.delete(fkey(f)));
  renderGrid(); renderBatch();
};
$('#b-none').onclick = () => { selected.clear(); renderGrid(); renderBatch(); };

function setMode(m) {
  gridMode = m;
  localStorage.setItem('dl-view', m);
  $('#grid').className = m;
  $('#v-grid').classList.toggle('on', m === 'grid');
  $('#v-list').classList.toggle('on', m === 'list');
}
$('#v-grid').onclick = () => { setMode('grid'); };
$('#v-list').onclick = () => { setMode('list'); };
$('#annotate-first').onclick = () => frames.length && openCard(frames[0]);

async function batch(status, label) {
  const names = Array.from(selected);
  await postEach('/api/status', names, {status});
  selected.clear();
  toast(`${names.length} frame(s) ${label}`, 'ok');
  await refreshFolderCounts();
  await loadFrames();
}
$('#b-null').onclick = () => batch('null', 'marked null');
$('#b-reject').onclick = () => batch('rejected', 'rejected');
$('#b-restore').onclick = () => batch('unrejected', 'un-rejected');
$('#b-clear').onclick = async () => {
  const ok = await confirmDialog({
    title: `Clear ${selected.size} label(s)?`,
    body: `<p>The label files are deleted, so these frames go back to
           <b>Unassigned</b> — as if nobody had looked at them. The images are untouched.</p>`,
    okLabel: 'Clear labels'});
  if (ok) batch('unassigned', 'cleared');
};
// Delete is a soft delete now - the frames move to the Deleted tab - so it does not ask.
$('#b-del').onclick = async () => {
  const names = Array.from(selected);
  let r;
  try { r = await postEach('/api/trash', names); }
  catch (e) { toast('Delete failed: ' + e.message, 'err'); return; }
  selected.clear();
  toast(`${r.moved} frame(s) moved to Deleted`, 'ok');
  await refreshFolderCounts();
  await loadFrames();
};
async function restoreNames(names) {
  let r;
  try { r = await postEach('/api/untrash', names); }
  catch (e) { toast('Restore failed: ' + e.message, 'err'); return; }
  names.forEach(n => selected.delete(n));
  toast(`${r.restored} frame(s) restored`, 'ok');
  await refreshFolderCounts();
  await loadFrames();
}
$('#b-untrash').onclick = () => restoreNames(Array.from(selected));
$('#b-purge').onclick = () => { const n = Array.from(selected); purge(n, n.length); };

async function refreshFolderCounts() {
  folders = await api('/api/folders');
  renderFolders();
}

/* ---------------------------------------------------------------- annotate */
function isCheck(f) { return /CHECK/i.test(f.note || ''); }

/* Each row carries the colour of the class(es) labelled in it - a bird frame reads green, a
 * drone frame yellow - so a frame saved under the wrong class stands out in the list without
 * opening it. Several classes: the stripe is split between their colours and every class is
 * named. */
/* Frame names from one camera share a long prefix (ptz1_9.14_161351_f000…), and on a row
 * that also carries class tags there is only room for a few characters - the trimmed name
 * then showed only its tail ("…0s.jpg") and the list looked shuffled. So the list drops the
 * prefix every frame on the page shares (cut back to a _ - or . so a number stays whole)
 * and the extension, and shows the part that tells frames apart. The full name stays in
 * the tooltip and the header. */
let listCut = 0;
function sharedPrefix(names) {
  if (names.length < 2) return 0;
  let a = names[0], n = a.length;
  for (const b of names) { let i = 0; while (i < n && a[i] === b[i]) i++; n = i; }
  while (n > 0 && !/[_\-. ]/.test(a[n - 1])) n--;   // back to the last separator
  return n;
}
const listName = n => n.slice(listCut).replace(/\.[a-z0-9]{2,5}$/i, '') || n;

function frameRow(f) {
  const ids = f.status === 'deleted' ? [] : (f.classes || []);
  const cols = ids.map(colorOf);
  const stripe = cols.length > 1
    ? `--stripe:linear-gradient(${cols.map((c, i) =>
        `${c} ${i * 100 / cols.length}% ${(i + 1) * 100 / cols.length}%`).join(',')})` : '';
  const names = ids.map(nameOf);
  const tags = ids.slice(0, 2).map(i =>
    `<span class="ftag" style="--c:${colorOf(i)}">${esc(nameOf(i))}</span>`).join('') +
    (ids.length > 2 ? `<span class="ftag more">+${ids.length - 2}</span>` : '');
  return `<div class="fr${f.name === cur ? ' on' : ''}${f.status === 'deleted' ? ' deleted' : ''}${
           ids.length ? ' tinted' : ''}" data-n="${esc(f.name)}"
           style="${ids.length ? `--c:${cols[0]};` : ''}${stripe}"
           title="${esc(f.name)}${names.length ? ' — ' + names.join(', ') : ''}">
       <span class="dot ${f.status}"></span>
       <span class="fn${listCut ? ' cut' : ''}">${esc(listName(f.name))}</span>
       ${isCheck(f) ? '<span class="chk">!</span>' : ''}
       ${tags}
       <span class="cnt">${f.boxes || ''}</span>
     </div>`;
}

function renderFrameList() {
  $('#fcount').textContent = frames.length ? `${frames.length}` : '';
  listCut = sharedPrefix(frames.map(f => f.name));
  $('#frames').innerHTML = frames.map(frameRow).join('');
  $('#frames').querySelectorAll('.fr').forEach(d =>
    d.onclick = () => openFrame(d.dataset.n));
  const on = $('#frames .fr.on');
  if (on) on.scrollIntoView({block: 'nearest'});
}

/* Every request to open a frame gets a number, and only the newest one may touch the screen.
 * Responses can come back out of order - the server answers in parallel - and a slow, older
 * frame used to land last: its boxes then sat under the newer frame's name, and the next save
 * wrote them into the wrong label file. */
let openSeq = 0;
async function openFrame(name, skipSave) {
  if (pendingCopy && name !== cur) { copyPending(); return; }   // keep or undo the copy first
  const seq = ++openSeq;
  if (dirty && cur && !skipSave) await save(true);
  if (seq !== openSeq) return;                   // a later frame was asked for meanwhile
  closeBoxMenu();
  cur = name;
  setView('annotate');
  renderFrameList();
  const d = await api(`/api/label?folder=${encodeURIComponent(folder)}&name=${encodeURIComponent(name)}`);
  if (seq !== openSeq || cur !== name) return;   // stale answer: drop it
  curNeighbours = {prev: d.prev || null, next: d.next || null};
  iw = d.w; ih = d.h;
  boxes = d.boxes.map(b => [b.x0, b.y0, b.x1, b.y1, b.cls]);
  sel = -1; cands = []; candHi = -1; dirty = false;
  past = []; future = []; syncUndo();
  // the name reads first, the size after it in a quieter tone; the full name is on hover
  $('#title').innerHTML = `<span class="tn">${esc(name)}</span><span class="td">${iw}×${ih}</span>`;
  $('#title').title = `${name}  ${iw}×${ih}`;
  showRejected(!!d.rejected);
  showDeleted(!!d.deleted);
  const i = frames.findIndex(f => f.name === name);
  // where you are: this frame's place in the folder, large; its place on this page, small; and a
  // thin line under the name showing how far through the folder that is
  const overall = (page - 1) * pagePer + i + 1;
  $('#pos').innerHTML = i >= 0
    ? `<b>${overall}</b><span class="of">/ ${total}</span><span class="pg">${i + 1}/${frames.length} on page ${page}</span>` : '';
  $('#pos').title = i >= 0 ? `Frame ${overall} of ${total} in this list · ${i + 1} of ${frames.length} on page ${page} of ${pages}` : '';
  $('#progbar').style.width = i >= 0 && total ? `${(overall / total) * 100}%` : '0';
  $('#cands').innerHTML = '<div class="empty">Press <b>A</b> to run the detectors.</div>';
  $('#ccount').textContent = '';
  renderBoxes();
  img = new Image();
  img.onload = () => { if (seq === openSeq) { fitView(); render(); syncZoom(); } };
  img.src = imgUrl(name);
}

function imgUrl(name) {
  return `/api/image?folder=${encodeURIComponent(folder)}&name=${encodeURIComponent(name)}` +
         (enhance ? `&enhance=${enhance}` : '') + `&t=${Date.now()}`;
}

let stepping = false;
async function step(delta) {
  if (stepping) return;                          // a held arrow key must not skip pages
  const i = frames.findIndex(f => f.name === cur);
  const j = i + delta;
  if (j >= 0 && j < frames.length) { openFrame(frames[j].name); return; }

  // Off the end of this page: carry on into the next (or previous) one.
  const to = page + (delta > 0 ? 1 : -1);
  if (to < 1 || to > pages) {
    toast(delta > 0 ? 'Last frame' : 'First frame');
    return;
  }
  await gotoPage(to, delta < 0);
}

function stageSize() { const r = $('#stage').getBoundingClientRect(); return [r.width, r.height]; }

function fitView() {
  const [W, H] = stageSize();
  cv.width = W; cv.height = H;
  viewport.s = Math.min(W / iw, H / ih) * 0.96;
  viewport.x = (W - iw * viewport.s) / 2;
  viewport.y = (H - ih * viewport.s) / 2;
}

const toImg = (px, py) => [(px - viewport.x) / viewport.s, (py - viewport.y) / viewport.s];
const toScr = (ix, iy) => [ix * viewport.s + viewport.x, iy * viewport.s + viewport.y];

function norm(b) {
  return [Math.min(b[0], b[2]), Math.min(b[1], b[3]),
          Math.max(b[0], b[2]), Math.max(b[1], b[3]), b[4] ?? activeClass];
}

/* A label is stored as a fraction of the image, so a box reaching past the edge has no way to
 * be written down truthfully: the server clamps it and the file ends up describing something
 * other than what was on screen. Keeping the box inside the frame while it is being edited is
 * what makes the two agree. */
const lim = (v, hi) => Math.min(Math.max(0, v), hi);

function clampBox(b) {
  return [lim(b[0], iw), lim(b[1], ih), lim(b[2], iw), lim(b[3], ih), b[4]];
}

/* Moving keeps the box's size and stops it at the edge, rather than squashing it flat against
 * one, which is what clamping each corner on its own would do. */
function shiftInside(b, dx, dy) {
  const w = b[2] - b[0], h = b[3] - b[1];
  const x = Math.min(Math.max(0, b[0] + dx), Math.max(0, iw - w));
  const y = Math.min(Math.max(0, b[1] + dy), Math.max(0, ih - h));
  return [x, y, x + w, y + h, b[4]];
}

function handlePoints(b) {
  const [x0, y0] = toScr(b[0], b[1]), [x1, y1] = toScr(b[2], b[3]);
  const mx = (x0 + x1) / 2, my = (y0 + y1) / 2;
  return {nw: [x0, y0], n: [mx, y0], ne: [x1, y0], e: [x1, my],
          se: [x1, y1], s: [mx, y1], sw: [x0, y1], w: [x0, my]};
}

function hitHandle(px, py) {
  if (sel < 0) return null;
  const hp = handlePoints(boxes[sel]);
  for (const k of HANDLES) {
    const [hx, hy] = hp[k];
    if (Math.abs(px - hx) <= HS && Math.abs(py - hy) <= HS) return k;
  }
  return null;
}

const colorOf = i => (classes[i] && classes[i].color) || '#ff4d4d';
const nameOf = i => (classes[i] && classes[i].name) || ('class ' + i);

/* Outlines sit 2 px OUTSIDE a box so the line never hides the target's own edge pixels - on a
 * 6 px drone that is half of it. At the image border there is no outside, and the line used to
 * land on the grey canvas, as if the box reached past the picture. So the padded rectangle is
 * held inside the image's on-screen bounds: the line stays on the picture, always. */
function imageRectOnScreen() {
  const [L, T] = toScr(0, 0), [R, B] = toScr(iw, ih);
  return {L, T, R, B};
}
function outline(x0, y0, x1, y1, lw, pad = 2) {
  const {L, T, R, B} = imageRectOnScreen(), h = lw / 2;
  const a = Math.max(x0 - pad, L + h), b = Math.max(y0 - pad, T + h);
  const c = Math.min(x1 + pad, R - h), d = Math.min(y1 + pad, B - h);
  ctx.strokeRect(a, b, Math.max(0, c - a), Math.max(0, d - b));
  return {a, b, c, d};
}

/* Hold Shift: the clean picture. Boxes, tags, candidates and guides all go while it is held,
 * so the target can be judged without an outline sitting on its edge. Zoom and pan still work;
 * drawing and editing do not, since nothing should change while it cannot be seen. */
let peek = false;
function setPeek(on) {
  if (peek === on) return;
  peek = on;
  $('#peeknote').classList.toggle('on', on);
  render();
  const lp = $('#loupe');
  if (lp.style.display === 'block' && hover) loupe(hover.x, hover.y);
}

// Behind the picture: light grey, not dark. Frames often carry black letterbox bars of their own,
// and on a dark surround the edge of the image disappears into them. Kept in step with --canvas.
const CANVAS_BG = '#eceff3';
function render() {
  const [W, H] = stageSize();
  if (cv.width !== W || cv.height !== H) { cv.width = W; cv.height = H; }
  ctx.fillStyle = CANVAS_BG; ctx.fillRect(0, 0, W, H);
  if (!img.complete || !iw) return;
  ctx.imageSmoothingEnabled = viewport.s < 2;
  if (bright) ctx.filter = `brightness(${100 + bright}%)`;
  ctx.drawImage(img, viewport.x, viewport.y, iw * viewport.s, ih * viewport.s);
  ctx.filter = 'none';
  if (peek) return;                              // Shift held: the picture and nothing else

  cands.forEach((c, i) => {
    const [x0, y0] = toScr(c.box[0], c.box[1]), [x1, y1] = toScr(c.box[2], c.box[3]);
    ctx.strokeStyle = i === candHi ? '#e0ae00' : 'rgba(224,174,0,.55)';
    ctx.lineWidth = i === candHi ? 2 : 1;
    ctx.setLineDash(i === candHi ? [] : [3, 3]);
    outline(x0, y0, x1, y1, ctx.lineWidth);
  });
  ctx.setLineDash([]);

  boxes.forEach((b, i) => {
    const [x0, y0] = toScr(b[0], b[1]), [x1, y1] = toScr(b[2], b[3]);
    const col = colorOf(b[4]);
    ctx.strokeStyle = i === sel ? '#1b2230' : col;
    ctx.lineWidth = i === sel ? 3 : 2.5;           // bold enough to read on any background
    if (pendingCopy && pendingCopy.refs.has(b)) ctx.setLineDash([7, 4]);   // copied, not yet kept
    const o = outline(x0, y0, x1, y1, ctx.lineWidth);
    ctx.setLineDash([]);
    ctx.font = 'bold 11px ui-monospace,monospace';
    const tag = `${nameOf(b[4])} ${Math.round(b[2] - b[0])}×${Math.round(b[3] - b[1])}`;
    const tw = ctx.measureText(tag).width + 6;
    // the tag sits above the box; when that would be above the picture, it tucks inside instead
    const {T: imgTop} = imageRectOnScreen();
    const ty = o.b - 16 >= imgTop ? o.b - 16 : o.b + 2;
    ctx.fillStyle = col;
    ctx.fillRect(o.a - 1, ty, tw, 14);
    ctx.fillStyle = '#10141a';
    ctx.fillText(tag, o.a + 2, ty + 11);
    if (i === sel) {
      const hp = handlePoints(b);
      ctx.fillStyle = '#1b2230';
      ctx.strokeStyle = '#ffffff'; ctx.lineWidth = 1;
      for (const k of HANDLES) {
        const [hx, hy] = hp[k];
        ctx.fillRect(hx - 4, hy - 4, 8, 8);
        ctx.strokeRect(hx - 4, hy - 4, 8, 8);
      }
    }
  });

  if (draw_) {
    ctx.strokeStyle = colorOf(activeClass); ctx.setLineDash([4, 3]); ctx.lineWidth = 1;
    // the preview shows the box that will be made, which is clipped to the picture
    const {L, T, R, B} = imageRectOnScreen();
    const cl = (v, lo, hi) => Math.min(Math.max(v, lo), hi);
    const px0 = cl(Math.min(draw_.sx, draw_.cx), L, R), px1 = cl(Math.max(draw_.sx, draw_.cx), L, R);
    const py0 = cl(Math.min(draw_.sy, draw_.cy), T, B), py1 = cl(Math.max(draw_.sy, draw_.cy), T, B);
    ctx.strokeRect(px0 + .5, py0 + .5, Math.max(0, px1 - px0 - 1), Math.max(0, py1 - py0 - 1));
    ctx.setLineDash([]);
  }
  drawGuides();
}

// Dashed guide lines through the cursor, across the whole image, so it is clear where a box's
// edge will start. Two-tone dashes - light, with a faint dark gap - stay visible on sky and on
// shadow alike without being heavy. Only with the box tool, and not while panning or moving.
function drawGuides() {
  if (!hover || hover.pan || pan || grab || tool !== 'draw') return;
  const [bx, by] = toScr(0, 0), [ex, ey] = toScr(iw, ih);
  if (hover.x < bx || hover.x > ex || hover.y < by || hover.y > ey) return;   // off the image
  const x = Math.round(hover.x) + .5, y = Math.round(hover.y) + .5;          // crisp 1px lines
  const line = () => {
    ctx.beginPath();
    ctx.moveTo(x, Math.max(by, 0)); ctx.lineTo(x, Math.min(ey, cv.height));
    ctx.moveTo(Math.max(bx, 0), y); ctx.lineTo(Math.min(ex, cv.width), y);
    ctx.stroke();
  };
  ctx.lineWidth = 1;
  ctx.setLineDash([4, 6]); ctx.lineDashOffset = -6;          // faint dark, in the light gaps
  ctx.strokeStyle = 'rgba(0,0,0,.18)'; line();
  ctx.setLineDash([6, 4]); ctx.lineDashOffset = 0;           // light dashes
  ctx.strokeStyle = 'rgba(255,255,255,.7)'; line();
  ctx.setLineDash([]); ctx.lineDashOffset = 0;
}

function loupe(px, py) {
  const el = $('#loupe');
  // Drawing and resizing are when magnification matters most: it is how you see where the
  // target's edge actually is. It used to switch off here, and because mousemove returned
  // before reaching this function it was not hidden either, so it froze in place over the
  // thing being labelled.
  if (!img.complete || !iw || !loupeOn) { el.style.display = 'none'; return; }
  const [ix, iy] = toImg(px, py), Z = LOUPE_MAX * loupePct / 100, R = 210 / Z;
  const S = 214, GAP = 26;                      // 210 canvas + 2px border each side
  // Put the loupe in the quadrant opposite the cursor. Clamping it to the edge instead, which
  // is what it used to do, parked it exactly over the corner of a full-size image - the one
  // place you cannot then see well enough to draw a box.
  const left = px > cv.width / 2 ? px - GAP - S : px + GAP;
  const top = py > cv.height / 2 ? py - GAP - S : py + GAP;
  el.style.display = 'block';
  el.style.left = Math.max(4, Math.min(left, cv.width - S - 4)) + 'px';
  el.style.top = Math.max(4, Math.min(top, cv.height - S - 4)) + 'px';
  lctx.imageSmoothingEnabled = false;
  lctx.fillStyle = '#fff'; lctx.fillRect(0, 0, 210, 210);
  // the loupe is a magnifier, not a second opinion: it has to show the same adjustment the
  // canvas is showing, or the two disagree about what is there
  if (bright) lctx.filter = `brightness(${100 + bright}%)`;
  lctx.drawImage(img, ix - R / 2, iy - R / 2, R, R, 0, 0, 210, 210);
  lctx.filter = 'none';
  const ox = ix - R / 2, oy = iy - R / 2;
  if (!peek) boxes.forEach(b => {
    lctx.strokeStyle = colorOf(b[4]); lctx.lineWidth = 2;
    lctx.strokeRect((b[0] - ox) * Z, (b[1] - oy) * Z, (b[2] - b[0]) * Z, (b[3] - b[1]) * Z);
  });
  if (draw_) {                       // the box being dragged right now, magnified with it
    const [ax, ay] = toImg(draw_.sx, draw_.sy), [bx, by] = toImg(draw_.cx, draw_.cy);
    lctx.strokeStyle = colorOf(activeClass); lctx.lineWidth = 1.5;
    lctx.setLineDash([4, 3]);
    lctx.strokeRect((Math.min(ax, bx) - ox) * Z, (Math.min(ay, by) - oy) * Z,
                    Math.abs(bx - ax) * Z, Math.abs(by - ay) * Z);
    lctx.setLineDash([]);
  }
  lctx.strokeStyle = 'rgba(224,174,0,.95)'; lctx.lineWidth = 1;
  lctx.beginPath();
  lctx.moveTo(105, 93); lctx.lineTo(105, 117);
  lctx.moveTo(93, 105); lctx.lineTo(117, 105);
  lctx.stroke();
}

/* ---------------------------------------------------------------- mouse */
const stage = $('#stage');

// The view bar and the loupe live inside #stage so they float over the picture. That also
// means their clicks arrive at the drawing handler, which is why pressing Contrast left a
// small box behind every time. Anything that starts on a control is not a drawing gesture.
const onChrome = e => !!(e.target.closest && e.target.closest('#viewbar, #boxmenu, #vdock'));

// Two tools: 'draw' makes boxes, 'pan' moves the view. Holding Ctrl or Space pans with either
// one, and the middle button always pans.
let tool = 'draw';
let hover = null;                                // last pointer position on the stage, for guides
const panning = e => tool === 'pan' || space || !!(e && (e.ctrlKey || e.metaKey));
function idleCursor(e) {
  stage.style.cursor = panning(e) ? 'grab' : 'crosshair';
  if (hover) { hover.pan = panning(e); render(); }   // guides hide while Ctrl/Space pans
}
function setTool(t) {
  tool = t;
  $('#t-draw').classList.toggle('on', t === 'draw');
  $('#t-pan').classList.toggle('on', t === 'pan');
  idleCursor();
}
$('#t-draw').onclick = () => setTool('draw');
$('#t-pan').onclick = () => setTool('pan');

stage.addEventListener('mousedown', e => {
  if (busy || onChrome(e)) return;
  const r = cv.getBoundingClientRect(), px = e.clientX - r.left, py = e.clientY - r.top;
  if (e.button === 1 || (e.button === 0 && panning(e))) {
    pan = {x: px, y: py}; stage.style.cursor = 'grabbing'; e.preventDefault(); return;
  }
  if (e.button !== 0 || peek) return;            // labels hidden: look, do not edit
  if (!classes.length) {
    toast('Create a class first - every box has to say what it is', 'err');
    $('#classfilter').focus();
    return;
  }

  const h = hitHandle(px, py);
  if (h) { remember(); grab = {mode: 'resize', h, start: boxes[sel].slice()}; return; }

  // Only the selected box can be moved. An unselected box is inert: dragging over it draws a
  // new box, so a drone right beside one already labelled can still be boxed. Picking a box
  // up straight away used to drag the old label onto the neighbour instead.
  const [ix, iy] = toImg(px, py);
  if (sel >= 0 && boxAt(ix, iy).includes(sel)) {
    remember();
    grab = {mode: 'move', ox: ix, oy: iy, start: boxes[sel].slice()};
    return;
  }
  draw_ = {sx: px, sy: py, cx: px, cy: py, ix, iy};
});

// Indices of the boxes under an image point, smallest first: where boxes overlap, the small
// one is almost always the one being aimed at.
function boxAt(ix, iy) {
  return boxes.map((b, i) => i)
    .filter(i => { const b = boxes[i];
      return ix >= b[0] - 3 && ix <= b[2] + 3 && iy >= b[1] - 3 && iy <= b[3] + 3; })
    .sort((a, b) => (boxes[a][2] - boxes[a][0]) * (boxes[a][3] - boxes[a][1])
                  - (boxes[b][2] - boxes[b][0]) * (boxes[b][3] - boxes[b][1]));
}

stage.addEventListener('mousemove', e => {
  if (onChrome(e) && !draw_ && !grab && !pan) {
    $('#loupe').style.display = 'none';
    if (hover) { hover = null; render(); }        // no guides over the view bar
    return;
  }
  const r = cv.getBoundingClientRect(), px = e.clientX - r.left, py = e.clientY - r.top;
  hover = {x: px, y: py, pan: panning(e)};

  if (pan) {
    viewport.x += px - pan.x; viewport.y += py - pan.y;
    pan = {x: px, y: py}; render(); return;
  }

  if (grab) {
    const [ix, iy] = toImg(px, py);
    const s = grab.start;
    if (grab.mode === 'move') {
      boxes[sel] = shiftInside(s, ix - grab.ox, iy - grab.oy);
    } else {
      let [x0, y0, x1, y1] = s;
      if (grab.h.includes('n')) y0 = lim(iy, ih);
      if (grab.h.includes('s')) y1 = lim(iy, ih);
      if (grab.h.includes('w')) x0 = lim(ix, iw);
      if (grab.h.includes('e')) x1 = lim(ix, iw);
      boxes[sel] = norm([x0, y0, x1, y1, s[4]]);
    }
    dirty = true; renderBoxes(); render(); loupe(px, py);
    return;
  }

  if (draw_) {
    const [bx, by] = toScr(0, 0), [ex, ey] = toScr(iw, ih);
    draw_.cx = Math.min(Math.max(px, bx), ex);
    draw_.cy = Math.min(Math.max(py, by), ey);
    render(); loupe(px, py); return;
  }

  const h = hitHandle(px, py);
  if (h) stage.style.cursor = (h === 'n' || h === 's') ? 'ns-resize' :
                              (h === 'e' || h === 'w') ? 'ew-resize' :
                              (h === 'nw' || h === 'se') ? 'nwse-resize' : 'nesw-resize';
  else if (panning(e)) stage.style.cursor = 'grab';
  else {
    const [ix, iy] = toImg(px, py);
    const overSel = sel >= 0 && boxAt(ix, iy).includes(sel);
    stage.style.cursor = overSel ? 'move' : 'crosshair';
  }
  render();                                        // move the guide lines with the cursor
  loupe(px, py);
});

/* ---------------------------------------------------------------- box menu
 * Right-click on a box selects it - or keeps it selected - and opens a menu of what can be
 * done to it. Where boxes overlap, an already selected box under the pointer wins, then the
 * smallest. Right-click elsewhere on the picture does nothing (and no browser menu). */
const boxMenu = $('#boxmenu');

/* While the menu is open it is the only thing that responds. A veil over the rest of the page
 * dims it and takes the mouse: a click there only closes the menu (it can no longer start a box
 * or press a button on its way), and the wheel there does nothing - over the menu it scrolls
 * the class list instead of zooming the picture behind it. */
const menuVeil = document.createElement('div');
menuVeil.id = 'menuveil';
menuVeil.hidden = true;
document.body.appendChild(menuVeil);
const swallow = e => { e.preventDefault(); e.stopPropagation(); };
menuVeil.addEventListener('mousedown', e => { swallow(e); closeBoxMenu(); });
menuVeil.addEventListener('contextmenu', e => { swallow(e); closeBoxMenu(); });
menuVeil.addEventListener('wheel', swallow, {passive: false});

function closeBoxMenu() {
  if (boxMenu.hidden) return;
  boxMenu.hidden = true; boxMenu.innerHTML = '';
  menuVeil.hidden = true;
}

let menuBox = -1;                                // the box the open menu acts on

function menuClassRows() {
  const q = boxMenu.querySelector('.mq');
  const cur = boxes[menuBox] ? boxes[menuBox][4] : -1;
  const seen = new Set();
  return classSections(q ? q.value : '').map(sec =>
    (sec.section && classes.length > MANY ? `<div class="mls">${esc(sec.section)}</div>` : '') +
    sec.ids.map(ci => {
      const dup = seen.has(ci); seen.add(ci);
      return `<button data-a="cls" data-c="${ci}" class="${ci === cur ? 'cur' : ''}${dup ? ' dup' : ''}" role="menuitemradio">
                <span class="sw" style="--c:${colorOf(ci)}"></span><span class="mn">${esc(classes[ci].name)}</span></button>`;
    }).join('')).join('') || '<div class="mnone">No class matches</div>';
}

function openBoxMenu(i, px, py) {
  const b = boxes[i];
  menuBox = i;
  const many = classes.length > MANY;
  const item = (act, label, key, cls = '') =>
    `<button data-a="${act}" class="${cls}" role="menuitem">${label}${
      key ? `<span class="k">${key}</span>` : ''}</button>`;
  boxMenu.innerHTML =
    `<div class="mh">${esc(nameOf(b[4]))} ${Math.round(b[2] - b[0])}×${Math.round(b[3] - b[1])}</div>` +
    (classes.length > 1
      ? '<div class="ml">Class</div>' +
        (many ? `<input class="mq inp" placeholder="Search ${classes.length} classes…" autocomplete="off" spellcheck="false">` : '') +
        `<div class="mlist${many ? ' scroll' : ''}">${menuClassRows()}</div>` +
        '<div class="ms"></div>'
      : '') +
    item('dup', 'Duplicate') +
    item('zoom', 'Zoom to box') +
    item('desel', 'Deselect', 'Esc') +
    '<div class="ms"></div>' +
    item('del', 'Delete box', 'Del', 'danger');

  // Show it beside the pointer, flipped to stay inside the picture area.
  $('#loupe').style.display = 'none';
  closeClassPick();
  menuVeil.hidden = false;
  boxMenu.hidden = false;
  const W = cv.width, H = cv.height, mw = boxMenu.offsetWidth, mh = boxMenu.offsetHeight;
  boxMenu.style.left = Math.max(4, px + mw + 4 > W ? px - mw : px) + 'px';
  boxMenu.style.top = Math.max(4, Math.min(py + mh + 4 > H ? py - mh : py, H - mh - 4)) + 'px';

  const q = boxMenu.querySelector('.mq');
  if (q) {
    q.oninput = () => { boxMenu.querySelector('.mlist').innerHTML = menuClassRows(); };
    q.focus({preventScroll: true});              // many classes: type straight away
  } else {
    const first = boxMenu.querySelector('button');
    if (first) first.focus({preventScroll: true});
  }
}

// One handler for every row, including class rows redrawn by the search.
boxMenu.addEventListener('click', e => {
  const btn = e.target.closest('button');
  if (!btn) return;
  e.stopPropagation();
  const a = btn.dataset.a, i = menuBox;
  closeBoxMenu();
  if (i < 0 || i >= boxes.length) return;
  if (a === 'del') {
    remember(); boxes.splice(i, 1); sel = -1; dirty = true;
  } else if (a === 'cls') {
    const c = +btn.dataset.c;
    pushRecent(c);
    if (c !== boxes[i][4]) { remember(); boxes[i][4] = c; dirty = true; classHi = c; renderClassList(); }
  } else if (a === 'dup') {
    // a copy nudged down-right so it is visible, kept inside the image
    remember(); boxes.push(shiftInside(boxes[i].slice(), 8 / viewport.s, 8 / viewport.s));
    sel = boxes.length - 1; dirty = true;
  } else if (a === 'zoom') {
    const [W2, H2] = stageSize(), bb = boxes[i];
    const s = Math.min(W2 / (bb[2] - bb[0]), H2 / (bb[3] - bb[1])) * 0.5;
    viewport.s = Math.max(0.02, Math.min(80, s));
    viewport.x = W2 / 2 - (bb[0] + bb[2]) / 2 * viewport.s;
    viewport.y = H2 / 2 - (bb[1] + bb[3]) / 2 * viewport.s;
    syncZoom();
  } else if (a === 'desel') {
    sel = -1;
  }
  renderBoxes(); render();
});

stage.addEventListener('contextmenu', e => {
  e.preventDefault();                              // never the browser's menu over the picture
  if (busy || peek || onChrome(e) || e.target.closest('#boxmenu')) return;
  const r = cv.getBoundingClientRect(), px = e.clientX - r.left, py = e.clientY - r.top;
  const [ix, iy] = toImg(px, py);
  const under = boxAt(ix, iy);
  if (!under.length) { closeBoxMenu(); return; }
  const i = under.includes(sel) ? sel : under[0];
  sel = i; classHi = boxes[i][4];
  renderBoxes(); renderClassList(); render();
  openBoxMenu(i, px, py);
});
// Any other click, scroll, Escape or frame change closes it.
document.addEventListener('mousedown', e => { if (!e.target.closest('#boxmenu')) closeBoxMenu(); }, true);
// Keys typed while the menu has focus belong to the menu, not to the frame shortcuts.
boxMenu.addEventListener('keydown', e => {
  e.stopPropagation();
  const inSearch = e.target.classList && e.target.classList.contains('mq');
  const items = [...boxMenu.querySelectorAll('button:not(.dup)')];
  const at = items.indexOf(document.activeElement);
  if (e.key === 'Escape') { e.preventDefault(); closeBoxMenu(); }
  else if (e.key === 'ArrowDown' || e.key === 'ArrowUp') {
    e.preventDefault();
    const next = inSearch ? (e.key === 'ArrowDown' ? 0 : items.length - 1)
                          : (at + (e.key === 'ArrowDown' ? 1 : -1) + items.length) % items.length;
    items[next].focus();
    items[next].scrollIntoView({block: 'nearest'});
  } else if (inSearch && e.key === 'Enter') {
    e.preventDefault();
    const hit = boxMenu.querySelector('[data-a="cls"]');
    if (hit) hit.click();
  } else if (!inSearch && (e.key === 'Delete' || e.key === 'Backspace')) {
    // typed into the search box, Backspace edits the text - it must never delete the box
    e.preventDefault(); boxMenu.querySelector('[data-a="del"]').click();
  }
});

stage.addEventListener('mouseleave', () => {
  $('#loupe').style.display = 'none';
  if (hover) { hover = null; render(); }
});

stage.addEventListener('mouseup', async e => {
  if (pan) { pan = null; idleCursor(e); return; }
  if (grab) { grab = null; boxes[sel] = clampBox(norm(boxes[sel])); renderBoxes(); render(); return; }
  if (!draw_) return;

  const d = draw_; draw_ = null;
  // A box only exists once the pointer has actually been dragged. Creating one on a bare
  // click meant every stray click on the picture left a label behind.
  const moved = Math.abs(d.cx - d.sx) > DRAG_MIN || Math.abs(d.cy - d.sy) > DRAG_MIN;
  if (moved) {
    const [x0, y0] = toImg(Math.min(d.sx, d.cx), Math.min(d.sy, d.cy));
    const [x1, y1] = toImg(Math.max(d.sx, d.cx), Math.max(d.sy, d.cy));
    const nb = clampBox([x0, y0, x1, y1, activeClass]);
    if (nb[2] - nb[0] < 1 || nb[3] - nb[1] < 1) {
      toast('That box falls outside the image', 'err');
      render(); return;
    }
    remember();
    boxes.push(nb);
    sel = boxes.length - 1; dirty = true;
    renderBoxes(); render();
  } else {
    // Just a click: select the box under it (the smallest, where they overlap), or deselect
    // on empty image. Never creates anything.
    const hit = boxAt(d.ix, d.iy)[0];
    sel = hit === undefined ? -1 : hit;
    if (sel >= 0) { classHi = boxes[sel][4]; renderClassList(); }
    renderBoxes(); render();
  }
});

/* No double-click snap: a box only ever comes from a deliberate drag. Snapping on double-click
 * dropped boxes onto whatever was near a fast pair of clicks. */

stage.addEventListener('wheel', e => {
  if (e.target.closest('#boxmenu')) return;       // the menu scrolls its own list
  e.preventDefault();
  const r = cv.getBoundingClientRect(), px = e.clientX - r.left, py = e.clientY - r.top;
  const [ix, iy] = toImg(px, py);
  viewport.s = Math.max(0.05, Math.min(80, viewport.s * (e.deltaY < 0 ? 1.18 : 1 / 1.18)));
  viewport.x = px - ix * viewport.s; viewport.y = py - iy * viewport.s;
  render(); syncZoom(); loupe(px, py);
}, {passive: false});

/* ---------------------------------------------------------------- panels */
/* Every change to the box list goes through here first, so undo works everywhere without
 * each call site having to remember it. */
function remember() {
  past.push(boxes.map(b => b.slice()));
  if (past.length > 80) past.shift();
  future.length = 0;
  syncUndo();
}

function syncUndo() {
  const u = $('#undo'), r = $('#redo');
  if (u) u.disabled = !past.length;
  if (r) r.disabled = !future.length;
}

function undo() {
  if (!past.length) { toast('Nothing to undo'); return; }
  future.push(boxes.map(b => b.slice()));
  boxes = past.pop();
  sel = -1; dirty = true;
  syncUndo(); renderBoxes(); render();
}

function redo() {
  if (!future.length) { toast('Nothing to redo'); return; }
  past.push(boxes.map(b => b.slice()));
  boxes = future.pop();
  sel = -1; dirty = true;
  syncUndo(); renderBoxes(); render();
}

// The open frame's row follows the boxes on screen, so changing a box's class recolours it at once.
function syncCurRow() {
  const f = frames.find(x => x.name === cur);
  if (!f || f.status === 'deleted') return;
  f.classes = Array.from(new Set(boxes.map(b => b[4]))).sort((a, b) => a - b);
  f.boxes = boxes.length;
  const el = [...document.querySelectorAll('#frames .fr')].find(d => d.dataset.n === cur);
  if (!el) return;
  el.outerHTML = frameRow(f);
  const fresh = [...document.querySelectorAll('#frames .fr')].find(d => d.dataset.n === cur);
  if (fresh) fresh.onclick = () => openFrame(cur);
}

/* Two different questions, and they need different thresholds.
 *
 *   1. Is anything there at all?        -> area. An open class like aerial_object only has
 *                                          to clear this; being small is the whole point of it.
 *   2. Can you tell WHICH thing it is?  -> the 20 px separability cliff, measured on this
 *                                          camera: under 20 px on the longest side, drone and
 *                                          bird classify at 67-69%, a coin flip. A named class
 *                                          below the cliff is a guess, and it collides with an
 *                                          identical box carrying the opposite label.
 *
 * Crops are taken at native 2592 scale, so box pixels are sensor pixels and the cliff applies
 * directly. Open-class names are matched rather than indexed, so reordering classes is safe. */
const AREA_FLOOR = 100, AREA_BAND = 20, MAX_RATIO = 5, CLIFF_PX = 20, NOISE_AREA = 16;
const OPEN_CLASS = /^(aerial[ _-]?object|object|unknown|unsure|unidentified)$/i;
function boxVerdict(b) {
  const w = Math.abs(b[2] - b[0]), h = Math.abs(b[3] - b[1]);
  const a = w * h, lo = Math.max(w, h);
  const r = lo / Math.max(Math.min(w, h), 0.1);
  const named = !OPEN_CLASS.test(nameOf(b[4]) || '');
  if (r > MAX_RATIO) return {k: 'thin', a, lo, t: `${r.toFixed(1)}:1 — a wire or an edge, not an object. Delete this box; it is not a reason to reject the frame`};
  if (named && lo < CLIFF_PX) return {k: 'cliff', a, lo,
    t: `${Math.round(lo)} px on the longest side — under the ${CLIFF_PX} px separability cliff, `
     + `where drone and bird are only 67% separable on average. This box will be collapsed to `
     + `aerial_object by default when the dataset is built. Keep "${nameOf(b[4])}" only if the `
     + `shape genuinely reads — a wing, a tail, a taper. If you are arguing with yourself, it is `
     + `an aerial_object.`};
  // An open class has no size floor - being too small to name is the reason it exists. The only
  // question left is whether anything is physically there, and that is contrast, not size.
  if (!named) return a < NOISE_AREA
    ? {k: 'low', a, lo, t: `${Math.round(a)} px² — at this size check it is a real object and not sensor noise before keeping it`}
    : {k: 'ok',  a, lo, t: `${Math.round(a)} px² — fine for an open class; it only has to be really there`};
  if (a < AREA_FLOOR - AREA_BAND) return {k: 'low',  a, lo, t: `${Math.round(a)} px² — under the floor, nothing to see. Reject the frame (R)`};
  if (a < AREA_FLOOR + AREA_BAND) return {k: 'edge', a, lo, t: `${Math.round(a)} px² — borderline. If you had to squint, reject the frame (R)`};
  return {k: 'ok', a, lo, t: `${Math.round(a)} px² — big enough for a shape`};
}

function renderBoxes() {
  if (pendingCopy && !boxes.some(b => pendingCopy.refs.has(b))) { pendingCopy = null; showCopyBar(); }
  syncCurRow();
  if (cands.length) renderCands();               // a box added, moved or deleted changes which are taken
  $('#bcount').textContent = boxes.length || '';
  // "too small to name" and "not an object" look alike but need opposite actions, so they
  // are counted and worded separately. A thin box is the labeller's mistake, not a reject.
  const v    = boxes.map(boxVerdict);
  const low  = v.filter(x => x.k === 'low').length;
  const thin = v.filter(x => x.k === 'thin').length;
  const clf  = v.filter(x => x.k === 'cliff').length;
  const msg = [];
  if (clf)  msg.push(`${clf} box${clf > 1 ? 'es are' : ' is'} under ${CLIFF_PX} px — collapsed to aerial_object by default. Keep the name only where the shape reads`);
  if (low)  msg.push(`${low} box${low > 1 ? 'es' : ''} too small to name — reject the frame (R)`);
  if (thin) msg.push(`${thin} box${thin > 1 ? 'es are' : ' is'} thinner than 1:5 — that is a wire or an edge, delete the box`);
  $('#boxwarn').className = msg.length ? 'boxwarn on' : 'boxwarn';
  $('#boxwarn').innerHTML = msg.map(esc).join('<br>');
  const openCls = openClassId();
  $('#boxes').innerHTML = boxes.length ? boxes.map((b, i) => {
    const v = boxVerdict(b);
    const chip = v.k === 'cliff' ? `${Math.round(v.lo)}px&rarr;obj` : Math.round(v.a);
    // the "→obj" chip is also the fix: click it to make this box the open class
    if (v.k === 'cliff') {
      const tip = openCls >= 0
        ? `Click to change this box to ${nameOf(openCls)}. ${v.t}`
        : `No aerial_object class in this folder - add it under Classes to switch boxes to it. ${v.t}`;
      return `<div class="bx${i === sel ? ' sel' : ''}" data-i="${i}" style="--c:${colorOf(b[4])}">
       <i></i>
       <span class="bn">${esc(nameOf(b[4]))}</span>
       <span class="sz">${Math.round(b[2] - b[0])}×${Math.round(b[3] - b[1])}</span>
       ${openCls >= 0
         ? `<button type="button" class="vd cliff tofix" title="${esc(tip)}" aria-label="Change this box to ${esc(nameOf(openCls))}">${chip}</button>`
         : `<span class="vd cliff" title="${esc(tip)}">${chip}</span>`}
       <button class="x" title="Remove">×</button>
     </div>`;
    }
    return `<div class="bx${i === sel ? ' sel' : ''}" data-i="${i}" style="--c:${colorOf(b[4])}">
       <i></i>
       <span class="bn">${esc(nameOf(b[4]))}</span>
       <span class="sz">${Math.round(b[2] - b[0])}×${Math.round(b[3] - b[1])}</span>
       <span class="vd ${v.k}" title="${esc(v.t)}">${chip}</span>
       <button class="x" title="Remove">×</button>
     </div>`; }).join('')
    : '<div class="empty">No boxes. Click the target, or drag to draw one.</div>';
  $('#boxes').querySelectorAll('.bx').forEach(el => {
    const i = +el.dataset.i;
    el.onclick = () => { sel = i; classHi = boxes[i][4]; renderBoxes(); renderClassList(); render(); };
    el.querySelector('.x').onclick = e => {
      e.stopPropagation();
      remember();
      boxes.splice(i, 1); sel = -1; dirty = true; renderBoxes(); render();
    };
    const fix = el.querySelector('.tofix');
    if (fix) fix.onclick = e => {
      e.stopPropagation();                         // only the class changes, nothing is selected
      const to = openClassId(), from = boxes[i][4];
      if (to < 0 || from === to) return;
      remember();
      boxes[i][4] = to; dirty = true;
      renderBoxes(); render();
      toast(`${nameOf(from)} → ${nameOf(to)}`, 'ok');
    };
  });
}

// The dataset's open class - "aerial_object", or another name for "don't know what it is".
// An exact aerial_object wins over the looser names; -1 when the folder has none.
function openClassId() {
  const exact = classes.findIndex(c => /^aerial[ _-]?object$/i.test(c.name));
  return exact >= 0 ? exact : classes.findIndex(c => OPEN_CLASS.test(c.name));
}

/* How a candidate relates to the boxes already on the frame:
 *   same    - a box with the same edges (within 1 px), e.g. the candidate was just accepted.
 *             Disabled: accepting again would only stack a duplicate on the target.
 *   replace - a box on the same target (overlap 50%+) with a different fit. Clicking puts the
 *             candidate's edges on THAT box, keeping its class - the usual reason to run AI
 *             assist on a labelled frame is a tighter box than the one drawn by hand.
 *   null    - nothing there yet: clicking adds a box. */
const SAME_PX = 1, REPLACE_IOU = 0.5;
function iouBox(a, b) {
  const ix = Math.max(0, Math.min(a[2], b[2]) - Math.max(a[0], b[0]));
  const iy = Math.max(0, Math.min(a[3], b[3]) - Math.max(a[1], b[1]));
  const inter = ix * iy;
  const u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter;
  return u > 0 ? inter / u : 0;
}
function candRelation(c) {
  let best = null;
  boxes.forEach((b, j) => {
    const v = iouBox(c.box, b);
    if (!best || v > best.iou) best = {j, iou: v};
  });
  if (!best) return null;
  const b = boxes[best.j];
  if ([0, 1, 2, 3].every(k => Math.abs(c.box[k] - b[k]) <= SAME_PX)) return {...best, kind: 'same'};
  if (best.iou >= REPLACE_IOU) return {...best, kind: 'replace'};
  return null;
}
const boxSize = b => `${Math.round(b[2] - b[0])}×${Math.round(b[3] - b[1])}`;
const boxArea = b => (b[2] - b[0]) * (b[3] - b[1]);

/* Candidate order - the user's choice, kept in this browser:
 *   name  - class (or finder, for unnamed finds) A→Z, best score first within a name. Default.
 *   score - best first.   size - largest box first.
 *   mine  - the names typed in #candprio first, in that order; a name matches a class
 *           (drone, bird…) or a finder (model, coco, motion, dark, bright). The rest follow A→Z. */
let candSort = localStorage.getItem('dl-candsort') || 'name';
let candPrio = localStorage.getItem('dl-candprio') ?? 'drone, bird, motion';
const candName = c => (c.label || c.src || '').toLowerCase();
function sortCands() {
  if (!cands.length) return;
  const hi = cands[candHi];
  const prio = candPrio.split(',').map(t => t.trim().toLowerCase()).filter(Boolean);
  const rank = c => { const i = prio.findIndex(t => t === candName(c) || t === c.src); return i < 0 ? prio.length : i; };
  const byName = (a, b) => candName(a).localeCompare(candName(b));
  const byScore = (a, b) => b.score - a.score;
  const cmp = {
    name: (a, b) => byName(a, b) || byScore(a, b),
    score: (a, b) => byScore(a, b) || byName(a, b),
    size: (a, b) => boxArea(b.box) - boxArea(a.box) || byScore(a, b),
    mine: (a, b) => rank(a) - rank(b) || byName(a, b) || byScore(a, b),
  }[candSort] || ((a, b) => byName(a, b) || byScore(a, b));
  cands.sort(cmp);
  candHi = hi ? cands.indexOf(hi) : -1;
}
function renderCandSort() {
  $('#candsort').querySelectorAll('button').forEach(b => {
    const on = b.dataset.s === candSort;
    b.classList.toggle('on', on); b.setAttribute('aria-checked', on);
  });
  $('#candprio').hidden = candSort !== 'mine';
  $('#candprio').value = candPrio;
}
$('#candsort').addEventListener('click', e => {
  const b = e.target.closest('button'); if (!b) return;
  candSort = b.dataset.s; localStorage.setItem('dl-candsort', candSort);
  renderCandSort(); sortCands(); renderCands(); render();
  if (candSort === 'mine') $('#candprio').focus();
});
$('#candprio').addEventListener('input', e => {
  candPrio = e.target.value; localStorage.setItem('dl-candprio', candPrio);
  sortCands(); renderCands(); render();
});
$('#candprio').addEventListener('keydown', e => { if (e.key === 'Enter' || e.key === 'Escape') e.target.blur(); });
renderCandSort();

function renderCands() {
  $('#ccount').textContent = cands.length || '';
  $('#cands').innerHTML = cands.length ? cands.map((c, i) => {
    const r = candRelation(c);
    let tip = 'Click to add as a new box', tag = '';
    if (r && r.kind === 'same') {
      const b = boxes[r.j];
      tip = `Already boxed — box ${r.j + 1} (${nameOf(b[4])}, ${boxSize(b)}) has these exact edges.`;
      tag = '<span class="tk">✓ boxed</span>';
    } else if (r) {
      const b = boxes[r.j], fit = boxArea(c.box) < boxArea(b) ? 'tighter' : 'looser';
      tip = `Same target as box ${r.j + 1} (${nameOf(b[4])}, ${boxSize(b)}, ${Math.round(r.iou * 100)}% overlap). ` +
            `Click to replace it with this ${fit} ${boxSize(c.box)} box — its class is kept. Ctrl+Z undoes it.`;
      tag = `<span class="rp">⇄ ${fit}</span>`;
    }
    return `<div class="cd${i === candHi ? ' hi' : ''}${r && r.kind === 'same' ? ' taken' : ''}${
                 r && r.kind === 'replace' ? ' repl' : ''}" data-i="${i}"
                 title="${esc(tip)}"${r && r.kind === 'same' ? ' aria-disabled="true"' : ''}>
       <span class="tag ${c.src}">${c.src}</span>
       ${c.label ? `<b class="cl">${esc(c.label)}</b>` : ''}
       <span>${boxSize(c.box)}</span>
       ${tag}
       <span class="at">${c.score}</span>
     </div>`; }).join('')
    : '<div class="empty">Nothing proposed on this frame.</div>';
  $('#cands').querySelectorAll('.cd').forEach(el => {
    const i = +el.dataset.i;
    el.onmouseenter = () => { candHi = i; render(); };
    el.onclick = () => {
      const c = cands[i], b = c.box, r = candRelation(c);
      if (r && r.kind === 'same') return;        // identical box already there
      if (r) {                                   // same target, better fit: move that box
        const old = boxes[r.j];
        remember();
        boxes[r.j] = [b[0], b[1], b[2], b[3], old[4]];
        sel = r.j; dirty = true;
        renderBoxes(); render();
        toast(`Box ${r.j + 1} ${boxSize(old)} → ${boxSize(b)}, still ${nameOf(old[4])}`, 'ok');
        return;
      }
      // a model's class goes to the class of the same name, if this dataset has one;
      // otherwise (and for motion/contrast finds) to the class you are drawing in
      const same = c.label && classes.find(k => k.name.toLowerCase() === c.label.toLowerCase());
      const cls = same ? same.id : activeClass;
      remember();
      boxes.push([b[0], b[1], b[2], b[3], cls]);
      sel = boxes.length - 1; dirty = true;
      renderBoxes(); render();
      toast(`Accepted as ${nameOf(cls)}`, 'ok');
    };
  });
}

/* ---------------------------------------------------------------- copy labels
 * Near-duplicate frames - the same scene with one thing moved - can take another frame's labels
 * instead of being boxed from scratch. The copy is never final on its own: copied boxes are drawn
 * dashed and a bar asks to Keep or Undo. Until then the frame cannot be left, so an unchecked
 * copy is never saved by accident; saving counts as keeping. If this frame already has boxes the
 * copied ones are added, and any that duplicate a box already here are skipped. */

function copyPending() {
  if (!pendingCopy) return false;
  toast('Keep or undo the copied labels first — Enter keeps, Esc undoes', 'err');
  const bar = $('#copybar');
  bar.classList.remove('flash'); void bar.offsetWidth; bar.classList.add('flash');
  return true;
}

function showCopyBar() {
  const bar = $('#copybar');
  bar.hidden = !pendingCopy;
  if (!pendingCopy) return;
  const {n, dup, from} = pendingCopy;
  bar.querySelector('.cbt').textContent =
    `${n} box${n === 1 ? '' : 'es'} copied from ${shortName(from, 16, 6)}` +
    (dup ? ` (${dup} already here, skipped)` : '') + ' — adjust if needed, then';
  bar.title = `Copied from ${from}`;
}

async function copyFrom(src) {
  if (!cur || !src || src === cur) return;
  if (copyPending()) return;
  closeCopyPick();
  let d;
  try { d = await api(`/api/label?folder=${encodeURIComponent(folder)}&name=${encodeURIComponent(src)}`); }
  catch (e) { toast('Copy failed: ' + e.message, 'err'); return; }
  if (!d.boxes.length) { toast(`${src} has no labels to copy`, 'err'); return; }
  // same folder means the same frame size; scale anyway, so a stray odd size cannot misplace boxes
  const sx = iw / d.w, sy = ih / d.h, add = [];
  let dup = 0;
  for (const b of d.boxes) {
    const nb = clampBox([b.x0 * sx, b.y0 * sy, b.x1 * sx, b.y1 * sy, b.cls]);
    if (boxes.some(e => iouBox(e, nb) >= 0.9)) { dup++; continue; }
    add.push(nb);
  }
  if (!add.length) {
    toast(dup === 1 ? `The box from ${src} is already on this frame` : `All ${dup} boxes from ${src} are already on this frame`);
    return;
  }
  const before = boxes.map(b => b.slice());
  remember();
  boxes.push(...add);
  pendingCopy = {from: src, refs: new Set(add), before, wasDirty: dirty, n: add.length, dup};
  sel = -1; dirty = true;
  renderBoxes(); render(); showCopyBar();
}

function keepCopy() {
  if (!pendingCopy) return;
  pendingCopy = null; showCopyBar(); render();
  toast('Copied labels kept — save (S) or move on to save them', 'ok');
}

function undoCopy() {
  if (!pendingCopy) return;
  const {before, wasDirty} = pendingCopy;
  pendingCopy = null;
  remember();
  boxes = before.map(b => b.slice());
  sel = -1; dirty = wasDirty;
  renderBoxes(); render(); showCopyBar();
  toast('Copy undone — the frame is as it was');
}

function copyPrevious() {
  if (!cur) return;
  if (!curNeighbours.prev) { toast('This is the first frame of the folder — there is no previous frame'); return; }
  copyFrom(curNeighbours.prev);
}

$('#copykeep').onclick = keepCopy;
$('#copyundo').onclick = undoCopy;

/* the picker: previous frame, or any frame in this folder found by name */
let copyHits = [], copyHi = -1, copyTimer = 0;
async function openCopyPick() {
  if (!cur || copyPending()) return;
  closeClassPick(); closeAiPick(); closeBoxMenu();
  const pop = $('#copy-pop');
  const prev = curNeighbours.prev;
  pop.innerHTML = `
    <div class="cpsec">Copy labels into this frame</div>
    <div class="copyrow prevrow off" id="copy-prev" role="button" tabindex="-1">
      <span class="ait">Previous frame <kbd>P</kbd></span>
      <span class="ais">${prev ? 'checking…' : 'This is the first frame of the folder — there is no previous frame'}</span>
    </div>
    <div class="cpsec">Or a frame by name</div>
    <input id="copy-q" class="inp" placeholder="Search frames in this folder…" autocomplete="off" spellcheck="false">
    <div id="copy-list"><div class="cpnone">Type part of a file name</div></div>`;
  pop.hidden = false;
  $('#copylb').setAttribute('aria-expanded', 'true');
  $('#copy-q').oninput = () => { clearTimeout(copyTimer); copyTimer = setTimeout(searchCopy, 200); };
  $('#copy-q').onkeydown = copyKeys;
  $('#copy-q').focus();
  if (prev) {
    // how many boxes the previous frame has decides whether copying it means anything
    try {
      const d = await api(`/api/label?folder=${encodeURIComponent(folder)}&name=${encodeURIComponent(prev)}`);
      const row = $('#copy-prev');
      if (!row) return;
      const n = d.boxes.length;
      row.classList.toggle('off', !n);
      row.title = prev;
      row.querySelector('.ais').textContent = n
        ? `${shortName(prev, 18, 6)} · ${n} box${n === 1 ? '' : 'es'}`
        : `${shortName(prev, 18, 6)} has no labels to copy`;
      if (n) row.onclick = () => copyFrom(prev);
    } catch { /* the search still works */ }
  }
}
function closeCopyPick() {
  const pop = $('#copy-pop');
  if (pop.hidden) return;
  const had = pop.contains(document.activeElement);
  pop.hidden = true; pop.innerHTML = '';
  $('#copylb').setAttribute('aria-expanded', 'false');
  if (had) $('#copylb').focus({preventScroll: true});
}
async function searchCopy() {
  const q = ($('#copy-q') || {}).value || '';
  const list = $('#copy-list');
  if (!list) return;
  if (!q.trim()) { copyHits = []; list.innerHTML = '<div class="cpnone">Type part of a file name</div>'; return; }
  try {
    const r = await api(`/api/frames?folder=${encodeURIComponent(folder)}&status=all&per=30&page=1&q=${encodeURIComponent(q)}`);
    copyHits = r.items.filter(f => f.name !== cur);
    copyHi = copyHits.findIndex(f => f.boxes > 0);
    renderCopyHits(r.total - (r.items.length - copyHits.length));
  } catch (e) { list.innerHTML = `<div class="cpnone">Search failed: ${esc(e.message)}</div>`; }
}
function renderCopyHits(total) {
  const list = $('#copy-list');
  list.innerHTML = copyHits.length ? copyHits.map((f, i) => {
    const ok = f.boxes > 0;
    return `<div class="copyrow${ok ? '' : ' off'}${i === copyHi ? ' hi' : ''}" data-i="${i}" title="${esc(f.name)}${ok ? '' : ' — no labels to copy'}">
      <span class="ait">${esc(shortName(f.name, 22, 6))}</span>
      <span class="ais">${ok ? `${f.boxes} box${f.boxes === 1 ? '' : 'es'} · ${f.classes.map(nameOf).join(', ')}` : 'no labels'}</span></div>`;
  }).join('') + (total > copyHits.length ? `<div class="cpnone">${total - copyHits.length} more — type more of the name</div>` : '')
    : '<div class="cpnone">No frame in this folder matches</div>';
  list.querySelectorAll('.copyrow').forEach(r => {
    const f = copyHits[+r.dataset.i];
    if (f.boxes > 0) r.onclick = () => copyFrom(f.name);
  });
}
function copyKeys(e) {
  e.stopPropagation();
  const ok = copyHits.map((f, i) => f.boxes > 0 ? i : -1).filter(i => i >= 0);
  if (e.key === 'Escape') { e.preventDefault(); closeCopyPick(); }
  else if (e.key === 'Enter') { e.preventDefault(); if (copyHi >= 0) copyFrom(copyHits[copyHi].name); }
  else if ((e.key === 'ArrowDown' || e.key === 'ArrowUp') && ok.length) {
    e.preventDefault();
    const at = ok.indexOf(copyHi), d = e.key === 'ArrowDown' ? 1 : -1;
    copyHi = ok[(at + d + ok.length) % ok.length];
    renderCopyHits(copyHits.length);
    const hi = $('#copy-list .copyrow.hi'); if (hi) hi.scrollIntoView({block: 'nearest'});
  }
}
$('#copylb').onclick = () => $('#copy-pop').hidden ? openCopyPick() : closeCopyPick();
document.addEventListener('mousedown', e => { if (!e.target.closest('.copypick')) closeCopyPick(); }, true);

// Does this frame still belong to the tab being reviewed?
const belongsHere = f => status_ === 'all' || f.status === status_;
// The frame after the open one in the list, by name - so "open the next one" still finds it
// when other frames drop out of the list in the meantime.
const nextNameOf = name => {
  const i = frames.findIndex(x => x.name === name);
  return i >= 0 ? (frames[i + 1] || {}).name || null : null;
};

// quiet: no toast (saving on the way to another frame). follow: when the save takes the frame
// out of this tab, open the one after it - for an explicit save (S); a save made while moving
// on already has its destination.
async function save(quiet, follow = !quiet) {
  if (!cur) return;
  const payload = boxes.map(b => ({x0: b[0], y0: b[1], x1: b[2], y1: b[3], cls: b[4]}));
  try {
    const r = await post('/api/label', {folder, name: cur, boxes: payload});
    dirty = false;
    if (pendingCopy) { pendingCopy = null; showCopyBar(); render(); }   // saving = keeping the copy
    const f = frames.find(x => x.name === cur);
    if (f) {
      f.boxes = r.boxes;
      // a deleted frame stays deleted and a rejected one stays rejected: saving changes labels,
      // and for a deleted frame the state a restore brings back
      if (f.status === 'deleted') f.was = r.boxes ? 'annotated' : 'null';
      else if (f.status !== 'rejected') f.status = r.boxes ? 'annotated' : 'null';
      f.classes = Array.from(new Set(boxes.map(b => b[4]))).sort((a, b) => a - b);
      if (!belongsHere(f)) {
        // e.g. a Null frame that now has boxes is annotated: it leaves the Null list now,
        // not at some later reload where a whole run of frames would vanish at once
        const idx = frames.indexOf(f), after = (frames[idx + 1] || {}).name || null;
        frames.splice(idx, 1);
        total = Math.max(0, total - 1);
        renderFrameList();
        if (!quiet) toast(r.boxes ? `Saved ${r.boxes} box(es) — no longer ${STATUS_LABEL[status_] || status_}` : 'Saved as null', 'ok');
        if (follow && f.name === cur) await followTab(f.name, idx, after);
        refreshFolderCounts().catch(() => {});
        return;
      }
      renderFrameList();
    }
    if (!quiet) toast(r.boxes ? `Saved ${r.boxes} box(es)` : 'Saved as null', 'ok');
  } catch (e) { toast('Save failed: ' + e.message, 'err'); }
}

/* ---- what AI assist runs: everything, your model, COCO, or imaging alone. An option that cannot
 * run says why, in its own label, and cannot be picked. The choice is remembered. */
let aiSources = {model: {ok: false, why: ''}, coco: {ok: false, why: ''}};
let aiUse = (() => { try { return localStorage.getItem('dl-aisrc') || 'all'; } catch { return 'all'; } })();

// "drone_camera_model_v16-day.pt" -> "drone_camera…-day.pt": start, "…", end, extension
function shortName(n, head = 12, tail = 4) {
  if (!n) return '';
  const dot = n.lastIndexOf('.');
  const base = dot > 0 ? n.slice(0, dot) : n, ext = dot > 0 ? n.slice(dot) : '';
  return base.length <= head + tail + 1 ? n : `${base.slice(0, head)}…${base.slice(-tail)}${ext}`;
}

function aiOptions() {
  const m = aiSources.model, c = aiSources.coco;
  return [
    {v: 'all', label: 'All sources', ok: true,
     sub: 'Your model, COCO, motion and contrast · model finds first'},
    {v: 'model', label: m.ok ? `Your model · ${shortName(m.name)}` : 'Your model', ok: m.ok,
     full: m.name, sub: m.ok ? (m.from === 'given' ? 'Given with --model' : 'From model/') : m.why},
    {v: 'coco', label: 'COCO default', ok: c.ok,
     sub: c.ok ? `General YOLO11, 80 classes, no drone${c.downloaded ? '' : ' · downloads ~40 MB once'}` : c.why},
    {v: 'imaging', label: 'Imaging only', ok: true, sub: 'No model: motion between frames, local contrast'},
  ];
}

let aiHi = 0;
function renderAiSources() {
  const opts = aiOptions();
  if (!opts.some(o => o.v === aiUse && o.ok)) aiUse = 'all';
  const now = opts.find(o => o.v === aiUse);
  // the button: what runs, shortened; the full story on hover
  $('#aisrc .aisl').textContent = now.v === 'model' ? shortName(aiSources.model.name, 8, 4) : now.label;
  $('#aisrc').title = `AI assist runs: ${now.label}${now.full ? ` (${now.full})` : ''} - ${now.sub}`;
  $('#aisrc-pop').innerHTML = '<div class="cpsec">AI assist runs</div>' + opts.map((o, i) =>
    `<div class="airow${o.v === aiUse ? ' cur' : ''}${i === aiHi ? ' hi' : ''}${o.ok ? '' : ' off'}" role="option"
          data-v="${o.v}" aria-selected="${o.v === aiUse}" aria-disabled="${!o.ok}"
          title="${esc(o.full ? `${o.full} - ${o.sub}` : o.sub)}">
       <span class="ait">${esc(o.label)}</span><span class="ais">${esc(o.sub)}</span></div>`).join('') +
    (modelList.length > 1 ? `<div class="cpsec mfsec">Your model file <span class="n">${modelList.length}</span></div>
      <div class="mflist">${modelList.map(m =>
        `<button type="button" class="mfrow${m.current ? ' cur' : ''}" data-m="${esc(m.name)}"
                 title="${esc(m.name)} · ${(m.size / 1e6).toFixed(0)} MB · ${new Date(m.mtime * 1000).toLocaleString()}">
           <span class="mfr">${m.current ? '●' : ''}</span><span class="mfn">${esc(m.name)}</span>
           <span class="mfs">${(m.size / 1e6).toFixed(0)} MB</span></button>`).join('')}</div>` : '');
  $('#aisrc-pop').querySelectorAll('.airow').forEach(r => r.onclick = () => pickAiSource(r.dataset.v));
  $('#aisrc-pop').querySelectorAll('.mfrow').forEach(b => b.onclick = () => pickModelFile(b.dataset.m));
  const cur = $('#aisrc-pop .mfrow.cur');
  if (cur && !$('#aisrc-pop').hidden) cur.scrollIntoView({block: 'nearest'});
}

/* ---- which .pt "Your model" runs. Every .pt in model/ is listed (natural name order); the
 * server starts on the first. The pick is remembered in this browser and re-applied on load. */
let modelList = [];
async function loadModelList() {
  try { modelList = (await api('/api/models')).models || []; } catch { modelList = []; }
}
async function pickModelFile(name, quiet) {
  try {
    const r = await post('/api/model', {name});
    aiSources = r.sources || aiSources;
    try { localStorage.setItem('dl-model', name); } catch {}
    await loadModelList();
    renderAiSources(); renderModelBadge();
    if (!quiet) toast(`AI assist model: ${name} - loads on the next run`, 'ok');
  } catch (e) { if (!quiet) toast('Could not switch model: ' + e.message, 'err'); }
}
function renderModelBadge() {
  const sm = aiSources.model;
  $('#modelbadge').textContent = sm.ok ? `model: ${shortName(sm.name)}` : 'no model in model/';
  $('#modelbadge').title = sm.ok
    ? `AI assist uses ${sm.name} (${sm.from === 'given' ? 'given with --model / LABELLER_MODEL' : 'from model/'}). Change it beside AI assist.`
    : `Your model: ${sm.why}. COCO and imaging still work - pick them beside AI assist.`;
  $('#modelbadge').classList.toggle('ok', !!sm.ok);
  $('#modelbadge').classList.toggle('coco', false);
}
function pickAiSource(v) {
  const o = aiOptions().find(x => x.v === v);
  if (!o || !o.ok) return;                       // a greyed-out option says why, and stays shut
  aiUse = v;
  try { localStorage.setItem('dl-aisrc', aiUse); } catch {}
  closeAiPick(); renderAiSources();
}
async function openAiPick() {
  closeClassPick(); closeBoxMenu();
  await loadModelList();                         // a .pt dropped into model/ shows up here
  aiHi = Math.max(0, aiOptions().findIndex(o => o.v === aiUse));
  renderAiSources();
  $('#aisrc-pop').hidden = false;
  $('#aisrc').setAttribute('aria-expanded', 'true');
  $('#aisrc-pop').focus();
}
function closeAiPick() {
  const pop = $('#aisrc-pop');
  if (pop.hidden) return;
  const hadFocus = pop.contains(document.activeElement);
  pop.hidden = true;
  $('#aisrc').setAttribute('aria-expanded', 'false');
  if (hadFocus) $('#aisrc').focus({preventScroll: true});
}
$('#aisrc').onclick = () => $('#aisrc-pop').hidden ? openAiPick() : closeAiPick();
$('#aisrc-pop').addEventListener('keydown', e => {
  e.stopPropagation();                           // keys belong to the list while it is open
  if (e.target.closest && e.target.closest('.mfrow') && e.key !== 'Escape') return;   // model buttons: Enter/Space click them
  const opts = aiOptions();
  if (e.key === 'ArrowDown' || e.key === 'ArrowUp') {
    e.preventDefault();
    const d = e.key === 'ArrowDown' ? 1 : -1;
    for (let k = 1; k <= opts.length; k++) {     // skip the options that cannot run
      const j = (aiHi + d * k + opts.length * 4) % opts.length;
      if (opts[j].ok) { aiHi = j; break; }
    }
    renderAiSources();
  } else if (e.key === 'Enter' || e.key === ' ') {
    e.preventDefault(); pickAiSource(opts[aiHi].v);
  } else if (e.key === 'Escape') {
    e.preventDefault(); closeAiPick();
  }
});
document.addEventListener('mousedown', e => { if (!e.target.closest('.aipick')) closeAiPick(); }, true);

async function runAI() {
  if (!cur) return;
  const cocoFirst = (aiUse === 'all' || aiUse === 'coco') && aiSources.coco.ok && !aiSources.coco.downloaded;
  toast(cocoFirst ? 'Running the detectors… first COCO use downloads its weights (~40 MB, once)'
                  : 'Running the detectors…');
  try {
    const r = await post('/api/ai', {folder, name: cur, use: aiUse});
    if (cocoFirst) api('/api/state').then(s => { aiSources = s.sources || aiSources; renderAiSources(); }).catch(() => {});
    cands = r.candidates; candHi = -1;
    sortCands(); renderCands(); render();
    (r.notes || []).forEach(n => toast(n, 'err'));
    if (!cands.length) toast('Nothing proposed on this frame', 'err');
  } catch (e) { toast('AI assist failed: ' + e.message, 'err'); }
}

/* ---------------------------------------------------------------- buttons */
$('#back').onclick = async () => {
  if (copyPending()) return;
  if (dirty) await save(true);
  await refreshFolderCounts();
  await loadFrames();
  setView('gallery');
};
$('#prev').onclick = () => step(-1);
$('#next').onclick = () => step(1);
$('#save').onclick = () => save();
$('#ai').onclick = runAI;
const ENH_NAME = ['off', 'CLAHE contrast', 'high pass - faint objects on a smooth sky'];
$('#enh').onclick = () => {
  enhance = (enhance + 1) % 3;                   // off -> CLAHE -> high pass -> off
  $('#enh').classList.toggle('on', !!enhance);
  $('#enh').classList.toggle('hp', enhance === 2);
  $('#enh').title = `View: ${ENH_NAME[enhance]} (E) - for looking only`;
  if (enhance) toast(`View: ${ENH_NAME[enhance]}`);
  const next = new Image();
  next.onload = () => { img = next; render(); };
  next.src = imgUrl(cur);
};
/* After an action that can take the open frame out of the tab being reviewed (Reject in the
 * Null tab, Mark null in Unassigned, Reject on a Deleted frame...), re-read the list. If the
 * frame has left, the one that took its place opens - reviewing a tab means working through
 * it. A frame that still belongs (Mark null inside Rejected or Deleted) just stays. */
async function followTab(name, i, nextName) {
  if (status_ === 'all') return;
  await loadFrames();
  if (frames.some(f => f.name === name)) { renderFrameList(); return; }
  if (!frames.length) { setView('gallery'); toast('Nothing left in this tab'); return; }
  // the frame that came after it, by name; only if that one has gone too, the same position
  const want = nextName && frames.find(f => f.name === nextName);
  await openFrame(want ? want.name : frames[Math.min(Math.max(i, 0), frames.length - 1)].name, true);
}

$('#blank').onclick = async () => {
  if (!cur) return;
  const name = cur, i = frames.findIndex(f => f.name === name), after = nextNameOf(name);
  remember(); boxes = []; sel = -1; dirty = true; renderBoxes(); render();
  await save(false, false);
  refreshFolderCounts().catch(() => {});
  await followTab(name, i, after);
};
// Icon-only toolbar buttons: the label lives in data-tip (shown on hover and focus) and in
// aria-label (read by screen readers); both change together.
function setTip(sel, text) {
  const el = $(sel);
  el.dataset.tip = text;
  el.setAttribute('aria-label', text.split(' · ')[0]);
}
// The button says what the frame IS once rejected, not only by its colour.
function showRejected(on) {
  $('#reject').classList.toggle('on', on);
  $('#reject span').textContent = on ? 'Rejected' : 'Reject';
  setTip('#reject', on ? 'Rejected · click to un-reject · R' : 'Reject this frame · R');
}
$('#reject').onclick = async () => {
  if (!cur || copyPending()) return;
  const name = cur, i = frames.findIndex(x => x.name === name), after = nextNameOf(name);
  const on = $('#reject').classList.contains('on');
  const gone = $('#del').classList.contains('restore');        // the open frame is deleted
  if (dirty) await save(true, false);
  const f = frames.find(x => x.name === name);
  if (gone && !on) {
    // Rejecting a deleted frame moves it from Deleted to Rejected in one step: restored from
    // the bin, then rejected - otherwise it would sit in both.
    await post('/api/untrash', {folder, names: [name]});
    await post('/api/status', {folder, names: [name], status: 'rejected'});
    showDeleted(false); showRejected(true);
    if (f) f.status = 'rejected';
    toast('Moved from Deleted to Rejected', 'ok');
  } else {
    await post('/api/status', {folder, names: [name], status: on ? 'unrejected' : 'rejected'});
    showRejected(!on);
    if (f) {
      f[f.status === 'deleted' ? 'was' : 'status'] =
        on ? (f.boxes ? 'annotated' : 'unassigned') : 'rejected';
    }
    toast(on ? 'Un-rejected' : 'Rejected', 'ok');
  }
  renderFrameList();
  refreshFolderCounts().catch(() => {});
  await followTab(name, i, after);
};

// On a deleted frame the Delete button becomes Restore.
function showDeleted(on) {
  $('#del').classList.toggle('restore', on);
  $('#del span').textContent = on ? 'Restore' : 'Delete';
  $('#del use').setAttribute('href', on ? '#i-restore' : '#i-trash');
  setTip('#del', on ? 'Deleted · click to restore this frame' : 'Move to Deleted · Del (can be restored)');
}

/* Delete (or restore) the open frame and carry on. No dialog: deleting only moves the frame to
 * the Deleted tab, where it can be restored or removed for good. Any boxes drawn on it are
 * saved first, so a restore brings them back too. */
async function moveCurrent(trash) {
  if (!cur || stepping || copyPending()) return;
  const name = cur;
  const f = frames.find(x => x.name === name);
  if (trash && f && f.status === 'deleted') {
    toast('Already deleted. Restore it, or delete it forever from the Deleted tab.');
    return;
  }
  stepping = true;
  let next = null;
  // which frame comes next is decided BEFORE anything changes the list
  const i0 = frames.findIndex(x => x.name === name), after = nextNameOf(name);
  try {
    if (dirty) await save(true, false);
    const i = i0;
    await post(trash ? '/api/trash' : '/api/untrash', {folder, names: [name]});
    toast(trash ? `${name} moved to Deleted` : `${name} restored`, 'ok');
    refreshFolderCounts().catch(() => {});
    if (status_ === 'all') {
      // the frame stays in this list, only its colour changes
      if (f) {
        if (trash) { f.was = f.status; f.status = 'deleted'; f.deleted_at = Date.now() / 1000; }
        else { f.status = f.was || (f.boxes ? 'annotated' : 'unassigned'); }
      }
      renderFrameList(); showDeleted(trash);
      if (trash) next = 'step';
    } else {
      // it has left this tab: reload the list and open the frame that came after it, by name
      await loadFrames();
      if (!frames.length) { setView('gallery'); return; }
      const want = after && frames.find(x => x.name === after);
      next = want ? want.name : frames[Math.min(Math.max(i, 0), frames.length - 1)].name;
    }
  } catch (e) {
    toast((trash ? 'Delete' : 'Restore') + ' failed: ' + e.message, 'err');
  } finally { stepping = false; }
  if (next === 'step') step(1);
  else if (next) openFrame(next, true);
}
$('#del').onclick = () => moveCurrent(!$('#del').classList.contains('restore'));

/* ---------------------------------------------------------------- view bar */
function zoomTo(scale, ax, ay) {
  const [W, H] = stageSize();
  const cxp = ax === undefined ? W / 2 : ax;
  const cyp = ay === undefined ? H / 2 : ay;
  const [ix, iy] = toImg(cxp, cyp);
  viewport.s = Math.max(0.02, Math.min(120, scale));
  viewport.x = cxp - ix * viewport.s;
  viewport.y = cyp - iy * viewport.s;
  render(); syncZoom();
}

function syncZoom() {
  const el = $('#zoomval');
  if (el) el.textContent = Math.round(viewport.s * 100) + '%';
}

$('#z-in').onclick = () => zoomTo(viewport.s * 1.25);
$('#z-out').onclick = () => zoomTo(viewport.s / 1.25);
$('#z-fit').onclick = () => { fitView(); render(); syncZoom(); };
$('#zoomval').onclick = () => zoomTo(1);
$('#undo').onclick = undo;
$('#redo').onclick = redo;
$('#bright').oninput = e => { bright = +e.target.value; render(); };
$('#bright').ondblclick = e => { bright = 0; e.target.value = 0; render(); };
function setLoupe(on) {
  loupeOn = on;
  localStorage.setItem('dl-loupe', on ? 'on' : 'off');
  $('#loupebtn').classList.toggle('on', on);
  if (!on) $('#loupe').style.display = 'none';
}
$('#loupebtn').onclick = () => setLoupe(!loupeOn);

function setLoupePct(p) {
  loupePct = p;
  try { localStorage.setItem('dl-loupe-pct', p); } catch {}
  $('#loupepct').value = String(p);
  if (!loupeOn) setLoupe(true);           // picking a strength means you want to see it
}
$('#loupepct').value = String(loupePct);
$('#loupepct').onchange = e => { setLoupePct(+e.target.value); e.target.blur(); };

/* ---- the view tools as a floating round button
 * On large frames a bar along the bottom of the picture covered part of it. The tools now live
 * behind one round button: click to open them, drag it anywhere over the picture. It starts in
 * the bottom-right corner; where you leave it is remembered (as a share of the picture area, so
 * it survives a window resize). The bar opens towards whichever side has room. */
const vdock = $('#vdock'), vfab = $('#vfab'), vbar = $('#viewbar');
let vdockPos = (() => { try { return JSON.parse(localStorage.getItem('dl-vdock')) || null; } catch { return null; } })();
const VMARGIN = 14;
function placeDock() {
  const st = $('#stage'), W = st.clientWidth, H = st.clientHeight, S = vfab.offsetWidth || 44;
  let x, y;
  if (vdockPos) { x = vdockPos.fx * W; y = vdockPos.fy * H; }
  else { x = W - S - VMARGIN; y = H - S - VMARGIN; }        // bottom-right to begin with
  x = Math.max(VMARGIN, Math.min(x, W - S - VMARGIN));
  y = Math.max(VMARGIN, Math.min(y, H - S - VMARGIN));
  vdock.style.left = x + 'px'; vdock.style.top = y + 'px';
  if (vdock.classList.contains('open')) placeBar();
}
function placeBar() {
  // open towards the roomier side, both ways, so the bar never runs off the picture
  const st = $('#stage'), W = st.clientWidth, H = st.clientHeight;
  const x = parseFloat(vdock.style.left), y = parseFloat(vdock.style.top), S = vfab.offsetWidth;
  const right = x + S / 2 > W / 2, below = y + S / 2 < H / 2;
  vbar.style.left = right ? 'auto' : '0'; vbar.style.right = right ? '0' : 'auto';
  vbar.style.top = below ? `${S + 8}px` : 'auto'; vbar.style.bottom = below ? 'auto' : `${S + 8}px`;
  // a bar wider than the room left of/right of the button slides back inside the picture
  vbar.style.transform = '';
  const r = vbar.getBoundingClientRect(), sr = st.getBoundingClientRect();
  let dx = 0;
  if (r.left < sr.left + 6) dx = sr.left + 6 - r.left;
  if (r.right > sr.right - 6) dx = sr.right - 6 - r.right;
  if (dx) vbar.style.transform = `translateX(${dx}px)`;
}
function setDock(open) {
  vdock.classList.toggle('open', open);
  vfab.setAttribute('aria-expanded', String(open));
  if (open) placeBar();
}
let vdrag = null;
vfab.addEventListener('pointerdown', e => {
  if (e.button !== 0) return;
  vdrag = {x: e.clientX, y: e.clientY, l: parseFloat(vdock.style.left), t: parseFloat(vdock.style.top), moved: false};
  vfab.setPointerCapture(e.pointerId);
  e.preventDefault();
});
vfab.addEventListener('pointermove', e => {
  if (!vdrag) return;
  const dx = e.clientX - vdrag.x, dy = e.clientY - vdrag.y;
  if (!vdrag.moved && Math.hypot(dx, dy) < 4) return;       // a click, not a drag, so far
  vdrag.moved = true; vdock.classList.add('dragging');
  const st = $('#stage'), W = st.clientWidth, H = st.clientHeight;
  vdockPos = {fx: (vdrag.l + dx) / W, fy: (vdrag.t + dy) / H};
  placeDock();
});
vfab.addEventListener('pointerup', () => {
  if (!vdrag) return;
  const moved = vdrag.moved;
  vdrag = null; vdock.classList.remove('dragging');
  if (moved) { try { localStorage.setItem('dl-vdock', JSON.stringify(vdockPos)); } catch {} }
  else setDock(!vdock.classList.contains('open'));
});
vfab.addEventListener('dblclick', () => {                    // double-click: back to the corner
  vdockPos = null; try { localStorage.removeItem('dl-vdock'); } catch {}
  placeDock();
});
new ResizeObserver(placeDock).observe($('#stage'));
placeDock();

$('#keys').onclick = () => $('#keysveil').classList.add('on');
$('#keysclose').onclick = () => $('#keysveil').classList.remove('on');
$('#keysveil').onclick = e => { if (e.target.id === 'keysveil') e.currentTarget.classList.remove('on'); };

$('#guide').onclick = () => $('#guideveil').classList.add('on');
$('#guideclose').onclick = () => $('#guideveil').classList.remove('on');
$('#guideveil').onclick = e => { if (e.target.id === 'guideveil') e.currentTarget.classList.remove('on'); };

/* ---------------------------------------------------------------- keys */
document.addEventListener('keydown', e => {
  if (e.target.tagName === 'INPUT' || e.target.tagName === 'TEXTAREA' ||
      e.target.tagName === 'SELECT') return;
  // An open help dialog swallows Esc first, so Esc never both closes a dialog and
  // deselects a box in the same press.
  if (e.key === 'Escape') {
    const open = ['#guideveil', '#keysveil', '#szveil'].map($).find(v => v.classList.contains('on'));
    if (open) { e.preventDefault(); open.classList.remove('on'); return; }
  }
  if (document.body.dataset.view === 'measure') return;        // measure.js has its own keys
  if (document.body.dataset.view !== 'annotate') {
    if (e.key === 'Escape') setView('gallery');
    return;
  }
  // The menu is modal: with it open, only its own keys work (it stops them reaching here
  // while it has focus). Anything else typed is ignored, except Esc, which closes it.
  if (!boxMenu.hidden) {
    if (e.key === 'Escape') { e.preventDefault(); closeBoxMenu(); }
    return;
  }
  if (e.code === 'Space') { space = true; idleCursor(e); e.preventDefault(); return; }
  if (e.key === 'Shift') {
    // Shift on its own only - as part of Ctrl+Shift+Z it must not blank the boxes
    if (!e.repeat && !e.ctrlKey && !e.metaKey && !e.altKey && !draw_ && !grab) setPeek(true);
    return;
  }
  if (e.key === 'Control' || e.key === 'Meta') { if (!draw_ && !grab) idleCursor(e); return; }
  const k = e.key;
  if ((e.ctrlKey || e.metaKey) && (k === 'z' || k === 'Z')) {
    e.preventDefault(); e.shiftKey ? redo() : undo(); return;
  }
  if ((e.ctrlKey || e.metaKey) && (k === 'y' || k === 'Y')) { e.preventDefault(); redo(); return; }
  if ((e.ctrlKey || e.metaKey) && (k === 's' || k === 'S')) { e.preventDefault(); save(); return; }
  // Every other shortcut is a bare key. With Ctrl, Alt or Cmd held the key belongs to the
  // browser: Ctrl+Shift+R (hard reload) used to reject the open frame on its way out.
  if (e.ctrlKey || e.metaKey || e.altKey) return;
  if (k === 'b' || k === 'B') { setTool('draw'); return; }
  if (k === 'c' || k === 'C') { e.preventDefault(); openClassPick(); return; }
  if (k === 'h' || k === 'H') { setTool('pan'); return; }

  // One press, one frame. A held key repeats ~30 times a second, and stepping on every repeat
  // ran 20 frames past in under a second - frames that were then never looked at.
  if (k === 'ArrowRight' || k === 'd' || k === 'D') { if (!e.repeat) step(1); return; }
  if (k === 'ArrowLeft') { if (!e.repeat) step(-1); return; }
  // Up and down do nothing here. They used to cycle the class - and with a box selected,
  // change that box's class - so one stray press changed a label without anyone noticing.
  // Classes are picked deliberately: 2-9, C (the picker), the header or the class list.
  if (k === 'ArrowUp' || k === 'ArrowDown') { e.preventDefault(); return; }
  if (k >= '2' && k <= '9') {                    // 2..9 pick a class directly
    const i = +k - 2;
    if (i < classes.length) setActiveClass(i, 'key');
    return;
  }
  // 0 marks the frame null, like N - fit to window is F
  if (k === '1') { zoomTo(1); return; }
  if (k === '?') { $('#keysveil').classList.toggle('on'); return; }
  if (k === 'g' || k === 'G') { $('#guideveil').classList.toggle('on'); return; }
  if (pendingCopy && k === 'Enter') { e.preventDefault(); keepCopy(); return; }
  if (pendingCopy && k === 'Escape') { e.preventDefault(); undoCopy(); return; }
  if (k === 'p' || k === 'P') { copyPrevious(); return; }
  if (k === 's' || k === 'S') { save(); return; }
  if (k === 'n' || k === 'N' || k === '0') { $('#blank').click(); return; }
  if (k === 'r' || k === 'R') { $('#reject').click(); return; }
  // AI assist: A, or the key above Enter. That key is a backslash on US keyboards and "#" on UK ones,
  // so the physical key (code) counts as well as the character.
  if (k === 'a' || k === 'A' || k === '\\' || e.code === 'Backslash') { e.preventDefault(); runAI(); return; }
  if (k === 'e' || k === 'E') { $('#enh').click(); return; }
  if (k === 'l' || k === 'L') { setLoupe(!loupeOn); return; }
  if (k === '[' || k === ']') {                  // magnifier weaker / stronger
    const i = LOUPE_STEPS.indexOf(loupePct) + (k === ']' ? 1 : -1);
    if (i >= 0 && i < LOUPE_STEPS.length) {
      setLoupePct(LOUPE_STEPS[i]); toast(`Magnifier ${loupePct}%`);
    }
    return;
  }
  if (k === 'f' || k === 'F') { fitView(); render(); syncZoom(); return; }
  if (k === 'Escape' && vdock.classList.contains('open')) { setDock(false); return; }
  if (k === 'Escape') { sel = -1; cands = []; renderBoxes(); renderCands(); render(); return; }
  if ((k === 'Delete' || k === 'Backspace') && sel >= 0) {
    e.preventDefault();
    remember();
    boxes.splice(sel, 1); sel = -1; dirty = true; renderBoxes(); render();
    return;
  }
  // Del with no box selected deletes the frame itself: it goes to the Deleted tab, no dialog.
  // Only Del, not Backspace - Backspace is too easy to hit while meaning to remove a box.
  // Holding the key down must not run through a string of frames, so repeats are ignored.
  if (k === 'Delete' && sel < 0 && !draw_ && !grab) {
    e.preventDefault();
    if (!e.repeat) moveCurrent(true);
  }
});
document.addEventListener('keyup', e => {
  if (e.key === 'Shift') setPeek(false);
  if (e.code === 'Space') space = false;
  if (e.code === 'Space' || e.key === 'Control' || e.key === 'Meta') { if (!pan) idleCursor(e); }
});
// Shift released while another window had focus never sends a keyup here: undo it on the way out
window.addEventListener('blur', () => setPeek(false));
document.addEventListener('visibilitychange', () => { if (document.hidden) setPeek(false); });
window.addEventListener('resize', () => {
  if (document.body.dataset.view === 'annotate') { render(); }
});
window.addEventListener('beforeunload', e => {
  if (dirty) { e.preventDefault(); e.returnValue = ''; }
});

/* ---------------------------------------------------------------- boot */
function prefetchNextPage() {
  if (page >= pages) return;
  api(framesUrl(page + 1))
    .then(r => r.items.slice(0, 24).forEach(f => { new Image().src = thumbUrl(f.name, undefined, f.folder); }))
    .catch(() => {});
}

(async () => {
  setMode(gridMode);
  setLoupe(loupeOn);
  const s = await api('/api/state');
  base = s.base; root = s.root;
  // your own model for AI assist, or why there is none
  aiSources = s.sources || aiSources;
  renderAiSources();
  renderModelBadge();
  await loadModelList();
  {                                              // re-apply the model picked last time
    let want = null; try { want = localStorage.getItem('dl-model'); } catch {}
    const cur = modelList.find(m => m.current);
    if (want && cur && cur.name !== want && modelList.some(m => m.name === want)) await pickModelFile(want, true);
  }
  if (root) {
    $('#rootpath').textContent = root;
    folders = await api('/api/folders');
    await loadClasses();
    renderFolders();
    if (folders.length) await restoreFromUrl();
    else { toast('No images under that folder — pick another', 'err'); openBrowse(root); }
  } else {
    openBrowse(base);
  }
})();
