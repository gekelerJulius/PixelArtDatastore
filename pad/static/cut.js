let Q = [], cur = null, skipped = [], sess = 0, t0 = 0, pre = new Image();
const $ = s => document.querySelector(s);
const esc = t => String(t).replace(/[&<>]/g, c => ({'&': '&amp;', '<': '&lt;', '>': '&gt;'}[c]));

async function fill() {
  if (Q.length > 2) return;
  const r = await fetch('/cuts/queue.json?q=' + MODE + '&n=6&skip=' + skipped.join(','));
  const got = await r.json();
  const have = new Set(Q.map(i => i.id));
  Q.push(...got.filter(i => !have.has(i.id)));
}

function render() {
  cur = Q[0];
  if (!cur) { $('#cutwrap').innerHTML = '<h3>nothing left to judge</h3>'
    + '<p class="hint">Every proposed cut has an answer. Re-run '
    + '<code>probes/sheet_dry.py</code> after a detector change for a new list.'
    + '</p>'; return; }
  $('#img').dataset.bare = ''; $('#img').src = cur.src;
  if (MODE === 'regrid') $('#disk').src = cur.disk_src;
  $('#meta').innerHTML = '#' + cur.id + ' &middot; ' + esc(cur.source)
    + ' &middot; ' + cur.w + '&times;' + cur.h + ' &middot; proposed <b>'
    + esc(cur.grid) + '</b> = ' + cur.cells + ' cells &middot; '
    + (MODE === 'regrid' ? 'on disk <b>' + esc(cur.disk) + '</b>'
       : 'was <b>' + esc(cur.was === 'not' ? 'not a sheet' : 'suspected') + '</b>');
  // the detector's own confidence, shown rather than hidden: this page exists
  // to score it, and a reviewer who cannot see where it was unsure cannot say
  // that is where it is wrong.
  $('#auto').innerHTML = (cur.weak
      ? '<b>weak lattice</b> &mdash; a strip or a 2x2, decided by the '
        + 'embedding rather than by geometry'
      : 'strong lattice &mdash; geometry alone, no vote needed')
    + ' &middot; sheetness ' + (cur.score === null ? '<b>no vector</b>'
      : '<b>' + cur.score.toFixed(4) + '</b> (cut-off 0.02)');
  if (Q[1]) pre.src = Q[1].src;
}

async function commit(kind) {
  if (!cur) return;
  const id = cur.id;
  Q.shift(); sess++; t0 = t0 || Date.now();
  render();
  await fetch('/cuts/save', {method: 'POST',
    body: JSON.stringify({id: id, kind: kind, mode: MODE})});
  fill(); tally();
}

async function tally() {
  const s = await (await fetch('/cuts/stats.json?q=' + MODE)).json();
  const rate = t0 ? (sess / ((Date.now() - t0) / 60000)).toFixed(1) : '–';
  $('#bar').textContent = sess + ' this session · ' + rate + '/min · '
    + s.judged + ' of ' + s.total.toLocaleString() + ' judged';
  if (MODE === 'regrid') return regrid_tally(s);
  $('#matrix').innerHTML = '<tr><th>flips from</th><th>rows</th><th>cells</th>'
    + '<th>weak</th><th>judged</th><th>bad grid</th><th>precision</th>'
    + '<th>at worst</th><th>rows wrong</th><th>artworks cut</th></tr>'
    + s.groups.map(g => '<tr><td>' + esc(g.was === 'not' ? 'not a sheet' : 'suspected')
      + '</td><td class="n">' + g.rows.toLocaleString() + '</td>'
      + '<td class="n">' + g.cells.toLocaleString() + '</td>'
      + '<td class="n">' + (100 * g.weak / g.rows).toFixed(0) + '%</td>'
      + '<td class="n">' + g.n + (g.unclear ? ' <span class="sub">+' + g.unclear
          + ' unclear</span>' : '') + '</td>'
      + '<td class="n">' + g.bad + '</td>'
      + '<td class="n">' + (g.prec === null ? '–' : g.prec.toFixed(3)) + '</td>'
      + '<td class="n">' + (g.low === null ? '–' : g.low.toFixed(3)) + '</td>'
      + '<td class="n">' + (g.worst === null ? '–'
          : '&le; ' + g.worst.toLocaleString()) + '</td>'
      + '<td class="n">' + (g.worst_art === null ? '–'
          : '&le; ' + g.worst_art.toLocaleString()) + '</td></tr>').join('');
  const todo = s.groups.filter(g => g.n < 30);
  $('#goal').innerHTML = todo.length
    ? 'a bound worth quoting needs about 30 answers per group: '
      + todo.map(g => esc(g.was) + ' <b>+' + (30 - g.n) + '</b>').join(' · ')
    : 'both groups have a bound — read <b>artworks cut</b> and decide';
}

function regrid_tally(s) {
  $('#matrix').innerHTML = '<tr><th>queue</th><th>cells at risk</th>'
    + '<th>judged</th><th>re-cut</th><th>keep</th><th>share</th>'
    + '<th>at worst</th><th>worth cutting</th><th>wasted re-cuts</th></tr>'
    + '<tr><td class="n">' + s.total.toLocaleString() + '</td>'
    + '<td class="n">' + s.cells.toLocaleString() + '</td>'
    + '<td class="n">' + s.n + (s.unclear ? ' <span class="sub">+' + s.unclear
        + ' unclear</span>' : '') + '</td>'
    + '<td class="n">' + s.recut + '</td><td class="n">' + s.keep + '</td>'
    + '<td class="n">' + (s.share === null ? '–' : s.share.toFixed(3)) + '</td>'
    + '<td class="n">' + (s.low === null ? '–' : s.low.toFixed(3)) + '</td>'
    + '<td class="n">' + (s.worth === null ? '–' : '&ge; ' + s.worth) + '</td>'
    + '<td class="n">' + (s.waste === null ? '–' : '&asymp; ' + s.waste)
    + '</td></tr>';
  $('#goal').innerHTML = s.n < 30
    ? 'a bound worth quoting needs about 30 answers: <b>+' + (30 - s.n) + '</b>'
    : 'read <b>wasted re-cuts</b> against <b>worth cutting</b> and book or drop';
}

const KEYS = MODE === 'regrid' ? {r: 'recut', k: 'keep', u: 'unclear'}
                              : {y: 'sheet', b: 'grid', n: 'art', u: 'unclear'};
document.addEventListener('click', e => {
  const b = e.target.closest('[data-kind]');
  if (b) { e.preventDefault(); return commit(b.dataset.kind); }
  const s = e.target.closest('[data-act="skip"]');
  if (s) { e.preventDefault(); skipped.push(cur.id); Q.shift(); render(); fill(); }
  const g = e.target.closest('[data-act="grid"]');
  if (g) { e.preventDefault(); toggle(); }
});
// the overlay hides the thing it is asking about - a cell boundary drawn
// through a face is how a portrait reads as a 2x2 sheet - so one key takes it
// off and puts it back. A flag rather than comparing `img.src`: the browser
// resolves that to an absolute url and it never equals the relative one.
function toggle() { const i = $('#img');
  i.dataset.bare = i.dataset.bare ? '' : '1';
  i.src = i.dataset.bare ? cur.plain : cur.src; }
document.addEventListener('keydown', e => {
  if (e.metaKey || e.ctrlKey || e.altKey || e.repeat) return;
  if (KEYS[e.key]) { e.preventDefault(); return commit(KEYS[e.key]); }
  if (e.key === 's') { skipped.push(cur.id); Q.shift(); render(); fill(); }
  if (e.key === 'g') { e.preventDefault(); toggle(); }
});
fill().then(() => { render(); tally(); });
