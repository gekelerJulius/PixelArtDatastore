(function () {
  const card = document.getElementById('cal');
  const pct = x => x === null ? '\u2013' : x.toFixed(3);

  async function cal() {
    const d = await (await fetch('/dupes/calibration.json')).json();
    card.innerHTML = '<h4>where the cut-off belongs</h4>' + (d.judged
      ? '<div class="scroll"><table class="tbl"><tr><th>cut-off</th>'
        + '<th>judged at or above</th><th>really duplicates</th>'
        + '<th>precision</th><th>real duplicates below it</th></tr>'
        + d.rows.map(r => '<tr' + (r.veto ? ' class="now"' : '') + '><td>'
            + r.cut.toFixed(3) + (r.veto ? ' &larr; in force' : '')
            + '</td><td class="n">' + r.n + '</td><td class="n">' + r.k
            + '</td><td class="n">' + pct(r.prec) + '</td><td class="n">'
            + r.missed + '</td></tr>').join('')
        + '</table></div><p class="note">' + d.note + '</p>'
      : '<p class="note">Nothing judged yet. Rule on a few pairs below and this '
        + 'fills in: precision is what the cut-off is chosen on.</p>');
  }

  cal();
})();
