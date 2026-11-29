(() => {
  const S = window.SPEECH, err = document.getElementById('error');
  if (!S) { err.textContent = 'speech-data.js is missing. Run .venv/bin/python -I paper/speech_viewer_build.py.'; return; }
  err.textContent = '';
  const $ = id => document.getElementById(id);
  const pct = v => (100 * v).toFixed(1) + '%';
  const C = { grid: '#dfe6e0', txt: '#5c6d66', ink: '#192b29', cal: '#2a78d6', dep: '#eb6834', shade: '#eef2ee', frozen: '#9aa8a2' };
  // validated categorical palette, fixed order (blue, orange, aqua, yellow, magenta); frozen is the recessive reference
  const ARMS = [
    ['frozen', 'Frozen (no updates)', C.frozen],
    ['supervised', 'Supervised (all labels)', '#2a78d6'],
    ['sup20', '20 labels per session', '#eb6834'],
    ['selfcal', 'Self-calibration (label-free)', '#1baf7a'],
    ['selflex', 'Self-calibration + lexicon', '#eda100'],
    ['ask20', 'Self-calibration, asks when the monitor fires', '#e87ba4'],
  ].filter(([k]) => k === 'frozen' || S.arms[k]);
  const shown = new Set(['frozen', 'supervised', 'sup20', 'selflex']);
  const dep = S.sessions.filter(x => x.period === 'deployment'), cal = S.sessions.filter(x => x.period === 'calibration');
  const calEnd = Math.max(...cal.map(x => x.day)), D1 = Math.ceil((S.meta.last_day + 10) / 50) * 50;
  const day = Object.fromEntries(S.sessions.map(x => [x.session, x.day]));
  const series = k => k === 'frozen' ? S.sessions.map(x => ({ day: x.day, per: x.per, session: x.session, period: x.period }))
    : S.arms[k].map(r => ({ day: day[r.session], per: r.per, session: r.session, accepted: r.accepted, asked: r.asked })).filter(p => p.day != null);
  const H = S.headline, sum = Object.fromEntries(S.summary.map(r => [r.arm, r]));

  function canvas(id) {
    const c = $(id), r = c.getBoundingClientRect(), d = devicePixelRatio || 1;
    c.width = r.width * d; c.height = r.height * d;
    const g = c.getContext('2d'); g.scale(d, d); g.clearRect(0, 0, r.width, r.height);
    g.font = '11px Inter, system-ui, sans-serif';
    return [g, r.width, r.height];
  }
  function frame(g, w, h, m, x0, x1, y0, y1, xlab, ylab, xstep, ystep) {
    const X = v => m.l + (w - m.l - m.r) * (v - x0) / (x1 - x0), Y = v => m.t + (h - m.t - m.b) * (1 - (v - y0) / (y1 - y0));
    g.lineWidth = 1; g.strokeStyle = C.grid; g.fillStyle = C.txt; g.textAlign = 'right';
    for (let v = y0; v <= y1 + 1e-9; v += ystep) { g.beginPath(); g.moveTo(m.l, Y(v)); g.lineTo(w - m.r, Y(v)); g.stroke(); g.fillText(Math.round(v * 100) + '%', m.l - 6, Y(v) + 4); }
    g.textAlign = 'center';
    for (let v = x0; v <= x1 + 1e-9; v += xstep) g.fillText(xstep < 1 ? Math.round(v * 100) + '%' : v, X(v), h - m.b + 15);
    g.fillText(xlab, m.l + (w - m.l - m.r) / 2, h - 4);
    g.save(); g.translate(12, m.t + (h - m.t - m.b) / 2); g.rotate(-Math.PI / 2); g.fillText(ylab, 0, 0); g.restore();
    return [X, Y];
  }
  function dot(g, x, y, r, fill) { g.beginPath(); g.arc(x, y, r + 1.5, 0, 7); g.fillStyle = '#f7f9f6'; g.fill(); g.beginPath(); g.arc(x, y, r, 0, 7); g.fillStyle = fill; g.fill(); }

  function cards() {
    const best = ['selfcal', 'selflex'].filter(k => sum[k]).map(k => sum[k]).sort((a, b) => b.gap_recovered - a.gap_recovered)[0];
    const s20 = sum.sup20, nv = sum.naive;
    $('cards').innerHTML = `
      <div class="card neg"><small>COST OF NO RECALIBRATION</small><b>${pct(H.per_cal)} → ${pct(H.per_dep)}</b>
        <p>Phoneme error, first 65 days vs the following ${S.meta.last_day - calEnd} days, frozen decoder. Confirmed sentence-by-sentence by independent code.</p></div>
      <div class="card neg"><small>CONFIDENCE UNDER DRIFT</small><b>${pct(H.adm_cal)} → ${pct(H.adm_dep)}</b>
        <p>Error of sentences a confidence filter admits, tuned for ≤ ${Math.round(S.meta.alpha * 100)}% on early days. The decoder becomes confidently wrong.</p></div>
      <div class="card ${best && best.gap_recovered > 0.25 ? 'pos' : 'neg'}"><small>SELF-MAINTENANCE WITHOUT LABELS</small><b>${best ? Math.round(100 * best.gap_recovered) + '%' : '—'}</b>
        <p>${best ? `Best share of the lost accuracy recovered from everyday use alone (${best.arm}, ${best.sessions} sessions).${nv ? ` Unguarded self-training made ${nv.harmed} of ${nv.sessions} sessions worse.` : ''}` : 'Results pending.'}</p></div>
      <div class="card ${s20 && +s20.gap_recovered > 0.25 ? 'pos' : 'mid'}"><small>20 LABELLED SENTENCES PER SESSION</small><b>${s20 ? Math.round(100 * s20.gap_recovered) + '%' : '—'}</b>
        <p>${s20 ? `Share of the lost accuracy recovered by a short recalibration (${pct(+s20.per_frozen)} → ${pct(+s20.per_arm)}). The monitor flagged ${H.alarm_hits} of ${H.alarm_bad} bad sessions with ${H.alarm_false} false alarms.` : ''}</p></div>`;
  }

  function keys() {
    $('armKey').innerHTML = ARMS.map(([k, name, col]) =>
      `<label><input type="checkbox" data-k="${k}" ${shown.has(k) ? 'checked' : ''}><i style="background:${col}"></i>${name}</label>`).join('');
    $('armKey').querySelectorAll('input').forEach(el => el.onchange = () => { el.checked ? shown.add(el.dataset.k) : shown.delete(el.dataset.k); timeline(); });
  }

  let geo = null;
  function timeline() {
    const [g, w, h] = canvas('timeline'), m = { l: 46, r: 14, t: 14, b: 40 };
    const [X, Y] = frame(g, w, h, m, 0, D1, 0, 0.9, 'Days since the first session', 'Phoneme error rate', 100, 0.1);
    g.fillStyle = C.shade; g.globalCompositeOperation = 'destination-over'; g.fillRect(X(0), m.t, X(calEnd + 2) - X(0), h - m.t - m.b); g.globalCompositeOperation = 'source-over';
    g.fillStyle = C.txt; g.textAlign = 'left'; g.fillText('trained on', X(0) + 4, m.t + 12);
    for (const [k, , col] of ARMS) {
      if (!shown.has(k)) continue;
      const pts = series(k);
      g.strokeStyle = col; g.lineWidth = 2; g.lineJoin = 'round'; g.beginPath();
      pts.forEach((p, i) => i ? g.lineTo(X(p.day), Y(p.per)) : g.moveTo(X(p.day), Y(p.per))); g.stroke();
      pts.forEach(p => dot(g, X(p.day), Y(p.per), p.asked ? 4.5 : 3, col));
    }
    geo = { X, Y, m, w, h };
    const sp = sum.supervised, sc = sum.selfcal;
    $('timelineNote').textContent = `Each point is one session's held-out sentences (${S.meta.n_sentences} in all); arms are chained day after day from the frozen decoder. ` +
      (sp && sc ? `Headline over ${sp.sessions} deployment sessions${S.meta.summary_file && S.meta.summary_file.includes('skip3') ? ' (18–44; 15–17 tuned the update recipe)' : ''}: frozen ${pct(+sp.per_frozen)}, all labels ${pct(+sp.per_arm)}, 20 labels ${sum.sup20 ? pct(+sum.sup20.per_arm) : '—'}, label-free ${pct(+sc.per_arm)}. ` : '') +
      'Hover for values; tick boxes to compare arms.';
  }
  function hover(ev) {
    if (!geo) return;
    const r = $('timeline').getBoundingClientRect(), x = ev.clientX - r.left, tip = $('tip');
    let best = null;
    for (const s of S.sessions) { const d = Math.abs(geo.X(s.day) - x); if (!best || d < best.d) best = { s, d }; }
    if (!best || best.d > 14) { tip.style.display = 'none'; return; }
    const s = best.s, lines = ARMS.filter(([k]) => shown.has(k)).map(([k, name, col]) => {
      const p = series(k).find(q => q.session === s.session);
      return p ? `<span><em><i style="background:${col}"></i>${name}</em>${pct(p.per)}${p.asked ? ' · asked' : ''}</span>` : '';
    }).join('');
    tip.innerHTML = `<b>Day ${s.day} · ${s.session.slice(4)}</b><small>${s.period === 'calibration' ? 'calibration (trained on)' : 'deployment (never trained on)'} · ${s.n} sentences</small>${lines}`;
    tip.style.display = 'block';
    const left = Math.min(geo.X(s.day) + 14, r.width - tip.offsetWidth - 4);
    tip.style.left = Math.max(4, left) + 'px'; tip.style.top = '18px';
  }

  function conf() {
    const [g, w, h] = canvas('conf'), m = { l: 46, r: 14, t: 14, b: 40 };
    const [X, Y] = frame(g, w, h, m, 0, D1, 0, 0.9, 'Days since the first session', 'Error of admitted sentences', 100, 0.1);
    g.strokeStyle = C.ink; g.setLineDash([5, 4]); g.beginPath(); g.moveTo(m.l, Y(S.meta.alpha)); g.lineTo(w - m.r, Y(S.meta.alpha)); g.stroke(); g.setLineDash([]);
    g.fillStyle = C.ink; g.textAlign = 'right'; g.fillText(`target ≤ ${Math.round(S.meta.alpha * 100)}%`, w - m.r - 4, Y(S.meta.alpha) - 6);
    for (const s of S.sessions) if (s.adm_per != null) dot(g, X(s.day), Y(s.adm_per), 2 + 5 * Math.sqrt(s.cover), s.period === 'calibration' ? C.cal : C.dep);
    $('confNote').textContent = `Entropy threshold τ = ${S.meta.tau} admits ${pct(H.cov_cal)} of early sentences at ${pct(H.adm_cal)} error, but only ${pct(H.cov_dep)} of later ones, at ${pct(H.adm_dep)} error. Marker size = share admitted.`;
  }

  function monitor() {
    const [g, w, h] = canvas('monitor'), m = { l: 46, r: 14, t: 14, b: 40 };
    const [X, Y] = frame(g, w, h, m, 0, 0.8, 0, 0.8, 'True session error', 'Monitor-predicted error', 0.2, 0.2);
    g.strokeStyle = C.grid; g.setLineDash([3, 3]); g.beginPath(); g.moveTo(X(0), Y(0)); g.lineTo(X(0.8), Y(0.8)); g.stroke();
    g.strokeStyle = C.ink; g.setLineDash([5, 4]);
    g.beginPath(); g.moveTo(m.l, Y(0.2)); g.lineTo(w - m.r, Y(0.2)); g.stroke();
    g.beginPath(); g.moveTo(X(0.2), m.t); g.lineTo(X(0.2), h - m.b); g.stroke(); g.setLineDash([]);
    g.fillStyle = C.ink; g.textAlign = 'left'; g.fillText('alarm', m.l + 4, Y(0.2) - 6);
    for (const s of S.sessions) dot(g, X(Math.min(s.per, 0.8)), Y(Math.max(0, Math.min(s.pred, 0.8))), 4, s.period === 'calibration' ? C.cal : C.dep);
    $('monitorNote').textContent = `Line fitted on calibration sessions only: predicted error from the decoder's mean output entropy. Alarm above 20%: catches ${H.alarm_hits} of ${H.alarm_bad} bad deployment sessions, ${H.alarm_false} false alarms. It underestimates how bad (points below the diagonal), so it is a trigger to ask, not an error meter.`;
  }

  function table() {
    const cols = [['Arm'], ['Sessions'], ['Error'], ['Gap recovered'], ['Harmed sessions'], ['Updates kept'], ['Asked for labels'], ['Pseudo-label error']];
    const order = ['supervised', 'sup20', 'ask20', 'selflex', 'selfcal', 'naive'];
    const rows = order.filter(k => sum[k]).map(k => {
      const r = sum[k], col = (ARMS.find(a => a[0] === k) || [, , '#c9d2cc'])[2], ref = k === 'supervised' || k === 'sup20';
      const gap = r.gap_recovered === 'nan' || r.gap_recovered === '' ? '—' : Math.round(100 * r.gap_recovered) + '%';
      return `<tr class="${ref ? 'ref' : ''}"><td><i style="background:${col}"></i>${k}${ref ? ' (labels)' : ''}</td><td>${r.sessions}</td>
        <td>${pct(+r.per_frozen)} → ${pct(+r.per_arm)}</td><td class="${+r.gap_recovered > 0.25 ? 'good' : ''}">${gap}</td>
        <td class="${+r.harmed ? 'bad' : ''}">${r.harmed}</td><td>${r.accepted}</td><td>${r.asked ?? '—'}</td><td>${r.admitted_pl_per !== '' && +r.admitted_pl_per > 0 ? pct(+r.admitted_pl_per) : '—'}</td></tr>`;
    }).join('');
    $('armTable').innerHTML = `<thead><tr>${cols.map(c => `<th>${c[0]}</th>`).join('')}</tr></thead><tbody>${rows}</tbody>`;
    $('tableNote').textContent = `Error is pooled over each arm's scored deployment sessions (frozen → arm). Gap recovered is the share of the frozen→supervised difference. Harmed = sessions worse than frozen by more than 2 points. ask20 ran without its lexicon filter (a disclosed deviation). Results: ${S.meta.results}/${S.meta.summary_file}.`;
  }

  $('method').innerHTML = `
    <p><b>Data.</b> Participant T15 (ALS) has four 64-electrode Utah arrays in speech motor cortex: 45 sessions over 611 days, Brain-to-Text '25 release (Card et al., NEJM 2024; Dryad, CC0). The official decoder recipe was retrained on the first 15 sessions only (days 0–65). The remaining sessions were never used for training. The split was hash-locked before training, and official test splits are unused.</p>
    <p><b>Method.</b> On each new session, the decoder reads only the participant's unlabelled attempts. It keeps its own outputs whose confidence passes a threshold calibrated on early days, fine-tunes on half of them, and keeps the update only if the other half becomes more confident and stays consistent. Otherwise it rolls back. The lexicon variant also requires every decoded word to be a real English word (CMU dictionary). The ask variant requests 20 labelled sentences when the session monitor fires.</p>
    <p><b>Honesty.</b> Protocols and amendments are SHA-256 stamped before the results they govern. The frozen result was recomputed by separately written code (1,426/1,426 identical). The scoring script was committed before the arm results existed. Every session is shown, including those where a method made things worse.</p>`;
  $('prov').textContent = `Built from commit ${S.meta.commit} · ${S.meta.n_sessions} sessions · ${S.meta.n_sentences} scored sentences`;
  const draw = () => { cards(); keys(); timeline(); conf(); monitor(); table(); };
  draw();
  $('timeline').addEventListener('mousemove', hover);
  $('timeline').addEventListener('mouseleave', () => $('tip').style.display = 'none');
  let t; addEventListener('resize', () => { clearTimeout(t); t = setTimeout(() => { timeline(); conf(); monitor(); }, 120); });
})();
