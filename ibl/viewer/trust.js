(() => {
  const T = window.TRUST, err = document.getElementById('error');
  if (!T) { err.textContent = 'trust-data.js is missing. Run .venv/bin/python trust/viewer_build.py.'; return; }
  err.textContent = '';
  if (window.TRUST_LOCAL) for (const k of ['traces', 'channel_z']) Object.assign(T[k], window.TRUST_LOCAL[k]);
  const hasSignals = ds => !!T.traces[ds];
  const DUA = 'FALCON H1 is shared under a data-use agreement that prohibits redistribution, so its sample-level signals are not in the public files. Fetch H1 from DANDI and run trust/evaluate.py and trust/viewer_build.py to view them locally.';
  const $ = id => document.getElementById(id);
  const f3 = v => (v >= 0 ? '' : '−') + Math.abs(v).toFixed(3);
  const C = { frozen: '#9aa8a2', dep: '#26745d', rand: '#cfe3d8', dev: '#b9c4bf', test: '#e08a4c', ink: '#192b29', grid: '#dfe6e0', txt: '#5c6d66' };
  const NAMES = { h1: ['x', 'y', 'z', 'roll', 'grasp 1', 'grasp 2', 'grasp 3'], m1: null };
  let ds = 'h1';

  function canvas(id) {
    const c = $(id), r = c.getBoundingClientRect(), d = devicePixelRatio || 1;
    c.width = r.width * d; c.height = r.height * d;
    const g = c.getContext('2d'); g.scale(d, d); g.clearRect(0, 0, r.width, r.height);
    g.font = '11px Inter, system-ui, sans-serif';
    return [g, r.width, r.height];
  }
  function axes(g, w, h, m, y0, y1, ylab) {
    g.strokeStyle = C.grid; g.fillStyle = C.txt; g.lineWidth = 1; g.textAlign = 'right';
    const ticks = 5, dec = Math.max(0, Math.min(6, 1 - Math.floor(Math.log10((y1 - y0) / ticks || 1))));
    for (let i = 0; i <= ticks; i++) {
      const v = y0 + (y1 - y0) * i / ticks, y = m.t + (h - m.t - m.b) * (1 - i / ticks);
      g.beginPath(); g.moveTo(m.l, y); g.lineTo(w - m.r, y); g.stroke();
      g.fillText(Math.abs(v) < 1e-12 ? '0' : v.toFixed(dec), m.l - 6, y + 4);
    }
    g.save(); g.translate(12, m.t + (h - m.t - m.b) / 2); g.rotate(-Math.PI / 2); g.textAlign = 'center'; g.fillText(ylab, 0, 0); g.restore();
  }
  const rows = () => T.blocks.filter(b => b.dataset === ds);
  const R = () => T.results[ds];

  function cards() {
    const r = R(), e1 = r.E1_spearman_block, e3 = r.E3_deployed_minus_frozen, e4 = r.E4_triage, n = r.n_blocks;
    const devrho = T.frozen.dev_rho[T.frozen.primary];
    const failed = !(e1.rho < 0 && (e1.p_one_sided ?? 1) < 0.05);
    $('cards').innerHTML = `
      <div class="card ${failed ? 'neg' : 'pos'}"><small>PRIMARY · LABEL-FREE TRUST SCORE</small><b>ρ = ${f3(e1.rho)}</b>
        <p>${ds === 'h1' ? `One-sided permutation p = ${e1.p_one_sided.toFixed(2)} over ${n} held-out blocks. Development gave ρ = ${f3(devrho)}. ${failed ? 'The preregistered prediction failed.' : 'The prediction held.'}` : `${n} held-out blocks: too few to test. Same frozen score as the human study.`}</p></div>
      <div class="card ${e3.wins === n ? 'pos' : 'mid'}"><small>LABEL-FREE RE-NORMALISATION</small><b>${f3(r.means.r2_frozen)} → ${f3(r.means.r2_deployed)}</b>
        <p>Mean R² frozen → deployed. Improved ${e3.wins}/${n} blocks${n > 5 ? `, sign test p = ${e3.p_sign.toPrecision(2)}` : ''}. No labels from the new day.</p></div>
      <div class="card mid"><small>DRIFTED-CHANNEL REMOVAL VS RANDOM</small><b>${e4.mean_vs_random >= 0 ? '+' : '−'}${Math.abs(e4.mean_vs_random).toFixed(3)}</b>
        <p>Mean R² over removing the same number (${e4.mean_channels_dropped.toFixed(1)}) of random channels. Better on ${e4.wins_vs_random}/${n} blocks${n > 5 ? `, p = ${e4.p_sign_vs_random.toFixed(3)}` : ''}.</p></div>`;
  }

  function acc() {
    const [g, w, h] = canvas('acc'), rs = rows(), m = { l: 48, r: 12, t: 12, b: 42 };
    const vals = rs.flatMap(b => [b.r2_frozen, b.r2_deployed, b.r2_random_p05, b.r2_random_p95]);
    let lo = Math.min(0, ...vals), hi = Math.max(...vals);
    const clipLo = Math.max(lo, -0.6); lo = Math.floor(clipLo * 10) / 10; hi = Math.ceil(hi * 10) / 10;
    axes(g, w, h, m, lo, hi, 'R²');
    const X = i => m.l + (w - m.l - m.r) * (i + 0.5) / rs.length, Y = v => m.t + (h - m.t - m.b) * (1 - (Math.max(v, lo) - lo) / (hi - lo));
    g.strokeStyle = '#9fb0a8'; g.beginPath(); g.moveTo(m.l, Y(0)); g.lineTo(w - m.r, Y(0)); g.stroke();
    let lastDay = null;
    rs.forEach((b, i) => {
      const x = X(i), bw = Math.min(18, (w - m.l - m.r) / rs.length * 0.5);
      g.fillStyle = C.rand; g.fillRect(x - bw / 2, Y(b.r2_random_p95), bw, Y(b.r2_random_p05) - Y(b.r2_random_p95));
      g.strokeStyle = C.frozen; g.lineWidth = 1.5; g.beginPath(); g.arc(x, Y(b.r2_frozen), 4.5, 0, 7); g.stroke();
      if (b.r2_frozen < lo) { g.fillStyle = C.frozen; g.textAlign = 'center'; g.fillText('↓' + b.r2_frozen.toFixed(1), x, Y(lo) - 6); }
      g.fillStyle = C.dep; g.beginPath(); g.arc(x, Y(b.r2_deployed), 5, 0, 7); g.fill();
      if (b.day !== lastDay) { g.fillStyle = C.txt; g.textAlign = 'center'; g.fillText(`+${b.days_elapsed} d`, x, h - m.b + 16); lastDay = b.day; }
    });
    g.fillStyle = C.txt; g.textAlign = 'center'; g.fillText('Days after the last calibration day (one column per recording block)', m.l + (w - m.l - m.r) / 2, h - 8);
    $('accNote').textContent = `Frozen: readout and normalisation fixed on ${ds === 'h1' ? '6' : '4'} calibration days. Deployed: same readout refit without channels whose rate shifted > ${T.frozen.tau} SD, inputs re-normalised with the block's own unlabeled statistics. Variance-weighted R² over FALCON eval-mask bins.`;
  }

  function scatter() {
    const [g, w, h] = canvas('scatter'), rs = rows(), m = { l: 60, r: 14, t: 12, b: 38 };
    const dev = ds === 'h1' ? T.dev : [];
    const xs = [...rs.map(b => b.rate_shift), ...dev.map(d => d.rate_shift)], ys = [...rs.map(b => b.r2_deployed), ...dev.map(d => d.r2)];
    const x0 = 0, x1 = Math.ceil(Math.max(...xs) * 2) / 2, y0 = Math.floor(Math.min(0, ...ys) * 10) / 10, y1 = Math.ceil(Math.max(...ys) * 10) / 10;
    axes(g, w, h, m, y0, y1, 'Deployed R²');
    const X = v => m.l + (w - m.l - m.r) * (v - x0) / (x1 - x0), Y = v => m.t + (h - m.t - m.b) * (1 - (v - y0) / (y1 - y0));
    g.fillStyle = C.txt; g.textAlign = 'center';
    for (let v = x0; v <= x1 + 1e-9; v += 0.5) g.fillText(v.toFixed(1), X(v), h - m.b + 15);
    g.fillText('Trust score: median |channel rate shift| (training SD)', m.l + (w - m.l - m.r) / 2, h - 4);
    if (ds === 'h1') {   // frozen development map
      const mp = T.frozen.map; g.strokeStyle = C.dev; g.setLineDash([4, 4]); g.beginPath();
      g.moveTo(X(x0), Y(mp.intercept + mp.slope * x0)); g.lineTo(X(x1), Y(mp.intercept + mp.slope * x1)); g.stroke(); g.setLineDash([]);
    }
    dev.forEach(d => { g.fillStyle = C.dev; g.beginPath(); g.arc(X(d.rate_shift), Y(d.r2), 4, 0, 7); g.fill(); });
    rs.forEach(b => { g.fillStyle = C.test; g.beginPath(); g.arc(X(b.rate_shift), Y(b.r2_deployed), 5, 0, 7); g.fill(); });
    const e1 = R().E1_spearman_block;
    $('scatterNote').textContent = ds === 'h1'
      ? `Development (grey, fit on earlier held-in days, scored on later held-in days): ρ = ${f3(T.frozen.dev_rho[T.frozen.primary])}; dashed line is the frozen calibration map. Held-out (orange): ρ = ${f3(e1.rho)}. Most of the development association came from training-set size: fitting on more days lowered the score and raised accuracy together.`
      : `Monkey held-out blocks only (n = ${rs.length}); ρ = ${f3(e1.rho)} is descriptive.`;
  }

  let heatState = null;
  function heat() {
    if (!hasSignals(ds)) { canvas('heat'); heatState = null; $('heatNote').textContent = DUA; return; }
    const [g, w, h] = canvas('heat'), rs = rows(), Z = rs.map(b => T.channel_z[ds][b.block]);
    const nc = Z[0].length, m = { l: 40, r: 10, t: 8, b: 30 };
    const cw = (w - m.l - m.r) / rs.length, ch = (h - m.t - m.b) / nc;
    const col = z => { const t = Math.max(-1, Math.min(1, z / 6)), a = Math.abs(t);
      const base = t < 0 ? [61, 127, 184] : [200, 84, 47], bg = [247, 249, 246];
      return `rgb(${base.map((v, i) => Math.round(bg[i] + (v - bg[i]) * a)).join(',')})`; };
    Z.forEach((zz, j) => zz.forEach((z, c) => { g.fillStyle = col(z); g.fillRect(m.l + j * cw, m.t + c * ch, cw + 0.5, ch + 0.5);
      if (Math.abs(z) > T.frozen.tau) { g.strokeStyle = '#192b29'; g.lineWidth = 0.8; g.strokeRect(m.l + j * cw + 0.5, m.t + c * ch, cw - 1, Math.max(ch, 1)); } }));
    g.fillStyle = C.txt; g.textAlign = 'right';
    [0, Math.floor(nc / 2), nc - 1].forEach(c => g.fillText('ch ' + c, m.l - 4, m.t + (c + 0.5) * ch + 4));
    g.textAlign = 'center'; let last = null;
    rs.forEach((b, j) => { if (b.day !== last) { g.fillText('+' + b.days_elapsed + 'd', m.l + (j + 0.5) * cw, h - m.b + 14); last = b.day; } });
    g.fillText('Held-out block', m.l + (w - m.l - m.r) / 2, h - 3);
    heatState = { m, cw, ch, Z, rs };
    const flagged = Z.reduce((s, zz) => s + zz.filter(z => Math.abs(z) > T.frozen.tau).length, 0);
    $('heatNote').textContent = `Colour = log-rate shift vs calibration, in within-training 60 s SD units (saturates at ±6). Outlined cells (${flagged} of ${Z.length * nc}) exceed ${T.frozen.tau} SD and were removed by the deployed decoder. Hover a cell for values.`;
  }
  $('heat').addEventListener('mousemove', e => {
    if (!heatState) return; const r = e.target.getBoundingClientRect(), { m, cw, ch, Z, rs } = heatState;
    const j = Math.floor((e.clientX - r.left - m.l) / cw), c = Math.floor((e.clientY - r.top - m.t) / ch);
    if (j >= 0 && j < Z.length && c >= 0 && c < Z[0].length)
      $('heatNote').textContent = `Channel ${c} · block ${rs[j].block.slice(-17)} (+${rs[j].days_elapsed} d): shift ${f3(Z[j][c])} SD${Math.abs(Z[j][c]) > T.frozen.tau ? ' · removed' : ''}`;
  });

  function fillSelectors() {
    if (!hasSignals(ds)) { $('block').innerHTML = ''; $('dim').innerHTML = ''; return; }
    $('block').innerHTML = rows().map(b => `<option value="${b.block}">+${b.days_elapsed} d · ${b.block.match(/ses-([0-9T]+)/)[1]} · R² ${b.r2_deployed.toFixed(2)}</option>`).join('');
    const nd = T.traces[ds][rows()[0].block].true[0].length;
    $('dim').innerHTML = Array.from({ length: nd }, (_, i) => `<option value="${i}">${ds === 'h1' ? 'Velocity ' + NAMES.h1[i] : 'EMG muscle ' + (i + 1)}</option>`).join('');
  }
  function trace() {
    if (!hasSignals(ds)) { const [g, w, h] = canvas('trace'); g.fillStyle = C.txt; g.textAlign = 'center';
      g.fillText('Sample-level H1 signals are kept local (data-use agreement).', w / 2, h / 2); return; }
    const [g, w, h] = canvas('trace'), tr = T.traces[ds][$('block').value], d = +$('dim').value, m = { l: 58, r: 10, t: 10, b: 26 };
    const get = k => tr[k].map(r => r[d]), all = [...get('true'), ...get('deployed')];
    const sd = Math.sqrt(all.reduce((s, v) => s + v * v, 0) / all.length) || 1;
    const lo = Math.min(...all) - 0.2 * sd, hi = Math.max(...all) + 0.2 * sd, n = tr.true.length;
    axes(g, w, h, m, lo, hi, ds === 'h1' ? 'Velocity (a.u.)' : 'EMG (mV)');
    const X = i => m.l + (w - m.l - m.r) * i / (n - 1), Y = v => m.t + (h - m.t - m.b) * (1 - (Math.min(hi, Math.max(lo, v)) - lo) / (hi - lo));
    [['frozen', C.frozen, 1], ['deployed', C.dep, 1.6], ['true', C.ink, 1.4]].forEach(([k, c, lw]) => {
      g.strokeStyle = c; g.lineWidth = lw; g.beginPath(); get(k).forEach((v, i) => i ? g.lineTo(X(i), Y(v)) : g.moveTo(X(i), Y(v))); g.stroke(); });
    g.fillStyle = C.txt; g.textAlign = 'center'; g.fillText(`${(n * 0.02).toFixed(0)} s of scored 20 ms bins (concatenated; gaps between trials removed)`, m.l + (w - m.l - m.r) / 2, h - 6);
  }

  function method() {
    const r = T.results.h1;
    $('method').innerHTML = `
      <p><b>Data.</b> FALCON H1 (DANDI ${T.sources.h1}): one human participant with two Utah arrays in motor cortex, attempting 7-D arm and hand movements. FALCON M1 (DANDI ${T.sources.m1}): monkey L, primary motor cortex, 16 EMG channels during reach-to-grasp. Files were checked against DANDI SHA-256 digests. Calibration days fit everything; later "held-out" blocks were opened only after the protocol was hash-locked (${T.prereg_time}).</p>
      <p><b>Decoder.</b> Ridge regression on 600 ms of causal spike-count history, the length of the FALCON Wiener-filter baseline. Penalty α = ${T.frozen.alpha.h1} (H1) and ${T.frozen.alpha.m1} (M1), chosen by leave-one-calibration-day-out.</p>
      <p><b>Result.</b> The label-free trust score failed its preregistered test in the human data (ρ = ${f3(r.E1_spearman_block.rho)}, p = ${r.E1_spearman_block.p_one_sided.toFixed(2)}). Elapsed days also failed (ρ = ${f3(r.E2_days_spearman)}). A constant guess had lower error (MAE ${r.E2_mae.constant_dev_mean.toFixed(3)}) than either the rate-shift map (${r.E2_mae.rate_shift_map.toFixed(3)}) or the days map (${r.E2_mae.days_map.toFixed(3)}). Simple label-free re-normalisation was the robust win. Removing drifted channels was statistically indistinguishable from removing random ones.</p>
      <p><b>Limits.</b> One human participant, one monkey and 1–2 short blocks per day (about 47 s in H1). The H1 behaviour is open-loop attempted movement, not closed-loop control. A failed score in this participant does not rule out label-free trust elsewhere, but it does show that forward-chaining development pools can overstate it. These are real recordings from people and animals other than the IBL mice in the Recording atlas.</p>`;
    $('prov').textContent = `Protocol locked ${T.prereg_time} · rebuild: .venv/bin/python trust/evaluate.py && .venv/bin/python trust/viewer_build.py`;
  }

  function all() { cards(); acc(); scatter(); heat(); trace(); }
  $('ds').addEventListener('change', e => { ds = e.target.value; fillSelectors(); all(); });
  $('block').addEventListener('change', trace); $('dim').addEventListener('change', trace);
  addEventListener('resize', all);
  fillSelectors(); method(); all();
})();
