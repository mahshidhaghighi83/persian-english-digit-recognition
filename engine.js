/* موتور تحلیل ریتم قلب داخل مرورگر (بدون سرور).
 * همان الگوریتم نسخه‌ی پایتون: خواندن رکورد PhysioNet، تشخیص ضربان، ۲۸ ویژگی هر پنجره و مدل hist_gb.
 * مدل از فایل model.js (ساخته‌شده با export_model.py) می‌آید: window.HEART_MODEL
 */
(function (root) {
  'use strict';

  const FEATURES = [
    'n_beats', 'hr_bpm', 'rr_mean_ms', 'sdnn_ms', 'rmssd_ms', 'pnn50', 'pnn20', 'rr_cv', 'rr_min_ms',
    'rr_max_ms', 'rr_max_min_ratio', 'rr_mad_ms', 'frac_short_rr', 'frac_long_rr', 'short_long_pairs',
    'sd1_ms', 'sd2_ms', 'sd1_sd2',
    'beat_corr_mean', 'beat_corr_min', 'beat_corr_std', 'frac_low_corr',
    'r_amp_mean', 'r_amp_cv', 'r_amp_max_ratio', 'qrs_width_mean_ms', 'qrs_width_max_ms', 'qrs_width_cv'
  ];
  // کد حاشیه‌نویسی WFDB: a=4 V=5 F=6 J=7 A=8 S=9 E=10 (ضربان‌های نابجا)
  const ARRHYTHMIC_CODES = new Set([4, 5, 6, 7, 8, 9, 10]);

  class UserError extends Error {}

  /* ------------------------------------------------------------ آمار */
  // جمع دوبه‌دو مثل numpy (برای اینکه تا آخرین رقم با پایتون یکی باشد؛ مدل به برخی آستانه‌های بسیار دقیق حساس است)
  function pairwiseSum(a, lo, n) {
    if (n < 8) { let res = 0; for (let i = 0; i < n; i++) res += a[lo + i]; return res; }
    if (n <= 128) {
      const r = [a[lo], a[lo + 1], a[lo + 2], a[lo + 3], a[lo + 4], a[lo + 5], a[lo + 6], a[lo + 7]];
      let i;
      for (i = 8; i < n - (n % 8); i += 8) for (let j = 0; j < 8; j++) r[j] += a[lo + i + j];
      let res = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
      for (; i < n; i++) res += a[lo + i];
      return res;
    }
    let n2 = Math.floor(n / 2); n2 -= n2 % 8;
    return pairwiseSum(a, lo, n2) + pairwiseSum(a, lo + n2, n - n2);
  }
  function mean(a) { return pairwiseSum(a, 0, a.length) / a.length; }
  function variance(a, ddof) {
    const m = mean(a), sq = new Float64Array(a.length);
    for (let i = 0; i < a.length; i++) { const d = a[i] - m; sq[i] = d * d; }
    return pairwiseSum(sq, 0, sq.length) / (a.length - (ddof || 0));
  }
  function std(a, ddof) { return Math.sqrt(variance(a, ddof)); }
  function median(a) {
    const b = Array.from(a).sort((x, y) => x - y), n = b.length;
    return n % 2 ? b[(n - 1) / 2] : (b[n / 2 - 1] + b[n / 2]) / 2;
  }
  function percentile(a, q) {            // مثل numpy (درون‌یابی خطی)
    const b = Float64Array.from(a).sort(), n = b.length;
    const idx = (n - 1) * q / 100, lo = Math.floor(idx), hi = Math.min(n - 1, lo + 1);
    return b[lo] + (b[hi] - b[lo]) * (idx - lo);
  }

  /* ------------------------------------------------------------ فیلتر باترورث میان‌گذر (مثل scipy.signal.butter + sosfiltfilt) */
  const cadd = (a, b) => ({ re: a.re + b.re, im: a.im + b.im });
  const csub = (a, b) => ({ re: a.re - b.re, im: a.im - b.im });
  const cmul = (a, b) => ({ re: a.re * b.re - a.im * b.im, im: a.re * b.im + a.im * b.re });
  const cdiv = (a, b) => { const d = b.re * b.re + b.im * b.im; return { re: (a.re * b.re + a.im * b.im) / d, im: (a.im * b.re - a.re * b.im) / d }; };
  function csqrt(a) {
    const r = Math.hypot(a.re, a.im);
    const re = Math.sqrt((r + a.re) / 2), im = Math.sqrt(Math.max(0, (r - a.re) / 2));
    return { re, im: a.im < 0 ? -im : im };
  }
  const cabs = a => Math.hypot(a.re, a.im);

  const SOS_CACHE = {};
  function butterBandpassSos(lo, hi, fs) {
    const key = lo + '_' + hi + '_' + fs;
    if (SOS_CACHE[key]) return SOS_CACHE[key];
    const nyq = fs / 2, fs2 = 4;                       // scipy: fs=2 → 2*fs=4
    const w1 = 4 * Math.tan(Math.PI * (lo / nyq) / 2), w2 = 4 * Math.tan(Math.PI * (hi / nyq) / 2);
    const bw = w2 - w1, wo = Math.sqrt(w1 * w2);
    const protoPoles = [{ re: -Math.SQRT1_2, im: Math.SQRT1_2 }, { re: -Math.SQRT1_2, im: -Math.SQRT1_2 }];
    const poles = [];
    for (const p of protoPoles) {                      // lowpass → bandpass
      const pb = { re: p.re * bw / 2, im: p.im * bw / 2 };
      const s = csqrt(csub(cmul(pb, pb), { re: wo * wo, im: 0 }));
      poles.push(cadd(pb, s), csub(pb, s));
    }
    // دوخطی (bilinear): z = (4+s)/(4-s)
    const pz = poles.map(p => cdiv({ re: fs2 + p.re, im: p.im }, { re: fs2 - p.re, im: -p.im }));
    // بهره‌ی سیستم: k = bw^2 * Re( prod(4 - zeros) / prod(4 - poles) ) ، صفرهای آنالوگ در صفرند
    let den = { re: 1, im: 0 };
    for (const p of poles) den = cmul(den, { re: fs2 - p.re, im: -p.im });
    const kz = bw * bw * cdiv({ re: Math.pow(fs2, 2), im: 0 }, den).re;
    // جفت کردن قطب‌های مزدوج → دو بخش درجه‌ی دو
    const up = pz.filter(p => p.im > 0).sort((a, b) => b.im - a.im);
    if (up.length !== 2) throw new Error('filter design failed');
    const sos = up.map((p, i) => [(i === 0 ? kz : 1), 0, -(i === 0 ? kz : 1), 1, -2 * p.re, p.re * p.re + p.im * p.im]);
    SOS_CACHE[key] = sos;
    return sos;
  }

  function sosfilt(sos, x, zi) {                        // zi[s] = [z0, z1] (از قبل در مقدار اولیه ضرب شده)
    const n = x.length;
    let y = Float64Array.from(x);
    for (let s = 0; s < sos.length; s++) {
      const [b0, b1, b2, , a1, a2] = sos[s];
      let z0 = zi ? zi[s][0] : 0, z1 = zi ? zi[s][1] : 0;
      for (let i = 0; i < n; i++) {
        const xi = y[i], yi = b0 * xi + z0;
        z0 = b1 * xi - a1 * yi + z1;
        z1 = b2 * xi - a2 * yi;
        y[i] = yi;
      }
    }
    return y;
  }
  function sosfiltZi(sos) {
    const zi = []; let scale = 1;
    for (const [b0, b1, b2, , a1, a2] of sos) {
      const B0 = b1 - a1 * b0, B1 = b2 - a2 * b0, det = 1 + a1 + a2;
      zi.push([scale * (B0 + B1) / det, scale * (((1 + a1) * B1 - a2 * B0) / det)]);
      scale *= (b0 + b1 + b2) / (1 + a1 + a2);
    }
    return zi;
  }
  function sosfiltfilt(sos, x) {
    const n = x.length, edge = 3 * (2 * sos.length + 1);
    if (n <= edge) throw new UserError('سیگنال برای فیلتر کردن خیلی کوتاه است.');
    const ext = new Float64Array(n + 2 * edge);
    const x0 = x[0], xl = x[n - 1];
    for (let i = 0; i < edge; i++) ext[i] = 2 * x0 - x[edge - i];
    ext.set(x, edge);
    for (let i = 0; i < edge; i++) ext[edge + n + i] = 2 * xl - x[n - 2 - i];
    const zi = sosfiltZi(sos);
    let y = sosfilt(sos, ext, zi.map(z => [z[0] * ext[0], z[1] * ext[0]]));
    const yl = y[y.length - 1];
    y.reverse();
    y = sosfilt(sos, y, zi.map(z => [z[0] * yl, z[1] * yl]));
    y.reverse();
    return y.slice(edge, edge + n);
  }

  /* ------------------------------------------------------------ تشخیص قله‌ی R */
  function findPeaks(x, height, distance) {              // مثل scipy.signal.find_peaks(height=, distance=)
    const n = x.length, peaks = [];
    let i = 1;
    while (i < n - 1) {
      if (x[i - 1] < x[i]) {
        let ahead = i + 1;
        while (ahead < n - 1 && x[ahead] === x[i]) ahead++;
        if (x[ahead] < x[i]) { peaks.push(Math.floor((i + ahead - 1) / 2)); i = ahead; }
      }
      i++;
    }
    let p = peaks.filter(k => x[k] >= height);
    const m = p.length, keep = new Uint8Array(m).fill(1);
    const order = Array.from({ length: m }, (_, k) => k).sort((a, b) => x[p[a]] - x[p[b]]);
    for (let q = m - 1; q >= 0; q--) {
      const j = order[q];
      if (!keep[j]) continue;
      for (let k = j - 1; k >= 0 && p[j] - p[k] < distance; k--) keep[k] = 0;
      for (let k = j + 1; k < m && p[k] - p[j] < distance; k++) keep[k] = 0;
    }
    p = p.filter((_, k) => keep[k]);
    return p;
  }

  function detectRPeaks(sig, fs) {
    const n = sig.length;
    let s = 0, c = 0;
    for (let i = 0; i < n; i++) if (!Number.isNaN(sig[i])) { s += sig[i]; c++; }
    const mu = c ? s / c : 0;
    const x = new Float64Array(n);
    for (let i = 0; i < n; i++) x[i] = Number.isNaN(sig[i]) ? 0 : sig[i] - mu;
    const hi = Math.min(40.0, 0.45 * fs);
    const xf = sosfiltfilt(butterBandpassSos(0.5, hi, fs), x);
    const f = sosfiltfilt(butterBandpassSos(5.0, Math.min(15.0, 0.45 * fs), fs), x);
    const sq = new Float64Array(n);
    for (let i = 0; i < n; i++) {
      const g = i === 0 ? f[1] - f[0] : i === n - 1 ? f[n - 1] - f[n - 2] : (f[i + 1] - f[i - 1]) / 2;
      sq[i] = g * g;
    }
    const w = Math.max(1, Math.floor(0.15 * fs));
    const pref = new Float64Array(n + 1);
    for (let i = 0; i < n; i++) pref[i + 1] = pref[i] + sq[i];
    const integ = new Float64Array(n), lead = Math.floor(w / 2);
    for (let i = 0; i < n; i++) {
      const a = Math.max(0, i - lead), b = Math.min(n, i - lead + w);
      integ[i] = (pref[b] - pref[a]) / w;
    }
    const top = percentile(integ, 99.5);
    if (!(top > 0)) return { r: [], xf };
    let cand = findPeaks(integ, 0.03 * top, Math.max(1, Math.floor(0.25 * fs)));
    if (!cand.length) return { r: [], xf };
    const h = cand.map(k => integ[k]), m = h.length;
    const local = new Float64Array(m);
    for (let i = 0; i < m; i++) {                         // median_filter(size=31, mode='nearest')
      const win = [];
      for (let k = i - 15; k <= i + 15; k++) win.push(h[Math.min(m - 1, Math.max(0, k))]);
      win.sort((a, b) => a - b);
      local[i] = win[15];
    }
    cand = cand.filter((_, i) => h[i] >= 0.3 * local[i]);
    const half = Math.floor(0.06 * fs), r = new Set();
    for (const cc of cand) {
      const lo = Math.max(0, cc - half), hi2 = Math.min(n, cc + half + 1);
      let best = lo, bv = -1;
      for (let i = lo; i < hi2; i++) { const v = Math.abs(xf[i]); if (v > bv) { bv = v; best = i; } }
      r.add(best);
    }
    return { r: Array.from(r).sort((a, b) => a - b), xf };
  }

  /* ------------------------------------------------------------ ویژگی‌های یک پنجره */
  function windowFeatures(xf, r, fs, t0, t1) {
    const out = {}; for (const k of FEATURES) out[k] = NaN;
    const b = r.filter(v => v >= t0 && v < t1);
    out.n_beats = b.length;
    if (b.length < 4) return out;
    const rr = [], d = [];
    for (let i = 1; i < b.length; i++) rr.push((b[i] - b[i - 1]) / fs * 1000.0);
    for (let i = 1; i < rr.length; i++) d.push(rr[i] - rr[i - 1]);
    const med = median(rr), rm = mean(rr);
    out.hr_bpm = 60000.0 / rm;
    out.rr_mean_ms = rm;
    out.sdnn_ms = std(rr, 1);
    out.rmssd_ms = Math.sqrt(mean(d.map(v => v * v)));
    out.pnn50 = mean(d.map(v => Math.abs(v) > 50 ? 1 : 0));
    out.pnn20 = mean(d.map(v => Math.abs(v) > 20 ? 1 : 0));
    out.rr_cv = std(rr, 1) / rm;
    out.rr_min_ms = Math.min(...rr);
    out.rr_max_ms = Math.max(...rr);
    out.rr_max_min_ratio = out.rr_max_ms / out.rr_min_ms;
    out.rr_mad_ms = median(rr.map(v => Math.abs(v - med)));
    out.frac_short_rr = mean(rr.map(v => v < 0.8 * med ? 1 : 0));
    out.frac_long_rr = mean(rr.map(v => v > 1.2 * med ? 1 : 0));
    let slp = 0;
    for (let i = 0; i + 1 < rr.length; i++) if (rr[i] < 0.85 * med && rr[i + 1] > 1.15 * med) slp++;
    out.short_long_pairs = slp;
    const sd1 = std(d, 1) / Math.sqrt(2);
    const sd2 = Math.sqrt(Math.max(2 * variance(rr, 1) - 0.5 * variance(d, 1), 1e-9));
    out.sd1_ms = sd1; out.sd2_ms = sd2; out.sd1_sd2 = sd1 / sd2;

    const half = Math.floor(0.25 * fs), hq = Math.floor(0.12 * fs);
    const segs = [], amps = [], widths = [];
    for (const p of b) {
      if (p - half < 0 || p + half > xf.length) continue;
      const s = xf.subarray(p - half, p + half), sd = std(s, 0);
      if (!(sd > 0)) continue;
      const sm = mean(s);
      segs.push(Float64Array.from(s, v => (v - sm) / sd));
      const q = xf.subarray(Math.max(0, p - hq), p + hq);
      let mx = -Infinity, mn = Infinity;
      for (let i = 0; i < q.length; i++) { if (q[i] > mx) mx = q[i]; if (q[i] < mn) mn = q[i]; }
      amps.push(mx - mn);
      const mq = median(q); let dm = 0;
      for (let i = 0; i < q.length; i++) dm = Math.max(dm, Math.abs(q[i] - mq));
      let cnt = 0;
      for (let i = 0; i < q.length; i++) if (Math.abs(q[i] - mq) >= 0.5 * dm) cnt++;
      widths.push(cnt / fs * 1000.0);
    }
    if (segs.length >= 4) {
      const L = segs[0].length, tpl = new Float64Array(L), col = new Float64Array(segs.length);
      for (let j = 0; j < L; j++) { for (let i = 0; i < segs.length; i++) col[i] = segs[i][j]; tpl[j] = median(col); }
      const tm = mean(tpl), ts = std(tpl, 0);
      for (let j = 0; j < L; j++) tpl[j] = (tpl[j] - tm) / (ts + 1e-9);
      const corr = segs.map(sg => { let s = 0; for (let j = 0; j < L; j++) s += sg[j] * tpl[j]; return s / L; });
      out.beat_corr_mean = mean(corr);
      out.beat_corr_min = Math.min(...corr);
      out.beat_corr_std = std(corr, 0);
      out.frac_low_corr = mean(corr.map(v => v < 0.9 ? 1 : 0));
      const am = mean(amps), wm = mean(widths);
      out.r_amp_mean = am;
      out.r_amp_cv = am > 0 ? std(amps, 0) / am : NaN;
      const amed = median(amps);
      out.r_amp_max_ratio = amed > 0 ? Math.max(...amps) / amed : NaN;
      out.qrs_width_mean_ms = wm;
      out.qrs_width_max_ms = Math.max(...widths);
      out.qrs_width_cv = wm > 0 ? std(widths, 0) / wm : NaN;
    }
    return out;
  }

  function windowBounds(nSamples, fs, wsec) {
    const n = Math.floor(wsec * fs), w = [];
    for (let i = 0; i + n <= nSamples; i += n) w.push([i, i + n]);
    return w;
  }

  /* ------------------------------------------------------------ مدل (درخت‌های تقویت‌شده) */
  function predictProba(model, row) {
    // ۱) جایگزینی مقدار خالی با میانه‌ی آموزش، ستون‌های حذف‌شده کنار گذاشته می‌شوند
    const keep = model.imputer.keep, med = model.imputer.medians;
    const x = new Float64Array(row.length);                  // شماره‌ی ویژگی‌ها همان ترتیب ۲۸ ویژگی اصلی است
    for (let j = 0; j < keep.length; j++) { const v = row[keep[j]]; x[keep[j]] = Number.isNaN(v) ? med[j] : v; }
    // ۲) جمع خروجی همه‌ی درخت‌ها
    let raw = model.gb.baseline;
    for (const t of model.gb.trees) {
      let nd = 0;
      while (t.l[nd] >= 0) {
        const v = x[t.f[nd]];
        nd = Number.isNaN(v) ? (t.m[nd] ? t.l[nd] : t.r[nd]) : (v <= t.t[nd] ? t.l[nd] : t.r[nd]);
      }
      raw += t.v[nd];
    }
    return 1 / (1 + Math.exp(-raw));
  }

  /* ------------------------------------------------------------ خواندن فایل‌ها */
  function parseHea(text) {
    const lines = text.split(/\r?\n/).map(l => l.trim()).filter(l => l && !l.startsWith('#'));
    if (!lines.length) throw new UserError('فایل .hea خالی است.');
    const h = lines[0].split(/\s+/);
    const nsig = parseInt(h[1], 10), fs = parseFloat(h[2] || '250');
    if (!(nsig >= 1)) throw new UserError('فایل .hea معتبر نیست.');
    const sigs = [];
    for (let i = 1; i <= nsig && i < lines.length; i++) {
      const t = lines[i].split(/\s+/);
      const fmt = parseInt(t[1].split(/[x:+]/)[0], 10);
      let gain = 200, base = null;
      const gm = (t[2] || '').match(/^([-+0-9.eE]+)(?:\(([-+0-9]+)\))?/);
      if (gm) { gain = parseFloat(gm[1]) || 200; if (gm[2] !== undefined) base = parseInt(gm[2], 10); }
      const adczero = t[4] !== undefined ? parseInt(t[4], 10) || 0 : 0;
      if (base === null) base = adczero;
      sigs.push({ file: t[0], fmt, gain, base, name: (t.slice(8).join(' ') || ('sig' + i)).toUpperCase() });
    }
    return { nsig, fs, nsamp: parseInt(h[3], 10) || 0, sigs };
  }

  function readDat(buf, hea, idx) {
    const u8 = new Uint8Array(buf), nsig = hea.nsig, sg = hea.sigs[idx], fmt = sg.fmt;
    if (new Set(hea.sigs.map(s => s.file)).size > 1) throw new UserError('این رکورد چند فایل .dat دارد و پشتیبانی نمی‌شود.');
    let n;
    if (fmt === 16) n = Math.floor(u8.length / (2 * nsig));
    else if (fmt === 212) n = Math.floor(u8.length * 2 / 3 / nsig);
    else if (fmt === 80) n = Math.floor(u8.length / nsig);
    else throw new UserError('قالب ذخیره‌ی این رکورد (' + fmt + ') پشتیبانی نمی‌شود. فقط قالب‌های ۱۶، ۲۱۲ و ۸۰ خوانده می‌شود.');
    if (hea.nsamp > 0 && hea.nsamp < n) n = hea.nsamp;
    const out = new Float64Array(n), dv = new DataView(buf);
    for (let i = 0; i < n; i++) {
      const k = i * nsig + idx;
      let d;
      if (fmt === 16) { d = dv.getInt16(k * 2, true); if (d === -32768) { out[i] = NaN; continue; } }
      else if (fmt === 212) {
        const o = (k >> 1) * 3;
        d = (k & 1) ? (u8[o + 2] | ((u8[o + 1] & 0xF0) << 4)) : (u8[o] | ((u8[o + 1] & 0x0F) << 8));
        if (d & 0x800) d -= 4096;
        if (d === -2048) { out[i] = NaN; continue; }
      } else { d = u8[k] - 128; }
      out[i] = (d - sg.base) / sg.gain;
    }
    return out;
  }

  function readAtr(buf) {
    const dv = new DataView(buf), n = Math.floor(buf.byteLength / 2);
    const samples = [], codes = [];
    let t = 0, i = 0;
    while (i < n) {
      const w = dv.getUint16(i * 2, true); i++;
      if (w === 0) break;
      const code = w >> 10, delta = w & 1023;
      if (code === 59) {                                // پرش بزرگ در زمان
        if (i + 1 >= n) break;
        t += dv.getUint16(i * 2, true) * 65536 + dv.getUint16((i + 1) * 2, true); i += 2; continue;
      }
      if (code === 60 || code === 61 || code === 62) continue;
      if (code === 63) { i += Math.ceil(delta / 2); continue; }
      t += delta; samples.push(t); codes.push(code);
    }
    return { samples, codes };
  }

  function readText(text, column) {
    const vals = [];
    for (const line of text.split(/\r?\n/)) {
      const parts = line.replace(/[,;\t]/g, ' ').trim().split(/\s+/);
      if (parts.length <= column) continue;
      const v = Number(parts[column]);
      if (parts[column] !== '' && Number.isFinite(v)) vals.push(v);
    }
    if (vals.length < 100) throw new UserError('در فایل عدد کافی پیدا نشد. هر خط باید یک نمونه‌ی ECG باشد.');
    return Float64Array.from(vals);
  }

  /* ------------------------------------------------------------ تحلیل کامل */
  function analyzeSignal(model, sig, fs, badSamples) {
    const wsec = Number(model.window_sec);
    const wins = windowBounds(sig.length, fs, wsec);
    if (!wins.length) throw new UserError('سیگنال کوتاه‌تر از یک پنجره‌ی تحلیل (' + wsec + ' ثانیه) است.');
    const { r, xf } = detectRPeaks(sig, fs);
    const thr = Number(model.threshold);
    const rows = [], hrs = [];
    let flagged = 0;
    wins.forEach(([t0, t1], i) => {
      const f = windowFeatures(xf, r, fs, t0, t1);
      const p = predictProba(model, FEATURES.map(k => f[k]));
      const flag = p >= thr ? 1 : 0; flagged += flag;
      const hr = Number.isNaN(f.hr_bpm) ? null : f.hr_bpm;
      if (hr !== null) hrs.push(hr);
      let truth = null;
      if (badSamples) truth = badSamples.some(s => s >= t0 && s < t1) ? 1 : 0;
      rows.push({ i, t0: Math.round(t0 / fs * 100) / 100, p: Math.round(p * 1e4) / 1e4, flag,
        hr: hr === null ? null : Math.round(hr * 10) / 10, beats: f.n_beats, truth });
    });
    return {
      windows: rows, window_sec: wsec, fs, duration_sec: Math.round(sig.length / fs * 10) / 10,
      threshold: thr, model: model.model_name || '?',
      hr_mean: hrs.length ? Math.round(mean(hrs) * 10) / 10 : null,
      flagged, has_truth: !!badSamples, _xf: xf, _r: r, _bad: badSamples || []
    };
  }

  function windowView(res, i, maxPoints) {
    maxPoints = maxPoints || 2400;
    const fs = res.fs, wsec = res.window_sec;
    const t0 = Math.floor(i * wsec * fs), t1 = Math.floor(t0 + wsec * fs);
    const y = res._xf.subarray(t0, t1);
    const step = Math.max(1, Math.ceil(y.length / maxPoints));
    const ys = [];
    for (let k = 0; k < y.length; k += step) ys.push(Math.round(y[k] * 1000) / 1000);
    return {
      t0: t0 / fs, dt: step / fs, window_sec: wsec, y: ys,
      r: res._r.filter(v => v >= t0 && v < t1).map(v => Math.floor((v - t0) / step)),
      bad: res._bad.filter(v => v >= t0 && v < t1).map(v => Math.floor((v - t0) / step))
    };
  }

  /* ------------------------------------------------------------ رابط برای صفحه */
  const CACHE = new Map();
  let COUNTER = 0;

  function status() {
    const m = root.HEART_MODEL;
    if (!m) return { model_loaded: false, error: 'model.js not found', model_file: 'model.js' };
    return { model_loaded: true, model: m.model_name, threshold: m.threshold, window_sec: m.window_sec, model_file: 'model.js' };
  }

  async function analyzeFiles(files, opts) {
    const model = root.HEART_MODEL;
    if (!model) throw new UserError('فایل مدل (model.js) پیدا نشد. آن را کنار index.html بگذارید.');
    if (!files.length) throw new UserError('هیچ فایلی انتخاب نشده است.');
    const byName = {};
    for (const f of files) byName[f.name.toLowerCase()] = f;
    const names = Object.keys(byName);
    const hea = names.find(n => n.endsWith('.hea'));
    const txt = names.find(n => n.endsWith('.csv') || n.endsWith('.txt'));
    let sig, fs, bad = null, label;
    if (hea) {
      const stem = hea.slice(0, -4);
      if (!byName[stem + '.dat']) throw new UserError('برای رکورد «' + stem + '» فایل «' + stem + '.dat» هم لازم است. هر دو فایل (.hea و .dat) را انتخاب کنید.');
      try {
        const h = parseHea(await byName[hea].text());
        const nm = h.sigs.map(s => s.name);
        let idx = 0;
        for (const pref of ['MLII', 'II']) { const k = nm.indexOf(pref); if (k >= 0) { idx = k; break; } }
        sig = readDat(await byName[stem + '.dat'].arrayBuffer(), h, idx);
        fs = h.fs;
        if (byName[stem + '.atr']) {
          const a = readAtr(await byName[stem + '.atr'].arrayBuffer());
          bad = a.samples.filter((_, k) => ARRHYTHMIC_CODES.has(a.codes[k]));
        }
      } catch (e) {
        if (e instanceof UserError) throw e;
        throw new UserError('خواندن رکورد ممکن نشد (' + e.name + '). مطمئن شوید فایل‌های .hea و .dat مال یک رکورد هستند.');
      }
      label = stem;
    } else if (txt) {
      fs = Number(opts && opts.fs);
      if (!(fs >= 50 && fs <= 2000)) throw new UserError('برای فایل CSV یا متنی، فرکانس نمونه‌برداری (تعداد نمونه در ثانیه، مثلاً ۳۶۰) را وارد کنید.');
      sig = readText(await byName[txt].text(), parseInt((opts && opts.column) || 0, 10) || 0);
      label = txt.replace(/\.[^.]+$/, '');
    } else {
      throw new UserError('فایل پشتیبانی‌شده پیدا نشد. فایل‌های .hea و .dat (رکورد PhysioNet) یا یک فایل .csv انتخاب کنید.');
    }
    const res = analyzeSignal(model, sig, fs, bad);
    const id = 'r' + (++COUNTER);
    CACHE.set(id, res);
    while (CACHE.size > 3) CACHE.delete(CACHE.keys().next().value);
    const out = {}; for (const k of Object.keys(res)) if (k[0] !== '_') out[k] = res[k];
    out.id = id; out.label = label; out.n_samples = sig.length;
    return out;
  }

  function windowById(id, i, maxPoints) {
    const res = CACHE.get(id);
    if (!res) throw new UserError('تحلیل پیدا نشد. دوباره تحلیل کنید.');
    return windowView(res, i, maxPoints);
  }

  root.Engine = {
    FEATURES, UserError, status, analyzeFiles, windowView: windowById,
    // برای آزمون:
    _t: { butterBandpassSos, sosfiltfilt, detectRPeaks, windowFeatures, windowBounds, predictProba, parseHea, readDat, readAtr,
      readText, analyzeSignal, findPeaks }
  };
  if (typeof module !== 'undefined' && module.exports) module.exports = root.Engine;
})(typeof window !== 'undefined' ? window : globalThis);
