const Engine = (() => {
  const EPS = 1e-10;

  function simplexStd(A, b, c, initBasis = null, maxIter = 400000) {
    const m = A.length, N = c.length;
    const pre = Array.from({ length: m }, (_, i) => !!(initBasis && initBasis[i] >= 0 && b[i] >= 0));
    const nA = pre.reduce((s, p) => s + (p ? 0 : 1), 0);
    const W = N + nA + 1, R = W - 1;
    const T = new Array(m), basis = new Int32Array(m);
    let a = 0;
    for (let i = 0; i < m; i++) {
      const row = new Float64Array(W), sgn = b[i] < 0 ? -1 : 1, Ai = A[i];
      for (let j = 0; j < N; j++) row[j] = sgn * Ai[j];
      row[R] = sgn * b[i];
      if (pre[i]) basis[i] = initBasis[i]; else { row[N + a] = 1; basis[i] = N + a; a++; }
      T[i] = row;
    }
    const obj = new Float64Array(W);
    let iters = 0;

    const nzBuf = new Int32Array(W);
    function pivot(r, s) {
      const pr = T[r], pv = pr[s];
      let nn = 0;
      for (let j = 0; j < W; j++) if (pr[j] !== 0) { pr[j] /= pv; nzBuf[nn++] = j; }
      for (let i = 0; i < m; i++) {
        if (i === r) continue;
        const row = T[i], f = row[s];
        if (f !== 0) for (let t = 0; t < nn; t++) { const j = nzBuf[t]; row[j] -= f * pr[j]; }
      }
      const f = obj[s];
      if (f !== 0) for (let t = 0; t < nn; t++) { const j = nzBuf[t]; obj[j] -= f * pr[j]; }
      basis[r] = s;
    }

    function run(limitCol) {
      let degenerate = 0;
      while (true) {
        if (++iters > maxIter) return "iterlimit";
        const bland = degenerate > 50;
        let s = -1, best = -1e-9;
        for (let j = 0; j < limitCol; j++) {
          const d = obj[j];
          if (d < best) { s = j; if (bland) break; best = d; }
        }
        if (s < 0) return "optimal";
        let r = -1, ratio = Infinity;
        for (let i = 0; i < m; i++) {
          const a = T[i][s];
          if (a > 1e-9) {
            const t = T[i][R] / a;
            if (t < ratio - 1e-12 || (Math.abs(t - ratio) <= 1e-12 && basis[i] < basis[r])) { ratio = t; r = i; }
          }
        }
        if (r < 0) return "unbounded";
        degenerate = ratio < 1e-12 ? degenerate + 1 : 0;
        pivot(r, s);
      }
    }

    obj.fill(0);
    for (let i = 0; i < m; i++) {
      if (basis[i] < N) continue;
      for (let j = 0; j < N; j++) obj[j] -= T[i][j];
      obj[R] -= T[i][R];
    }
    let st = run(N);
    if (st === "iterlimit") return { status: st };
    let infeas = 0;
    for (let i = 0; i < m; i++) if (basis[i] >= N) infeas += T[i][R];
    const scale = 1 + b.reduce((s, v) => s + Math.abs(v), 0);
    if (infeas > 1e-8 * scale) return { status: "infeasible" };
    for (let i = 0; i < m; i++) {
      if (basis[i] < N) continue;
      let s = -1, big = 1e-9;
      for (let j = 0; j < N; j++) if (Math.abs(T[i][j]) > big) { big = Math.abs(T[i][j]); s = j; }
      if (s >= 0) pivot(i, s);
    }
    obj.fill(0);
    for (let j = 0; j < N; j++) obj[j] = c[j];
    for (let i = 0; i < m; i++) {
      const cb = basis[i] < N ? c[basis[i]] : 0;
      if (cb !== 0) { const row = T[i]; for (let j = 0; j < W; j++) obj[j] -= cb * row[j]; }
    }
    st = run(N);
    if (st !== "optimal") return { status: st };
    const z = new Float64Array(N);
    for (let i = 0; i < m; i++) if (basis[i] < N) z[basis[i]] = T[i][R];
    let val = 0; for (let j = 0; j < N; j++) val += c[j] * z[j];
    return { status: "optimal", z, obj: val, iters };
  }

  function normBounds(n, bounds) {
    const lo = new Array(n).fill(0), hi = new Array(n).fill(1);
    if (typeof bounds === "number") hi.fill(bounds);
    else if (bounds) for (let j = 0; j < n; j++) {
      if (bounds.lo && isFinite(bounds.lo[j])) lo[j] = Math.max(0, bounds.lo[j]);
      if (bounds.hi && isFinite(bounds.hi[j])) hi[j] = Math.min(1, bounds.hi[j]);
    }
    return { lo, hi };
  }

  function minCVaR(Y, beta, target = null, bounds = null, opts = {}) {
    const q = Y.length, n = Y[0].length;
    const grp = groupOf(n, bounds);
    if (grp && !opts._grp) opts = { ...opts, _grp: true, cuts: (opts.cuts || []).concat([{ a: grp.a, b: grp.max }]) };
    const probs = opts.probs || null;
    const mu = opts.mu ? Array.from(opts.mu) : probs ? Array.from({ length: n }, (_, j) => Y.reduce((s, y, k) => s + probs[k] * y[j], 0)) : means(Y);
    if (opts.maxReturnAtCVaR == null && q > 1500 && !opts.subset) {
      const tail = Math.ceil(q * (1 - beta));
      let x0 = new Array(n).fill(1 / n);
      if (!probs) {
        const stride = Math.ceil(q / 1024), sub = []; for (let i = 0; i < q; i += stride) sub.push(i);
        const w = minCVaR(sub.map(i => Y[i]), beta, target, bounds, { mu, subset: sub.map((_, i) => i) });
        if (w.status === "optimal") x0 = w.x;
      }
      let L = Y.map(y => -dot(y, x0));
      const inS = new Uint8Array(q);
      let S = L.map((l, i) => i).sort((p, r) => L[r] - L[p]).slice(0, Math.min(q, Math.ceil(1.25 * tail) + n + 20));
      S.forEach(i => inS[i] = 1);
      for (let it = 0; it < 60; it++) {
        const res = minCVaR(Y, beta, target, bounds, { ...opts, mu, subset: S });
        if (res.status !== "optimal") return res;
        L = Y.map(y => -dot(y, res.x));
        const viol = []; for (let i = 0; i < q; i++) if (!inS[i] && L[i] - res.VaR > 1e-12) viol.push(i);
        if (!viol.length) return { ...res, rounds: it + 1, subsetSize: S.length };
        viol.sort((p, r) => L[r] - L[p]).slice(0, Math.max(Math.ceil(tail / 4), 50)).forEach(i => { inS[i] = 1; S.push(i); });
      }
      return { status: "iterlimit" };
    }
    const idx = opts.subset || null, qs = idx ? idx.length : q, Ys = idx ? idx.map(i => Y[i]) : Y;
    const pk = i => (probs ? probs[idx ? idx[i] : i] : 1 / q);
    const { lo, hi } = normBounds(n, bounds);
    const capRows = [], loRows = [];
    for (let j = 0; j < n; j++) { if (hi[j] < 1 - 1e-12) capRows.push(j); if (lo[j] > 1e-12) loRows.push(j); }
    return cvarCore(Ys, qs, n, pk, beta, mu, target, lo, hi, capRows, loRows, opts, Y);
  }
  function cvarCore(Y, q, n, pk, beta, mu, target, lo, hi, capRows, loRows, opts, Yfull) {
    const k = 1 / (1 - beta), maxRet = opts.maxReturnAtCVaR != null;
    const ix = 0, ia1 = n, ia2 = n + 1, iu = n + 2, is = iu + q;
    let N = is + q;
    const it = target !== null ? N++ : -1;
    const iw = N; N += capRows.length;
    const iv = N; N += loRows.length;
    const ir = maxRet ? N++ : -1;
    const cuts = opts.cuts || [], ic = N; N += cuts.length;
    const A = [], b = [], init = [];
    for (let kk = 0; kk < q; kk++) {
      const row = new Float64Array(N), y = Y[kk];
      for (let j = 0; j < n; j++) row[ix + j] = -y[j];
      row[ia1] = -1; row[ia2] = 1; row[iu + kk] = -1; row[is + kk] = 1;
      A.push(row); b.push(0); init.push(is + kk);
    }
    { const row = new Float64Array(N); for (let j = 0; j < n; j++) row[j] = 1; A.push(row); b.push(1); init.push(-1); }
    if (target !== null) {
      const row = new Float64Array(N); for (let j = 0; j < n; j++) row[j] = mu[j];
      row[it] = -1; A.push(row); b.push(target); init.push(-1);
    }
    capRows.forEach((j, i) => { const row = new Float64Array(N); row[j] = 1; row[iw + i] = 1; A.push(row); b.push(hi[j]); init.push(iw + i); });
    loRows.forEach((j, i) => { const row = new Float64Array(N); row[j] = 1; row[iv + i] = -1; A.push(row); b.push(lo[j]); init.push(-1); });
    if (maxRet) {
      const row = new Float64Array(N); row[ia1] = 1; row[ia2] = -1;
      for (let j = 0; j < q; j++) row[iu + j] = k * pk(j);
      row[ir] = 1; A.push(row); b.push(opts.maxReturnAtCVaR); init.push(opts.maxReturnAtCVaR >= 0 ? ir : -1);
    }
    cuts.forEach((cut, i) => { const row = new Float64Array(N); for (let j = 0; j < n; j++) row[j] = cut.a[j]; row[ic + i] = 1; A.push(row); b.push(cut.b); init.push(cut.b >= 0 ? ic + i : -1); });
    const c = new Float64Array(N);
    if (maxRet) for (let j = 0; j < n; j++) c[j] = -mu[j];
    else { c[ia1] = 1; c[ia2] = -1; for (let j = 0; j < q; j++) c[iu + j] = k * pk(j); }
    const res = simplexStd(A, b, c, Int32Array.from(init));
    if (res.status !== "optimal") return { status: res.status };
    const x = Array.from(res.z.slice(0, n), v => (Math.abs(v) < 1e-12 ? 0 : v));
    const CVaR = maxRet ? sampleCVaR(Yfull, x, beta) : res.obj;
    return { status: "optimal", x, VaR: res.z[ia1] - res.z[ia2], CVaR, iters: res.iters, expRet: dot(mu, x) };
  }

  function matvec(V, x) { return V.map(r => r.reduce((s, v, j) => s + v * x[j], 0)); }
  function minCVaRVol(Y, beta, target, bounds, opts, V, smax, seeds) {
    if (!V || !(smax > 0)) return minCVaR(Y, beta, target, bounds, opts);
    const n = Y[0].length, mu = opts.mu ? Array.from(opts.mu) : means(Y);
    if (mvCost(n, bounds) < 4e8) {
      const mv = minVariance(mu, V, opts.maxReturnAtCVaR != null ? null : target, bounds);
      if (mv.status !== "optimal") return { status: mv.status };
      if (Math.sqrt(mv.variance) > smax * (1 + 1e-9)) return { status: "volinfeasible", minVol: Math.sqrt(mv.variance) };
    }
    const cuts = [];
    const addCut = x => { const Vx = matvec(V, x), sg = Math.sqrt(Math.max(1e-30, dot(x, Vx))); cuts.push({ a: Vx.map(v => v / sg), b: smax }); return sg; };
    (seeds || []).forEach(x => { if (x) addCut(x); });
    for (let it = 0; it < 300; it++) {
      const r = minCVaR(Y, beta, target, bounds, { ...opts, mu, cuts: (opts.cuts || []).concat(cuts) });
      if (r.status !== "optimal") return r;
      const sg = Math.sqrt(Math.max(0, quad(V, r.x)));
      if (sg <= smax * (1 + 1e-7)) return { ...r, vol: sg, cutRounds: it + 1, capBinding: sg >= smax * (1 - 1e-6) };
      addCut(r.x);
    }
    return { status: "iterlimit" };
  }

  function numpyIntegers(seed, high, size) {
    const MULT_A = 0x931e8875, INIT_A = 0x43b0d7e5, INIT_B = 0x8b51f9dd, MULT_B = 0x58f38ded, MIX_L = 0xca01f9dd, MIX_R = 0x4973f715;
    const hc = [INIT_A];
    const hashmix = v => { v = (v ^ hc[0]) >>> 0; hc[0] = Math.imul(hc[0], MULT_A) >>> 0; v = Math.imul(v, hc[0]) >>> 0; return (v ^ (v >>> 16)) >>> 0; };
    const mix = (x, y) => { let r = (Math.imul(MIX_L, x) - Math.imul(MIX_R, y)) >>> 0; return (r ^ (r >>> 16)) >>> 0; };
    const ent = []; let s = BigInt(seed); do { ent.push(Number(s & 0xFFFFFFFFn)); s >>= 32n; } while (s > 0n);
    const pool = new Array(4);
    for (let i = 0; i < 4; i++) pool[i] = hashmix(i < ent.length ? ent[i] : 0);
    for (let a = 0; a < 4; a++) for (let d = 0; d < 4; d++) if (a !== d) pool[d] = mix(pool[d], hashmix(pool[a]));
    for (let a = 4; a < ent.length; a++) for (let d = 0; d < 4; d++) pool[d] = mix(pool[d], hashmix(ent[a]));
    let hb = INIT_B; const w32 = [];
    for (let i = 0; i < 8; i++) { let v = pool[i % 4]; v = (v ^ hb) >>> 0; hb = Math.imul(hb, MULT_B) >>> 0; v = Math.imul(v, hb) >>> 0; w32.push((v ^ (v >>> 16)) >>> 0); }
    const u64 = i => (BigInt(w32[2 * i + 1]) << 32n) | BigInt(w32[2 * i]);
    const M128 = (1n << 128n) - 1n, M64 = (1n << 64n) - 1n, MULT = 0x2360ED051FC65DA44385DF649FCCF645n;
    const initstate = (u64(0) << 64n) | u64(1), initseq = (u64(2) << 64n) | u64(3);
    let st = 0n; const inc = ((initseq << 1n) | 1n) & M128;
    const step = () => { st = (st * MULT + inc) & M128; };
    step(); st = (st + initstate) & M128; step();
    const next64 = () => { step(); const x = ((st >> 64n) ^ st) & M64, r = st >> 122n; return ((x >> r) | (x << ((64n - r) & 63n))) & M64; };
    let has32 = false, buf32 = 0;
    const next32 = () => { if (has32) { has32 = false; return buf32; } const v = next64(); has32 = true; buf32 = Number(v >> 32n); return Number(v & 0xFFFFFFFFn); };
    const rng = high - 1, excl = rng + 1, out = new Int32Array(size);
    const threshold = (0xFFFFFFFF - rng) % excl;
    for (let i = 0; i < size; i++) {
      let m = BigInt(next32()) * BigInt(excl), left = Number(m & 0xFFFFFFFFn);
      if (left < excl) while (left < threshold) { m = BigInt(next32()) * BigInt(excl); left = Number(m & 0xFFFFFFFFn); }
      out[i] = Number(m >> 32n);
    }
    return out;
  }

  function tailContrib(Y, x, beta) {
    const q = Y.length, n = x.length, L = Y.map(y => -dot(y, x));
    const order = L.map((l, i) => i).sort((a, b) => L[b] - L[a]), tailMass = q * (1 - beta);
    const c = new Array(n).fill(0); let used = 0;
    for (const i of order) {
      if (used >= tailMass - 1e-12) break;
      const w = Math.min(1, tailMass - used); used += w;
      for (let j = 0; j < n; j++) c[j] += w * (-Y[i][j] * x[j]);
    }
    return c.map(v => v / tailMass);
  }

  function mvCost(n, bounds) {
    const { lo, hi } = normBounds(n, bounds);
    let t = groupOf(n, bounds) ? 4 : 2; for (let j = 0; j < n; j++) t *= hi[j] < 1 - 1e-12 ? 3 : 2;
    return t * Math.pow(n + 2, 3) / 3;
  }
  function groupOf(n, bounds) {
    const g = bounds && typeof bounds === "object" ? bounds.group : null;
    if (!g || !Array.isArray(g.idx) || !g.idx.length || !(g.max >= 0) || g.max >= 1 - 1e-12) return null;
    const a = new Array(n).fill(0); g.idx.forEach(j => { if (j >= 0 && j < n) a[j] = 1; });
    return { a, max: g.max };
  }
  function maxReturnPortfolio(m, bounds) {
    const n = m.length, { lo, hi } = normBounds(n, bounds), grp = groupOf(n, bounds);
    const x = lo.slice(); let left = 1 - x.reduce((a, v) => a + v, 0);
    let gLeft = grp ? grp.max - x.reduce((s, v, j) => s + grp.a[j] * v, 0) : Infinity;
    if (left < -1e-12 || gLeft < -1e-12) return null;
    m.map((v, j) => j).sort((a, d) => m[d] - m[a]).forEach(j => {
      let add = Math.min(hi[j] - x[j], left); if (grp && grp.a[j]) add = Math.min(add, gLeft);
      if (add > 0) { x[j] += add; left -= add; if (grp && grp.a[j]) gLeft -= add; }
    });
    return left > 1e-9 ? null : x;
  }

  function minVariance(mu, V, target = null, bounds = null) {
    const n = mu.length, { lo, hi } = normBounds(n, bounds), grp = groupOf(n, bounds);
    const gOK = x => !grp || dot(grp.a, x) <= grp.max + 1e-9;
    const radix = hi.map(h => (h < 1 - 1e-12 ? 3 : 2));
    const total = radix.reduce((a, r) => a * r, 1);
    if (total > 600000) return { status: "toolarge" };
    let best = null;
    const st = new Int8Array(n);
    for (let code = 0; code < total; code++) {
      let c = code, nf = 0;
      for (let j = 0; j < n; j++) { st[j] = c % radix[j]; c = Math.floor(c / radix[j]); if (st[j] === 1) nf++; }
      const F = [], fixedVal = new Array(n).fill(null);
      for (let j = 0; j < n; j++) { if (st[j] === 1) F.push(j); else fixedVal[j] = st[j] === 0 ? lo[j] : hi[j]; }
      let fixedSum = 0, fixedMu = 0;
      for (let j = 0; j < n; j++) if (fixedVal[j] !== null) { fixedSum += fixedVal[j]; fixedMu += mu[j] * fixedVal[j]; }
      if (nf === 0) {
        if (Math.abs(fixedSum - 1) > 1e-9 || (target !== null && fixedMu < target - 1e-9)) continue;
        const x = fixedVal.slice(); if (!gOK(x)) continue;
        const v = quad(V, x);
        if (!best || v < best.variance - 1e-15) best = { x, variance: v };
        continue;
      }
      let fixedG = 0; if (grp) for (let j = 0; j < n; j++) if (fixedVal[j] !== null) fixedG += grp.a[j] * fixedVal[j];
      for (const active of target !== null ? [false, true] : [false]) for (const gAct of grp ? [false, true] : [false]) {
        const iT = nf + 1, iG = nf + 1 + (active ? 1 : 0), dim = nf + 1 + (active ? 1 : 0) + (gAct ? 1 : 0);
        const M = Array.from({ length: dim }, () => new Float64Array(dim + 1));
        for (let a = 0; a < nf; a++) {
          for (let bb = 0; bb < nf; bb++) M[a][bb] = 2 * V[F[a]][F[bb]];
          let rhs = 0; for (let j = 0; j < n; j++) if (fixedVal[j]) rhs -= 2 * V[F[a]][j] * fixedVal[j];
          M[a][nf] = -1; if (active) M[a][iT] = -mu[F[a]]; if (gAct) M[a][iG] = -grp.a[F[a]];
          M[a][dim] = rhs;
        }
        for (let a = 0; a < nf; a++) { M[nf][a] = 1; if (active) M[iT][a] = mu[F[a]]; if (gAct) M[iG][a] = grp.a[F[a]]; }
        M[nf][dim] = 1 - fixedSum;
        if (active) M[iT][dim] = target - fixedMu;
        if (gAct) M[iG][dim] = grp.max - fixedG;
        const sol = gaussSolve(M, dim);
        if (!sol) continue;
        const x = fixedVal.map(v => v === null ? 0 : v);
        let ok = true;
        for (let a = 0; a < nf; a++) {
          const v = sol[a], j = F[a];
          if (v < lo[j] - 1e-9 || v > hi[j] + 1e-9) { ok = false; break; }
          x[j] = Math.min(hi[j], Math.max(lo[j], v));
        }
        if (!ok) continue;
        if (target !== null && dot(mu, x) < target - 1e-9) continue;
        if (!gOK(x)) continue;
        const v = quad(V, x);
        if (!best || v < best.variance - 1e-15) best = { x, variance: v };
      }
    }
    if (!best) return { status: "infeasible" };
    return { status: "optimal", x: best.x, variance: best.variance, expRet: dot(mu, best.x) };
  }

  function gaussSolve(M, n) {
    for (let col = 0; col < n; col++) {
      let p = col, big = Math.abs(M[col][col]);
      for (let r = col + 1; r < n; r++) if (Math.abs(M[r][col]) > big) { big = Math.abs(M[r][col]); p = r; }
      if (big < 1e-14) return null;
      if (p !== col) { const t = M[p]; M[p] = M[col]; M[col] = t; }
      for (let r = 0; r < n; r++) {
        if (r === col) continue;
        const f = M[r][col] / M[col][col];
        if (f !== 0) for (let j = col; j <= n; j++) M[r][j] -= f * M[col][j];
      }
    }
    const x = new Float64Array(n);
    for (let i = 0; i < n; i++) x[i] = M[i][n] / M[i][i];
    return x;
  }

  function dot(a, b) { let s = 0; for (let i = 0; i < a.length; i++) s += a[i] * b[i]; return s; }
  function quad(V, x) { let s = 0; for (let i = 0; i < x.length; i++) for (let j = 0; j < x.length; j++) s += x[i] * V[i][j] * x[j]; return s; }
  function means(Y) {
    const n = Y[0].length, mu = new Array(n).fill(0);
    for (const y of Y) for (let j = 0; j < n; j++) mu[j] += y[j];
    return mu.map(v => v / Y.length);
  }
  function cov(Y) {
    const q = Y.length, n = Y[0].length, mu = means(Y);
    const V = Array.from({ length: n }, () => new Array(n).fill(0));
    for (const y of Y) for (let i = 0; i < n; i++) for (let j = 0; j < n; j++) V[i][j] += (y[i] - mu[i]) * (y[j] - mu[j]);
    return V.map(r => r.map(v => v / (q - 1)));
  }
  function portLosses(Y, x) { return Y.map(y => -dot(y, x)); }
  function quantile(arr, p) {
    const s = Float64Array.from(arr).sort(), h = (s.length - 1) * p, lo = Math.floor(h);
    return lo + 1 < s.length ? s[lo] + (h - lo) * (s[lo + 1] - s[lo]) : s[lo];
  }
  function empiricalCVaR(Y, x, beta) {
    const L = portLosses(Y, x), v = quantile(L, beta), tail = L.filter(l => l >= v);
    return { VaR: v, CVaR: tail.reduce((a, b) => a + b, 0) / tail.length };
  }
  function sampleCVaR(Y, x, beta) {
    const L = Float64Array.from(portLosses(Y, x)).sort().reverse(), q = L.length, tailMass = q * (1 - beta);
    let acc = 0, used = 0, i = 0;
    while (used < tailMass - 1e-12 && i < q) { const w = Math.min(1, tailMass - used); acc += w * L[i]; used += w; i++; }
    return acc / tailMass;
  }
  function moments(a) {
    const n = a.length, m = a.reduce((s, v) => s + v, 0) / n;
    let m2 = 0, m3 = 0, m4 = 0;
    for (const v of a) { const d = v - m; m2 += d * d; m3 += d * d * d; m4 += d * d * d * d; }
    m2 /= n; m3 /= n; m4 /= n;
    return { mean: m, sd: Math.sqrt(m2 * n / (n - 1)), skew: m3 / Math.pow(m2, 1.5), exkurt: m4 / (m2 * m2) - 3 };
  }

  function normPpf(p) {
    const a = [-3.969683028665376e+01, 2.209460984245205e+02, -2.759285104469687e+02, 1.383577518672690e+02, -3.066479806614716e+01, 2.506628277459239e+00];
    const b = [-5.447609879822406e+01, 1.615858368580409e+02, -1.556989798598866e+02, 6.680131188771972e+01, -1.328068155288572e+01];
    const c = [-7.784894002430293e-03, -3.223964580411365e-01, -2.400758277161838e+00, -2.549732539343734e+00, 4.374664141464968e+00, 2.938163982698783e+00];
    const d = [7.784695709041462e-03, 3.224671290700398e-01, 2.445134137142996e+00, 3.754408661907416e+00];
    const pl = 0.02425;
    let q, r;
    if (p < pl) { q = Math.sqrt(-2 * Math.log(p)); return (((((c[0]*q+c[1])*q+c[2])*q+c[3])*q+c[4])*q+c[5]) / ((((d[0]*q+d[1])*q+d[2])*q+d[3])*q+1); }
    if (p > 1 - pl) { q = Math.sqrt(-2 * Math.log(1 - p)); return -(((((c[0]*q+c[1])*q+c[2])*q+c[3])*q+c[4])*q+c[5]) / ((((d[0]*q+d[1])*q+d[2])*q+d[3])*q+1); }
    q = p - 0.5; r = q * q;
    return (((((a[0]*r+a[1])*r+a[2])*r+a[3])*r+a[4])*r+a[5])*q / (((((b[0]*r+b[1])*r+b[2])*r+b[3])*r+b[4])*r+1);
  }
  function erfc(x) {
    const z = Math.abs(x), t = 1 / (1 + 0.5 * z);
    const r = t * Math.exp(-z*z - 1.26551223 + t*(1.00002368 + t*(0.37409196 + t*(0.09678418 + t*(-0.18628806 + t*(0.27886807 + t*(-1.13520398 + t*(1.48851587 + t*(-0.82215223 + t*0.17087277)))))))));
    return x >= 0 ? r : 2 - r;
  }
  const normSf = z => 0.5 * erfc(z / Math.SQRT2);

  function shapiro(data) {
    const x = Float64Array.from(data).sort(), n = x.length;
    if (n < 3) return null;
    const nn2 = Math.floor(n / 2), a = new Float64Array(nn2);
    const poly = (cc, v) => { let r = cc[cc.length - 1]; for (let i = cc.length - 2; i >= 0; i--) r = r * v + cc[i]; return r; };
    const c1 = [0, 0.221157, -0.147981, -2.07119, 4.434685, -2.706056];
    const c2 = [0, 0.042981, -0.293762, -1.752461, 5.682633, -3.582633];
    if (n === 3) a[0] = Math.SQRT1_2;
    else {
      const m = new Float64Array(nn2); let summ2 = 0;
      for (let i = 0; i < nn2; i++) { m[i] = normPpf((i + 1 - 0.375) / (n + 0.25)); summ2 += m[i] * m[i]; }
      summ2 *= 2; const ssumm2 = Math.sqrt(summ2), rsn = 1 / Math.sqrt(n);
      const a1 = poly(c1, rsn) - m[0] / ssumm2;
      let i1, fac;
      if (n > 5) {
        i1 = 3; const a2 = -m[1] / ssumm2 + poly(c2, rsn);
        fac = Math.sqrt((summ2 - 2 * m[0] * m[0] - 2 * m[1] * m[1]) / (1 - 2 * a1 * a1 - 2 * a2 * a2));
        a[1] = a2;
      } else { i1 = 2; fac = Math.sqrt((summ2 - 2 * m[0] * m[0]) / (1 - 2 * a1 * a1)); }
      a[0] = a1;
      for (let i = i1; i <= nn2; i++) a[i - 1] = -m[i - 1] / fac;
    }
    const mean = x.reduce((s, v) => s + v, 0) / n;
    let num = 0, ssa = 0, ssx = 0;
    for (let i = 0; i < nn2; i++) { num += a[i] * (x[n - 1 - i] - x[i]); ssa += 2 * a[i] * a[i]; }
    for (let i = 0; i < n; i++) ssx += (x[i] - mean) * (x[i] - mean);
    if (ssx <= 0) return null;
    const w = Math.min(1, (num * num) / (ssa * ssx));
    let pw;
    if (n === 3) {
      pw = Math.max(0, 1.90985931710274 * (Math.asin(Math.sqrt(w)) - 1.04719755119660));
    } else {
      const w1 = Math.log(1 - w), xx = Math.log(n);
      let mm, s, y;
      if (n <= 11) {
        const gamma = poly([-2.273, 0.459], n);
        if (w1 >= gamma) return { W: w, p: 1e-99 };
        y = -Math.log(gamma - w1);
        mm = poly([0.544, -0.39978, 0.025054, -6.714e-4], n);
        s = Math.exp(poly([1.3822, -0.77857, 0.062767, -0.0020322], n));
      } else {
        y = w1;
        mm = poly([-1.5861, -0.31082, -0.083751, 0.0038915], xx);
        s = Math.exp(poly([-0.4803, -0.082676, 0.0030302], xx));
      }
      pw = normSf((y - mm) / s);
    }
    return { W: w, p: pw };
  }

  const normPdf = z => Math.exp(-0.5 * z * z) / Math.sqrt(2 * Math.PI);
  const T5 = {
    cdf(t) { const th = Math.atan(t / Math.sqrt(5)), c = Math.cos(th), s = Math.sin(th); return 0.5 + (th + s * c * (1 + (2 / 3) * c * c)) / Math.PI; },
    pdf(t) { return 2 / (Math.sqrt(5 * Math.PI) * 0.75 * Math.sqrt(Math.PI)) * Math.pow(1 + t * t / 5, -3); },
    ppf(p) { let lo = -200, hi = 200; for (let i = 0; i < 200; i++) { const mid = (lo + hi) / 2; if (T5.cdf(mid) < p) lo = mid; else hi = mid; if (hi - lo < 1e-13) break; } return (lo + hi) / 2; }
  };
  function ellipticalConsts(beta, dist) {
    if (dist === "normal") { const z = normPpf(beta); return { cVaR: z, cCVaR: normPdf(z) / (1 - beta) }; }
    const df = 5, tq = T5.ppf(beta), sc = Math.sqrt((df - 2) / df);
    return { cVaR: sc * tq, cCVaR: sc * (T5.pdf(tq) / (1 - beta)) * ((df + tq * tq) / (df - 1)) };
  }
  function ellipticalOptimum(m, V, c, target, bounds) {
    const n = m.length, gmv = minVariance(m, V, null, bounds);
    if (gmv.status !== "optimal") return { status: gmv.status };
    const x0 = maxReturnPortfolio(m, bounds); if (!x0) return { status: "infeasible" };
    const rHi = dot(m, x0);
    const rLo = Math.max(target ?? -Infinity, gmv.expRet);
    const f = x => -dot(m, x) + c * Math.sqrt(Math.max(0, quad(V, x)));
    const at = r => { const s = minVariance(m, V, r, bounds); return s.status === "optimal" ? { x: s.x, v: f(s.x) } : null; };
    if (rLo >= rHi - 1e-12) { const p = at(Math.min(rLo, rHi)); return p ? { status: "optimal", x: p.x, cvar: p.v } : { status: "infeasible" }; }
    let a = rLo, d = rHi; const g = (Math.sqrt(5) - 1) / 2;
    let x1 = d - g * (d - a), x2 = a + g * (d - a), f1 = at(x1), f2 = at(x2);
    for (let i = 0; i < 60 && d - a > 1e-10; i++) {
      if (f1.v <= f2.v) { d = x2; x2 = x1; f2 = f1; x1 = d - g * (d - a); f1 = at(x1); }
      else { a = x1; x1 = x2; f1 = f2; x2 = a + g * (d - a); f2 = at(x2); }
    }
    let best = f1.v <= f2.v ? f1 : f2;
    for (const r of [rLo, rHi]) { const p = at(r); if (p && p.v < best.v) best = p; }
    return { status: "optimal", x: best.x, cvar: best.v };
  }
  function cholesky(V) {
    const n = V.length, L = Array.from({ length: n }, () => new Float64Array(n));
    for (let i = 0; i < n; i++) for (let j = 0; j <= i; j++) {
      let s = V[i][j]; for (let k = 0; k < j; k++) s -= L[i][k] * L[j][k];
      if (i === j) { if (s <= 0) return null; L[i][i] = Math.sqrt(s); } else L[i][j] = s / L[j][j];
    }
    return L;
  }
  function lgamma(z) {
    const g = 7, c = [0.99999999999980993, 676.5203681218851, -1259.1392167224028, 771.32342877765313, -176.61502916214059, 12.507343278686905, -0.13857109526572012, 9.9843695780195716e-6, 1.5056327351493116e-7];
    if (z < 0.5) return Math.log(Math.PI / Math.sin(Math.PI * z)) - lgamma(1 - z);
    z -= 1; let x = c[0]; for (let i = 1; i < g + 2; i++) x += c[i] / (z + i);
    const t = z + g + 0.5; return 0.5 * Math.log(2 * Math.PI) + (z + 0.5) * Math.log(t) - t + Math.log(x);
  }
  function gammp(a, x) {
    if (x <= 0) return 0;
    const gln = lgamma(a);
    if (x < a + 1) { let ap = a, sum = 1 / a, del = sum; for (let n = 0; n < 500; n++) { ap++; del *= x / ap; sum += del; if (Math.abs(del) < Math.abs(sum) * 1e-15) break; } return sum * Math.exp(-x + a * Math.log(x) - gln); }
    let b = x + 1 - a, c = 1e300, d = 1 / b, h = d;
    for (let i = 1; i < 500; i++) { const an = -i * (i - a); b += 2; d = an * d + b; if (Math.abs(d) < 1e-300) d = 1e-300; c = b + an / c; if (Math.abs(c) < 1e-300) c = 1e-300; d = 1 / d; const del = d * c; h *= del; if (Math.abs(del - 1) < 1e-15) break; }
    return 1 - Math.exp(-x + a * Math.log(x) - gln) * h;
  }
  function chi2Ppf(p, k) {
    const a = k / 2, z = normPpf(p);
    let x = Math.max(1e-8, k * Math.pow(1 - 2 / (9 * k) + z * Math.sqrt(2 / (9 * k)), 3));
    const lc = -a * Math.log(2) - lgamma(a);
    for (let i = 0; i < 50; i++) {
      const F = gammp(a, x / 2) - p, pdf = Math.exp(lc + (a - 1) * Math.log(x) - x / 2);
      let nx = x - F / pdf; if (!(nx > 0)) nx = x / 2;
      if (Math.abs(nx - x) < 1e-12 * x) { x = nx; break; } x = nx;
    }
    return x;
  }
  const SOBOL_INIT = [[1, 0, [1]], [2, 1, [1, 3]], [3, 1, [1, 3, 1]], [3, 2, [1, 1, 1]], [4, 1, [1, 1, 3, 3]], [4, 4, [1, 3, 5, 13]],
    [5, 2, [1, 1, 5, 5, 17]], [5, 4, [1, 1, 5, 5, 5]], [5, 7, [1, 1, 7, 11, 19]], [5, 11, [1, 1, 5, 1, 1]], [5, 13, [1, 1, 1, 3, 11]],
    [5, 14, [1, 3, 5, 5, 31]], [6, 1, [1, 3, 3, 9, 7, 49]], [6, 13, [1, 1, 1, 15, 21, 21]], [6, 16, [1, 3, 1, 13, 27, 49]]];
  const SOBOL_MAXDIM = SOBOL_INIT.length + 1;
  function sobolPoints(size, dim, rnd) {
    if (dim > SOBOL_MAXDIM) return null;
    const V = [];
    for (let d = 0; d < dim; d++) {
      const v = new Uint32Array(33);
      if (d === 0) for (let k = 1; k <= 32; k++) v[k] = (1 << (32 - k)) >>> 0;
      else {
        const [s, a, mm] = SOBOL_INIT[d - 1];
        for (let k = 1; k <= s; k++) v[k] = (mm[k - 1] << (32 - k)) >>> 0;
        for (let k = s + 1; k <= 32; k++) {
          let x = (v[k - s] ^ (v[k - s] >>> s)) >>> 0;
          for (let i = 1; i < s; i++) if ((a >>> (s - 1 - i)) & 1) x = (x ^ v[k - i]) >>> 0;
          v[k] = x;
        }
      }
      V.push(v);
    }
    const shift = Array.from({ length: dim }, () => (Math.floor(rnd() * 4294967296)) >>> 0);
    const X = new Uint32Array(dim), out = [];
    for (let i = 0; i < size; i++) {
      if (i > 0) { let c = 1, j = i - 1; while (j & 1) { j >>>= 1; c++; } for (let d = 0; d < dim; d++) X[d] = (X[d] ^ V[d][c]) >>> 0; }
      const u = new Float64Array(dim);
      for (let d = 0; d < dim; d++) u[d] = (((X[d] ^ shift[d]) >>> 0) + 0.5) / 4294967296;
      out.push(u);
    }
    return out;
  }
  function rng(seed) { let a = seed >>> 0; return () => { a |= 0; a = a + 0x6D2B79F5 | 0; let t = Math.imul(a ^ a >>> 15, 1 | a); t = t + Math.imul(t ^ t >>> 7, 61 | t) ^ t; return ((t ^ t >>> 14) >>> 0) / 4294967296; }; }
  function simulate(m, L, size, dist, kind, seed) {
    const n = m.length, rnd = rng(seed * 2654435761 + 17), tdim = dist === "t5" ? n + 1 : n;
    let U = kind === "sobol" ? sobolPoints(size, tdim, rnd) : null;
    if (!U) { U = []; for (let i = 0; i < size; i++) { const u = new Float64Array(tdim); for (let d = 0; d < tdim; d++) u[d] = (rnd() + 1e-12) / (1 + 2e-12); U.push(u); } }
    const sc = dist === "t5" ? Math.sqrt(3 / 5) : 1, Y = [];
    for (const u of U) {
      const z = new Float64Array(n); for (let d = 0; d < n; d++) z[d] = normPpf(u[d]);
      const w = dist === "t5" ? Math.sqrt(5 / chi2Ppf(u[n], 5)) : 1;
      const y = new Float64Array(n);
      for (let i = 0; i < n; i++) { let s = 0; for (let k = 0; k <= i; k++) s += L[i][k] * z[k]; y[i] = m[i] + sc * w * s; }
      Y.push(y);
    }
    return Y;
  }

  return { simplexStd, minCVaR, minVariance, mvCost, normBounds, groupOf, maxReturnPortfolio, tailContrib, means, cov, dot, quad, portLosses, quantile,
           empiricalCVaR, sampleCVaR, moments, shapiro, normPpf,
           T5, ellipticalConsts, ellipticalOptimum, cholesky, chi2Ppf, sobolPoints, simulate, SOBOL_MAXDIM, numpyIntegers, gammp, minCVaRVol, matvec };
})();
if (typeof module !== "undefined") module.exports = Engine;
