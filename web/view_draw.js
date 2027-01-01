/* Paints a home's 360 degree view from its stored layers, in the browser.
   p = {a: 7 x 120 angle codes (0-86), c: 4 x 120 what stands there, w: 2 x 120 water from/to (255 none)}: for every 3 degrees, how high the land, trees and buildings reach at
   0-25 m, 80 m, 250 m, 800 m, 2.5 km, 8 km and 30 km. Heights, distances and what is there are measured; roof shapes, tree crowns, fields and clouds are drawn in. */
const View = (() => {
  const LO = -Math.sqrt(8), SPAN = Math.sqrt(8) + Math.sqrt(50), dec = v => { const q = v / 86 * SPAN + LO; return Math.sign(q) * q * q; };
  const DIST = [11, 45, 140, 460, 1400, 4500, 15000], DEG = 57.2958, N = 120;
  const h2 = (i, j) => { let n = (Math.imul(i, 374761393) + Math.imul(j, 668265263)) | 0; n = Math.imul(n ^ (n >>> 13), 1274126177); return ((n ^ (n >>> 16)) & 0xffff) / 65535; };
  const vn = (u, v) => { const i = Math.floor(u), j = Math.floor(v); let a = u - i, b = v - j; a = a * a * (3 - 2 * a); b = b * b * (3 - 2 * b); return (h2(i, j) * (1 - a) + h2(i + 1, j) * a) * (1 - b) + (h2(i, j + 1) * (1 - a) + h2(i + 1, j + 1) * a) * b; };
  const ROOF = [[.37, .39, .42], [.43, .44, .46], [.47, .41, .37], [.34, .35, .37], [.52, .41, .34]], WALL = [[.93, .91, .86], [.88, .85, .77], [.74, .70, .63], [.91, .91, .90], [.80, .66, .56]];
  const HZ = [.70, .78, .86], haze = d => 1 - Math.exp(-Math.pow(d / 26000, .9));
  /* canvas size follows the width asked for; up and down are degrees above and below eye level */
  function draw(cv, p, o = {}) {
    const px = o.px || 10, up = o.up || 15, down = o.down || -13, W = Math.round(360 * px), H = Math.round((up - down) * px), cx = cv.getContext("2d"), im = new ImageData(W, H), D = im.data, seed = o.seed || 1, A = [], top = new Float32Array(N);
    for (let k = 0; k < 7; k++) A.push(Float32Array.from({length: N}, (_, i) => dec(p.a[k][i])));
    const wl = Array.from({length: N}, (_, i) => p.w[0][i] === 255 ? null : dec(p.w[0][i])), wh = Array.from({length: N}, (_, i) => p.w[1][i] === 255 ? null : dec(p.w[1][i]));
    const kind = new Uint8Array(H), rgb = new Float32Array(H * 3), put = (r, R, G, B) => { rgb[r * 3] = R; rgb[r * 3 + 1] = G; rgb[r * 3 + 2] = B; };
    const row = e => Math.max(0, Math.min(H, Math.round((up - e) * px)));
    for (let x = 0; x < W; x++) {
      const az = (x + .5) / px, u = az / 3, i0 = Math.floor(u) % N, i1 = (i0 + 1) % N, f0 = u - Math.floor(u), f = f0 * f0 * (3 - 2 * f0);
      for (let r = 0; r < H; r++) {                                              // sky, with a little cloud
        const e = up - (r + .5) / px, a = Math.pow(Math.min(Math.max(e / 24 + .02, 0), 1), .7), q = az / 11; let c = Math.max(0, vn(q + 3 * seed, e / 1.5 + 9) * .55 + vn(q * 2.7, e / .62 + 3) * .3 + vn(q * 7, e / .3) * .15 - .52) * 1.5 * Math.min(1, Math.max(0, e / 2.5)); const w = Math.min(1, Math.min(az, 360 - az) / 4); c *= w;
        put(r, (.83 - .40 * a) * (1 - c) + .97 * c, (.89 - .26 * a) * (1 - c) + .975 * c, (.935 - .11 * a) * (1 - c) + .98 * c); kind[r] = 0;
      }
      for (let k = 6; k >= 0; k--) {
        const d = DIST[k], hz = haze(d), a0 = A[k][i0], a1 = A[k][i1], jit = (vn(az * 1.7, 40 + k) - .5) * .5, near = f0 + jit < .5 ? i0 : i1, cl = k < 4 ? p.c[k][near] : 3, other = k < 4 ? p.c[k][near === i0 ? i1 : i0] : 3;
        let e = a0 * (1 - f) + a1 * f, roof = 0, b = 0, edge = 0;
        if (cl === 1) {                                                         // buildings: flat eaves, pitched roofs, a new house every eight metres or so
          const wid = Math.max(.9, Math.min(26, 9 / d * DEG)), q = az / wid + h2(k, 5) * 3, j = Math.floor(q), t = q - j; b = (j * 7 + k * 31) | 0; e = other === 1 ? (Math.abs(a0 - a1) > 3 ? A[k][near] : e) : A[k][near];
          roof = Math.min(2.7 / d * DEG, 9); const g = h2(b, 3); edge = Math.min(t, 1 - t); if (g > .55) e -= roof * Math.max(0, 1 - edge / .16) * .85; else if (g > .3) e -= roof * Math.abs(t - .5) * 1.5; else e -= roof * .12 * (edge < .03 ? 3 : 0);
          if (d > 90 && h2(b, 8) > .6 && Math.abs(t - .25) < .035) e += Math.min(1.1 / d * DEG, 2);
        } else if (cl === 2) {                                                  // trees: crowns about six metres across
          const s = Math.max(.5, Math.min(7, 6 / d * DEG)), am = Math.min(2.4 / d * DEG, 5); if (other !== 2) { const t = Math.min(1, Math.abs(near === i0 ? .5 - f0 : f0 - .5) * 2), lowr = near === i0 ? a1 : a0; e = A[k][near] - Math.max(0, A[k][near] - Math.max(lowr, -13)) * Math.pow(1 - t, 2.2) * .85; } e += am * ((vn(az / s, k * 9 + 2) - .62) * 1.25 + (vn(az / s * 3.1, k * 9 + 5) - .5) * .42 + (vn(az / s * 9, k * 9 + 7) - .5) * .18);
        } else if (k >= 4) e += (vn(az * (k === 6 ? 1.1 : 2.2), k * 5) - .5) * (k === 6 ? .10 : .13) + (vn(az * 7, k * 5 + 1) - .5) * .05;
        else e += (vn(az * 1.3, k * 5) - .5) * Math.min(.5, .5 / d * DEG);
        if (k >= 4 && wh[near] !== null && a0 <= wh[i0] + .12 && a1 <= (wh[i1] === null ? a1 : wh[i1] + .12)) e = Math.min(e, wh[near]) - .25;      // open water out to the horizon: no land to draw
        const r0 = row(e);
        for (let r = r0; r < H; r++) {
          const ang = up - (r + .5) / px, dr = e - ang; let R, G, B, K = 1;
          if (cl === 1 && dr < 7.5 / d * DEG + roof) {
            K = 3; const q = b, kk = Math.floor(h2(q, 7) * 4.999);
            if (dr < roof) { const m = .9 + .16 * (vn(az * 3, ang * 14) - .5) + .1 * h2(q, 2); [R, G, B] = ROOF[kk].map(v => v * m); }
            else {
              const m = .90 + .12 * h2(q, 11) - .05 * (dr - roof) / Math.max(roof, .5); [R, G, B] = WALL[kk].map(v => v * m);
              if (d < 500) { const wid = Math.max(.9, Math.min(26, 9 / d * DEG)), t = (az / wid + h2(k, 5) * 3) % 1, st = 2.7 / d * DEG, s = ((dr - roof) / st), sf = s - Math.floor(s), c = (t * 4) % 1; if (s < 2.2 && sf > .22 && sf < .68 && c > .3 && c < .7 && t > .06 && t < .94) { const g = (c > .47 && c < .53) || (sf > .43 && sf < .47) ? .8 : .30; R = .55 * g + .28 * (1 - g) * .6; G = .6 * g + .33 * (1 - g) * .6; B = .66 * g + .4 * (1 - g) * .6; } }
            }
          } else if (cl === 2 && dr < 16 / d * DEG) {
            K = 2; const s = Math.max(.34, Math.min(3.4, 2.2 / d * DEG)), v = .48 + .56 * vn(az / s, ang / s * 1.15) * (1 - Math.min(.45, dr / (26 / d * DEG))) + .40 * (vn(az / s * 3.1, ang / s * 3.5) - .5) + .34 * (vn(az / s * 8, ang / s * 9) - .5) + (d < 60 ? .26 * (vn(az * 6, ang * 6.6) - .5) : 0), g = h2(Math.floor(az / (6 / d * DEG)), k); R = (.27 + .08 * g) * v; G = (.385 + .05 * g) * v; B = .165 * v;
          } else {
            const far = k >= 3, fld = far ? h2(Math.floor(az / Math.max(.8, 120 / d * DEG) + vn(az, k)), Math.floor(dr / Math.max(.10, 14 / d * DEG) + k * 7)) : .5, t1 = vn(az * (k < 2 ? 2.6 : 5), ang * (k < 2 ? 5 : 11)) - .5, t2 = vn(az * 16, ang * 26) - .5, v = .98 + .14 * t1 + (k < 3 ? .10 * t2 : .05 * t2) - (k === 0 ? .12 * Math.min(1, dr / 14) : 0);
            R = (.46 + .13 * (fld - .5) * 2 * (far ? 1 : 0)) * v; G = (.565 + .045 * (fld - .5) * 2 * (far ? 1 : 0)) * v; B = (.285 + .05 * (fld - .5) * (far ? 1 : 0)) * v;
            if (far) { const wd = vn(az * 1.9 + k * 13, dr * (k > 4 ? 9 : 5) + 3); if (wd > .62) { const m = Math.min(1, (wd - .62) * 8); R = R * (1 - m) + .25 * m; G = G * (1 - m) + .36 * m; B = B * (1 - m) + .20 * m; K = 1; } }
          }
          put(r, R * (1 - hz) + HZ[0] * hz, G * (1 - hz) + HZ[1] * hz, B * (1 - hz) + HZ[2] * hz); kind[r] = k < 3 && K > 1 ? 9 : 1;
        }
      }
      const both = wl[i0] !== null && wl[i1] !== null, wi = f0 < .5 ? i0 : i1;
      if (both || wl[wi] !== null) {                                            // water, wherever nothing near stands in front of it
        const lo = both ? wl[i0] * (1 - f) + wl[i1] * f : wl[wi], hi = both ? wh[i0] * (1 - f) + wh[i1] * f : wh[wi], r0 = row(hi), r1 = Math.max(row(lo), r0 + 2);
        for (let r = r0; r < r1 && r < H; r++) {
          if (kind[r] === 9) continue; const e = up - (r + .5) / px, t = Math.pow(Math.min(Math.max(-e / 13.5, 0), 1), .62), fq = 1 + 3 * (1 - t), n1 = vn(az * .9 * fq, e * 11 * fq) - .5, n2 = vn(az * .22, e * 3) - .5;
          put(r, .60 - .42 * t + .05 * n1 + .05 * n2, .735 - .35 * t + .05 * n1 + .05 * n2, .80 - .31 * t + .045 * n1 + .05 * n2);
        }
      }
      for (let r = 0; r < H; r++) { const q = (r * W + x) * 4; D[q] = rgb[r * 3] * 255; D[q + 1] = rgb[r * 3 + 1] * 255; D[q + 2] = rgb[r * 3 + 2] * 255; D[q + 3] = 255; }
    }
    cv.width = W; cv.height = H; cx.putImageData(im, 0, 0); return {W, H, px, up, down};
  }
  return {draw, dec};
})();
if (typeof module !== "undefined") module.exports = View;
