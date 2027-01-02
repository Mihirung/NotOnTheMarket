/* One home's drawn view. The page is opened with #g-LAT-LON (x 100,000, a west longitude as m506821) or #e-EASTING-NORTHING; "-p" at the end says the point is only the middle of a postcode. Data: view_store.py. */
const $ = id => document.getElementById(id), fail = m => { $("note").textContent = m; $("pan").hidden = true; $("facts").replaceChildren(); };
const unzip = f => fetch(f).then(r => { if (!r.ok) throw r.status; return new Response(r.body.pipeThrough(new DecompressionStream("gzip"))).arrayBuffer(); }).then(b => new Uint8Array(b));
let IX = null, turn = 0;
const ask = h => { const m = /^#?([ge])-(\d+)-(m?)(\d+)(-p)?$/.exec(h); if (!m) return null; return {geo:m[1] === "g", a:+m[2], b:(m[3] ? -1 : 1) * m[4], mid:!!m[5]}; };
/* metres apart, near enough over a few hundred metres */
const gap = (q, a, b) => q.geo ? Math.hypot((a - q.a) * 1.1124, (b - q.b) * 1.1132 * Math.cos(q.a / 1e5 * Math.PI / 180)) : Math.hypot(a - q.a, b - q.b);
const boxGap = (q, x) => { const [lo0, lo1, hi0, hi1] = q.geo ? [x[4], x[5], x[6], x[7]] : [x[0], x[1], x[2], x[3]]; return gap(q, Math.max(lo0, Math.min(hi0, q.a)), Math.max(lo1, Math.min(hi1, q.b))); };
async function nearest(q) {
  const L = IX.box.map((x, k) => [boxGap(q, x), k]).sort((a, b) => a[0] - b[0]); let best = null;
  for (const [d, k] of L.slice(0, 4)) { if (best && best.d <= d) break; const b = await unzip(`v/${k}.bin`), n = IX.box[k][8], t = (p, i) => b[p * n + i] * 65536 + b[(p + 1) * n + i] * 256 + b[(p + 2) * n + i], o = q.geo ? [6, 9, IX.box[k][4], IX.box[k][5]] : [0, 3, IX.box[k][0], IX.box[k][1]];
    for (let i = 0; i < n; i++) { const g = gap(q, t(o[0], i) + o[2], t(o[1], i) + o[3]); if (!best || g < best.d) best = {d:g, k, i, b, n}; } }
  return best;
}
const layers = (b, n, i) => { const at = l => b.subarray(12 * n + (l * n + i) * 120, 12 * n + (l * n + i + 1) * 120), two = [at(7), at(8)]; return {a:[0, 1, 2, 3, 4, 5, 6].map(at), c:[two[0].map(v => v & 15), two[0].map(v => v >> 4), two[1].map(v => v & 15), two[1].map(v => v >> 4)], w:[at(9), at(10)]}; };
function outlook(v) { const g = Array.from({length:120}, (_, d) => { let m = 0; for (let b = 0; b < 4; b++) m = Math.max(m, v.a[b][d]); return (v.w[0][d] === 255 ? 0 : 1.2) + Math.max(0, Math.min(1, (40 - m) / 12)); }); let best = -1, at = 0; for (let d = 0; d < 120; d++) { let s = 0; for (let j = -24; j <= 24; j++) s += g[(d + j + 120) % 120] * (1 - Math.abs(j) / 30); if (s > best) { best = s; at = d; } } return at; }
const WAY = ["north", "north-east", "east", "south-east", "south", "south-west", "west", "north-west"];
function show(v, q, d) {
  const mid = outlook(v), roll = r => Uint8Array.from({length:120}, (_, j) => r[((j + mid - 60) % 120 + 120) % 120]), w = {a:v.a.map(roll), c:v.c.map(roll), w:v.w.map(roll)}, P = $("pan"); P.hidden = false;
  const draw = () => { const cv = document.createElement("canvas"), px = Math.min(26, Math.max(10, P.clientHeight * Math.min(2, devicePixelRatio || 1) / 30)); View.draw(cv, w, {px, up:16, down:-14, seed:(q.a + q.b) % 97 + 1}); const ring = document.createElement("div"); ring.className = "ring"; ring.append(cv, ...["N", "NE", "E", "SE", "S", "SW", "W", "NW"].map((n, i) => { const e = document.createElement("i"); e.textContent = n; e.style.left = ((i * 15 - mid + 60) % 120 + 120) % 120 / 1.2 + "%"; return e; })); P.replaceChildren(ring); }, centre = () => { P.scrollLeft = (P.scrollWidth - P.clientWidth) / 2; };
  draw(); const water = v.w[0].reduce((s, x) => s + (x !== 255), 0) * 3; let open = 0, far = 0; for (let j = 0; j < 120; j++) { let m = 0; for (let b = 0; b < 4; b++) m = Math.max(m, v.a[b][j]); let seen = 0; for (let b = 4; b < 7; b++) if (v.a[b][j] > m) seen = b; if (v.w[0][j] !== 255 && v.w[1][j] > m) seen = Math.max(seen, 4); if (seen) open++; if (seen === 6) far++; }
  const item = (a, b) => { const s = document.createElement("span"), t = document.createElement("b"); t.textContent = a; s.append(t, " " + b); return s; }, back = document.createElement("button"); back.textContent = "Back to the main outlook"; back.onclick = () => P.scrollTo({left:(P.scrollWidth - P.clientWidth) / 2, behavior:"smooth"});
  $("facts").replaceChildren(item(WAY[Math.round(mid / 15) % 8][0].toUpperCase() + WAY[Math.round(mid / 15) % 8].slice(1), "main outlook"), item(water ? water + "°" : "No", "water in view"), item(open * 3 + "°", "of the view reaches past 800 m"), item(far * 3 + "°", "reaches hills past 8 km"), back);
  $("note").textContent = q.mid ? `From the upstairs windows of the home nearest the middle of this postcode. Scroll or drag to look all the way round.` : d < 12 ? "From this home's own upstairs windows. Scroll or drag to look all the way round." : `We have no drawing for this home. This is the nearest one we do, ${Math.round(d)} m away. Scroll or drag to look round.`;
  centre(); requestAnimationFrame(centre); document.fonts && document.fonts.ready.then(() => requestAnimationFrame(centre)); onresize = centre;
}
async function go() {
  const q = ask(location.hash); if (!q) return fail("Open this page from a home: choose \"See the view\" on the homes map or in Homes like these.");
  $("note").textContent = "Drawing the view"; try { IX = IX || await fetch("index.json").then(r => r.json()); const b = await nearest(q); if (!b || b.d > 2500) return fail("We have no drawing near this point."); show(layers(b.b, b.n, b.i), q, b.d); } catch (e) { fail("The view could not be loaded. Reload the page to try again."); }
}
addEventListener("hashchange", go); go();
{ const P = $("pan"); let x0 = null, s0 = 0; P.addEventListener("pointerdown", e => { if (e.pointerType !== "mouse") return; x0 = e.clientX; s0 = P.scrollLeft; P.classList.add("held"); P.setPointerCapture(e.pointerId); }); P.addEventListener("pointermove", e => { if (x0 !== null) P.scrollLeft = s0 - (e.clientX - x0); }); const end = () => { x0 = null; P.classList.remove("held"); }; P.addEventListener("pointerup", end); P.addEventListener("pointercancel", end); }
