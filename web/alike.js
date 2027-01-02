/* Homes like these: the search runs in the browser.
   index.json  the model, the centres of 120 groups of alike homes, named places
   p/AREA.bin  every house whose building we are sure of, by postcode, to use as an example;  c/K.bin  the homes of one group;  v/Ka.bin, v/Kb.bin  their views   (research/src/alike_pack.py)
   Likeness of home z to examples e1..en: how much likelier z is if it comes from the same kind of place as they do than if it is any home,
   summed over the numbers of each part (view, setting, plot, climate, period, the building itself) and weighted by the sliders. */
{
const $ = i => document.getElementById(i), PARTS = ["view", "setting", "home", "climate", "age", "building"], SHOW = [0, 1, 5, 2, 4, 3], LABEL = {view:"View", setting:"Setting", age:"Period", home:"Plot", climate:"Climate", building:"House"}, MILE = 160.934;
const NOTE = {view:"what you see from the windows, all the way round", setting:"how it stands in the land, water, planting, streets and crowding", age:"how old the area is, listed buildings, conservation areas", home:"garden, light and how the homes here are laid out", building:"its shape, size, type and age, and the rooms it probably has", climate:"sun, rain, frost and wind"};
const TYPES = ["Detached", "Semi-detached", "Terraced", "Flat"], money = v => v >= 1000 ? "£" + (v / 1000).toFixed(2).replace(/0$/, "") + "m" : "£" + v + "k", esc = s => String(s).replace(/[&<>"']/g, c => "&#" + c.charCodeAt(0) + ";");
const WORDS = ["almost none", "a little", "less", "normal", "more", "much more", "most of all"], WT = [0, .25, .5, 1, 1.6, 2.5, 4];
const S = {ex:[], w:[3, 3, 3, 3, 4, 2], top:0, low:0, type:"", chance:0, where:"", miles:25, hide:new Set()};
let IX, PSI, CUT = [], SAMPLE, run = 0, shown = 12, hits = [], at = null, seen = 0;
const gz = f => fetch(f).then(r => { if (!r.ok) throw new Error(r.status); return new Response(r.body.pipeThrough(new DecompressionStream("gzip"))).arrayBuffer(); }), memo = (o, k, f) => o[k] ||= f().catch(e => { delete o[k]; throw e; });
const P = {}, C = {}, V = {};

/* ---- reading the files ---- */
function open(buf, n, extra) {
  const B = new Uint8Array(buf), e = B.indexOf(10), h = JSON.parse(new TextDecoder().decode(B.subarray(0, e))), N = n(h); let o = e + 1; const pl = k => { const r = []; for (let i = 0; i < k; i++) { r.push(B.subarray(o, o + N)); o += N; } return r; }, two = () => { const [a, b] = pl(2), r = new Uint16Array(N); for (let i = 0; i < N; i++) r[i] = a[i] << 8 | b[i]; return r; };
  const q = {h, N, z:pl(CUT[PARTS.length]), f:pl(9), face:pl(1)[0], e:two(), n:two()}; if (extra) Object.assign(q, {p:pl(1)[0], t:pl(1)[0], v:two(), m:pl(1)[0]}); return q;
}
const area = a => memo(P, a, () => gz("p/" + a + ".bin").then(buf => {
  const B = new Uint8Array(buf), e = B.indexOf(10), h = JSON.parse(new TextDecoder().decode(B.subarray(0, e))), line = h.line.split("|"), own = h.own.split("|"), M = line.length, N = own.length; let o = e + 1, out = "";
  const pl = (k, n) => Array.from({length:k}, () => { const r = B.subarray(o, o + n); o += n; return r; }), two = n => { const [a, b] = pl(2, n); return i => a[i] << 8 | b[i]; }, pc = h.pc.split("|").map(s => { const i = s.indexOf(" "); if (i < 0) return out + " " + s; out = s.slice(0, i); return s; });
  const q = {pc, line, own, zp:pl(IX.parts.setting + IX.parts.climate + IX.parts.age, M), fp:pl(5, M), e:two(M), n:two(M), count:pl(1, M)[0], zh:pl(IX.parts.view + IX.parts.home + IX.parts.building, N), water:pl(1, N)[0], face:pl(1, N)[0], dx:two(N), dy:two(N), g:pl(1, N)[0], r:two(N), held:pl(1, N)[0]};
  q.at = new Map(pc.map((s, i) => [s, i])); q.first = new Uint32Array(M + 1); for (let i = 0; i < M; i++) q.first[i + 1] = q.first[i] + q.count[i]; return q; }));
const group = k => memo(C, k, () => gz("c/" + k + ".bin").then(b => { const q = open(b, h => (h.own = h.own.split("|"), h.line = h.line.split("|"), h.pc = h.pc.split("|")).length, true); q.k = k; return q; }));
const views = k => memo(V, k, () => gz("v/" + k + ".bin").then(b => new Uint8Array(b)));
async function viewOf(k, i) {
  const h = IX.size[k][1], B = await views(k + (i < h ? "a" : "b")), o = (i < h ? i : i - h) * 1320, r = (b) => B.subarray(o + b * 120, o + b * 120 + 120), a = [0, 1, 2, 3, 4, 5, 6].map(b => Uint8Array.from(r(b))), hi = (x) => Uint8Array.from(x, v => v & 15), up = x => Uint8Array.from(x, v => v >> 4);
  for (let d = 0; d < 120; d++) { let m = 0; for (let b = 0; b < 7; b++) { if (a[b][d] === 0) a[b][d] = m; m = Math.max(m, a[b][d]); } }
  return {a, c:[hi(r(7)), up(r(7)), hi(r(8)), up(r(8))], w:[r(9), r(10)]};
}

/* ---- likeness ---- */
const real = v => (v * 4 + 2 - 128) / IX.step;
function learn(ex) {
  const n = ex.length, t = []; for (let k = 0; k < CUT[PARTS.length]; k++) { const m = ex.reduce((s, e) => s + real(e.z[k]), 0) / n, g = n * PSI[k] / (n * PSI[k] + 1); t.push({mu:g * m, v1:PSI[k] / (n * PSI[k] + 1) + 1, v0:PSI[k] + 1}); }
  return PARTS.map((p, j) => { const T = []; for (let k = CUT[j]; k < CUT[j + 1]; k++) { const a = t[k], L = new Float32Array(64), c = .5 * Math.log(a.v0 / a.v1); for (let v = 0; v < 64; v++) { const z = real(v); L[v] = c - (z - a.mu) ** 2 / (2 * a.v1) + z * z / (2 * a.v0); } T.push(L); } T.t = t.slice(CUT[j], CUT[j + 1]); return T; });
}
const part = (T, j, z, i) => { let s = 0; for (let k = 0; k < T[j].length; k++) s += T[j][k][z[CUT[j] + k][i]]; return s; };
function rough(T, c) { let s = 0; PARTS.forEach((p, j) => { const w = WT[S.w[j]]; T[j].t.forEach((a, i) => { const k = CUT[j] + i, z = c[k] / Math.sqrt(PSI[k]); s += w * (.5 * Math.log(a.v0 / a.v1) - (z - a.mu) ** 2 / (2 * a.v1) + z * z / (2 * a.v0)); }); }); return s; }
const below = (sorted, v) => { let a = 0, b = sorted.length; while (a < b) { const m = a + b >> 1; sorted[m] < v ? a = m + 1 : b = m; } return a / sorted.length; };

/* ---- plain facts, to say why ---- */
const FACTS = [
  {n:"water", r:v => v * 2, gap:20, s:v => v < 3 ? "no water in view" : `water across ${v}° of the view`, b:v => v < 3 ? "none" : v + "°"},
  {n:"homes", r:v => (v / 3) ** 2, gap:60, s:v => `${hm(v)} homes within 300 m`, b:v => hm(v)},
  {n:"wood", r:v => v / 2, gap:8, s:v => v < 1 ? "no woodland within 250 m" : `woodland on ${Math.round(v)}% of the ground within 250 m`, b:v => v < 1 ? "none" : Math.round(v) + "%"},
  {n:"built", r:v => v / 2, gap:6, s:v => v < 1 ? "almost nothing built within 250 m" : `buildings on ${Math.round(v)}% of the ground within 250 m`, b:v => v < 1 ? "almost none" : Math.round(v) + "%"},
  {n:"stands", r:v => v - 128, gap:8, s:v => v > 2 ? `stands ${Math.round(v)} m above the land around` : v < -2 ? `sits ${Math.round(-v)} m below the land around` : "level with the land around", b:v => v > 2 ? Math.round(v) + " m above" : v < -2 ? Math.round(-v) + " m below" : "level"},
  {n:"sea", r:v => (v / 26) ** 2, gap:2, s:v => v < .15 ? "by the sea or tidal water" : `${km(v)} from the sea`, b:v => v < .15 ? "beside it" : km(v)}], AT = [0, 2, 3, 4, 5, 6];
const hm = v => v < 20 ? Math.round(v) : Math.round(v / 10) * 10, km = v => v < 10 ? v.toFixed(1) + " km" : Math.round(v) + " km", mid = (L, v) => (below(L, v) + below(L, v + .5)) / 2;
function why(q, i) {
  const o = FACTS.map((F, n) => { const k = AT[n], c = q.f[k][i], E = S.ex.map(e => e.f[k]).filter(v => v !== 255); if (c === 255 || !E.length) return null; const m = E.reduce((a, b) => a + b, 0) / E.length, pc = mid(IX.fs[k], c), pe = mid(IX.fs[k], m), dr = Math.abs(F.r(c) - F.r(m)); return {F, c, m, same:Math.abs(pc - pe), dr, odd:Math.abs(pe - .5)}; }).filter(Boolean);
  const good = o.filter(d => d.same < .16 || d.dr < F2(d)).sort((a, b) => b.odd - b.same - a.odd + a.same).slice(0, 3), bad = o.filter(d => !good.includes(d) && d.same > .2 && d.dr > d.F.gap).sort((a, b) => b.same - a.same)[0], them = S.ex.length > 1 ? "yours average" : "yours", cap = s => s[0].toUpperCase() + s.slice(1), line = d => { const a = d.F.s(d.F.r(d.c)), b = d.F.b(d.F.r(d.m)); return `${a} (${d.F.b(d.F.r(d.c)) === b ? "same as yours" : them + " " + b})`; };
  return good.map(d => `<li>${esc(cap(line(d)))}</li>`).join("") + (bad ? `<li class="dif">Unlike: ${esc(line(bad))}</li>` : "");
}
const F2 = d => d.F.gap / 4;

/* ---- drawing, when a strip comes near the screen ---- */
const turned = (v, face) => { const k = Math.round(face / 3) - 60, t = r => Uint8Array.from({length:120}, (_, d) => r[((d + k) % 120 + 120) % 120]); return {a:v.a.map(t), c:v.c.map(t), w:v.w.map(t)}; };
/* the middle of the best stretch: open sky over near things, with water counting most */
function outlook(v) { const g = Array.from({length:120}, (_, d) => { let m = 0; for (let b = 0; b < 4; b++) m = Math.max(m, v.a[b][d]); return (v.w[0][d] === 255 ? 0 : 1.2) + Math.max(0, Math.min(1, (40 - m) / 12)); }); let best = -1, at = 0; for (let d = 0; d < 120; d++) { let s = 0; for (let j = -24; j <= 24; j++) s += g[(d + j + 120) % 120] * (1 - Math.abs(j) / 30); if (s > best) { best = s; at = d; } } return at * 3; }
const queue = []; let busy = false;
async function work() { if (busy) return; busy = true; while (queue.length) { const el = queue.shift(); if (!el.isConnected) continue; try { const v = el.view || (el.view = await el.get()); if (!v) { el.classList.add("none"); const u = el.spot && viewAt(el.spot.e, el.spot.n); if (u) { const a = document.createElement("a"); a.href = u; a.target = "_blank"; a.rel = "noopener"; a.textContent = "See this house’s view"; el.replaceChildren(a); } else el.textContent = "Matched on this house’s own view, but its drawing isn’t on this page."; continue; } el.face = outlook(v); const cv = document.createElement("canvas"), px = el.dataset.px | 0 || 5; View.draw(cv, turned(v, el.face), {px, seed:el.seed || 1}); const box = document.createElement("div"); box.className = "ring"; box.append(cv, ...["N", "NE", "E", "SE", "S", "SW", "W", "NW"].map((n, i) => { const m = document.createElement("i"); m.textContent = n; m.style.left = (((i * 45 - el.face + 180) % 360 + 360) % 360) / 3.6 + "%"; return m; })); el.replaceChildren(box); el.scrollLeft = (el.scrollWidth - el.clientWidth) / 2; cv.setAttribute("role", "img"); cv.setAttribute("aria-label", "Drawn 360 degree view, main outlook in the middle"); } catch { el.classList.add("none"); el.textContent = "The drawing did not load."; } await new Promise(r => setTimeout(r)); } busy = false; }
const eyes = new IntersectionObserver(L => { for (const l of L) if (l.isIntersecting) { eyes.unobserve(l.target); queue.push(l.target); } work(); }, {rootMargin:"500px"});
function strip(get, face, seed, px) { const d = document.createElement("div"); d.className = "pan"; d.tabIndex = 0; d.get = get; d.face = face; d.seed = seed; if (px) d.dataset.px = px; eyes.observe(d); return d; }

/* every home's drawing is held on four other pages, cut by latitude (view_store.py) */
const VIEWS = [[5142864, "https://claude.ai/artifact/RcxqNjcfMXWBNt7hFdEqyQ"], [5219278, "https://claude.ai/artifact/Q6fVuECtRyxCXC1jXPYzi4"], [5333035, "https://claude.ai/artifact/MqCWa4FBCLUJ5FAi52Gknw"], [9000000, "https://claude.ai/artifact/DoWC3zo2mv5W2BYSHxsgQQ"]];
const viewAt = (e, n) => { if (!VIEWS.length) return null; const la = latlon(e, n)[0] * 1e5; return `${(VIEWS.find(v => la < v[0]) || VIEWS[VIEWS.length - 1])[1]}#e-${Math.round(e)}-${Math.round(n)}-p`; };

/* ---- examples ---- */
const tidy = s => { s = s.toUpperCase().replace(/[^A-Z0-9]/g, ""); return s.length > 4 ? s.slice(0, -3) + " " + s.slice(-3) : s; }, hello = t => { $("say").textContent = t; };
const spotOf = async s => { const a = (s.match(/^[A-Z]+/) || [""])[0]; if (!IX.area.includes(a) || !s.includes(" ")) return null; const q = await area(a), i = q.at.get(s); return i === undefined ? null : {q, i, e:q.e(i), n:q.n(i)}; };
/* somewhere to search near: the postcode, or the middle of its neighbours where it has no house we can place */
const nearOf = async s => { const r = await spotOf(s); if (r) return r; const a = (s.match(/^[A-Z]+/) || [""])[0]; if (!IX.area.includes(a)) return null; const q = await area(a); for (const t of [s.slice(0, -2), s.split(" ")[0] + " "]) { let e = 0, n = 0, k = 0; q.pc.forEach((p, i) => { if (p.startsWith(t)) { e += q.e(i); n += q.n(i); k++; } }); if (k && s.includes(" ")) return {e:Math.round(e / k), n:Math.round(n / k)}; } return null; };
/* one house: its own view, plot and building, with its postcode's setting, climate and period */
function house(q, i, k) {
  const pc = q.pc[i], [own, line] = q.own[k].split("~"), nm = `${own} ${line || q.line[i]}, ${pc}`, C0 = IX.parts, cut = (L, j, n) => L.slice(j, j + n), h = q.zh.map(c => c[k] * 2 + .5), p = q.zp.map(c => c[i]), V = C0.view, H = C0.home, X = C0.setting, K = C0.climate;
  return {id:`at:${pc}:${q.own[k]}`, name:nm, note:"its own view, plot and building", z:[...cut(h, 0, V), ...cut(p, 0, X), ...cut(h, V, H), ...cut(p, X, K), ...cut(p, X + K, C0.age), ...cut(h, V + H, C0.building)], f:[q.water[k], 255, ...q.fp.map(c => c[i]), 255, 255], face:q.face[k] * 2, spot:q.held[k] ? {e:q.e(i) * 10 + q.dx(k) - 32768, n:q.n(i) * 10 + q.dy(k) - 32768} : null, get:q.g[k] === 255 ? async () => null : () => viewOf(q.g[k], q.r(k)), same:q.g[k] === 255 ? "" : q.g[k] + ":" + q.r(k)};
}
const slug = s => s.toLowerCase().replace(/[^a-z0-9]+/g, "-").replace(/^-|-$/g, "");
function addHouse(q, i, k) { const e = house(q, i, k); if (S.ex.some(x => x.id === e.id)) return hello(e.name + " is already one of your examples."); S.ex.push(e); hello(""); $("pick").replaceChildren(); $("pc").value = ""; changed(); }
async function findPostcode(raw, want) {
  const s = tidy(raw), box = $("pick"); box.replaceChildren(); if (!s) return; hello("Looking up " + s); let r; try { r = await spotOf(s); } catch { return hello("That did not load. Please try again."); }
  if (!r) return hello(`We can’t yet tie any address in ${s} to its exact building. Try a neighbouring postcode, or pick a home from the results.`);
  const {q, i} = r, L = []; for (let k = q.first[i]; k < q.first[i + 1]; k++) L.push(k); if (want) { const k = L.find(k => slug(q.own[k].split("~")[0]) === want); if (k !== undefined) return addHouse(q, i, k); }
  hello(want ? `We aren’t yet sure which building that address is, so we can’t match on it. ${L.length === 1 ? "This neighbour is" : "These neighbours are"} certain, and usually much alike:` : L.length === 1 ? `Only one house in ${s} is tied to its exact building so far. Is it this one?` : `Which house in ${s}? These ${L.length} are tied to their exact buildings.`); box.append(...L.map(k => { const b = document.createElement("button"), [own, line] = q.own[k].split("~"); b.type = "button"; b.textContent = `${own} ${line || q.line[i]}`; b.addEventListener("click", () => addHouse(q, i, k)); return b; })); box.firstChild.focus({preventScroll:true});
}
function place(k) { const p = IX.places[k]; return {id:"place:" + k, name:p.name, note:p.note, z:p.z, f:p.f, face:p.face, get:async () => p.view}; }
function drawEx() {
  $("quick").innerHTML = Object.entries(IX.places).map(([k, p]) => `<button type="button" data-k="${esc(k)}" aria-pressed="${S.ex.some(e => e.id === "place:" + k)}">${esc(p.name)}</button>`).join("");
  const old = new Map([...$("exs").children].map(d => [d.dataset.id, d])); $("exs").replaceChildren(...S.ex.map(e => { if (old.has(e.id)) return old.get(e.id); const d = document.createElement("article"); d.className = "ex"; d.dataset.id = e.id; d.innerHTML = `<header><span><b>${esc(e.name)}</b> <small>${esc(e.note)}</small></span><button class="act" type="button" aria-label="Remove ${esc(e.name)}">Remove</button></header>`; const v = strip(e.get, e.face, 3); v.spot = e.spot; d.append(v); return d; }));
}

/* ---- the search ---- */
function passes(q, i) { const v = q.v[i]; if (S.top && v > S.top || S.low && v < S.low || S.type !== "" && q.t[i] !== +S.type || q.p[i] < S.chance) return false; if (at) { const a = q.e[i] - at.e, b = q.n[i] - at.n, r = S.miles * MILE; if (a * a + b * b > r * r) return false; } return !S.hide.has(q.k + ":" + i) && !S.ex.some(e => e.id === q.k + ":" + i || e.same === q.k + ":" + i); }
async function search() {
  const me = ++run; hits = []; seen = 0; if (!S.ex.length) { $("count").textContent = "Add a home you love to begin"; $("prog").textContent = ""; $("list").replaceChildren(); $("more").hidden = true; return; }
  $("count").textContent = "Searching"; const T = learn(S.ex), W = S.w.map(w => WT[w]), order = IX.centre.map((c, k) => [rough(T, c), k]).sort((a, b) => b[0] - a[0]).map(r => r[1]);
  const ref = PARTS.map((p, j) => { const r = new Float32Array(SAMPLE.N); for (let i = 0; i < SAMPLE.N; i++) r[i] = part(T, j, SAMPLE.z, i); return r.sort(); }); let drawn = 0;
  for (let b = 0; b < order.length; b += 6) {
    let G; try { G = await Promise.all(order.slice(b, b + 6).map(group)); } catch { if (me === run) $("prog").textContent = "Part of the search did not load. Change anything to try again."; return; } if (me !== run) return;
    for (const q of G) for (let i = 0; i < q.N; i++) { seen++; if (!passes(q, i)) continue; let s = 0; for (let j = 0; j < PARTS.length; j++) if (W[j]) s += W[j] * part(T, j, q.z, i); if (hits.length < 400 || s > hits[hits.length - 1].s) hits.push({s, q, i}); }
    hits.sort((a, b) => b.s - a.s); hits.length = Math.min(hits.length, 400); hits.ref = ref; hits.T = T; $("prog").textContent = `${seen.toLocaleString("en-GB")} of ${IX.homes.toLocaleString("en-GB")} homes compared, closest groups first`;
    if (b === 12 || b === 42 || b + 6 >= order.length) { paint(); drawn = b; } if (b >= 42 && hits.length >= 150) { if (drawn !== b) paint(); break; }
  }
  if (me === run && !hits.length) { $("count").textContent = "No home passes those filters"; $("list").replaceChildren(); }
}
function paint() {
  const L = hits.slice(0, shown), old = new Map([...$("list").children].map(d => [d.dataset.id, d])); $("count").textContent = `The ${L.length} most alike`; $("more").hidden = hits.length <= shown;
  $("list").replaceChildren(...L.map(h => { const {q, i} = h, id = q.k + ":" + i, d = document.createElement("article"); d.className = "home"; d.dataset.id = id; d.hit = h; const nm = title(q, i), pc = PARTS.map((p, j) => below(hits.ref[j], part(hits.T, j, q.z, i)));
    d.innerHTML = `<div class="txt"><div><h3>${esc(nm)}</h3><div class="money"><b>${money(q.v[i])}</b><span><b>${(q.p[i] / 10).toFixed(1)}%</b> chance of selling in a year</span></div><ul class="why">${why(q, i)}</ul></div><div><div class="parts">${SHOW.map(j => [PARTS[j], j]).map(([p, j]) => `<div><b>${LABEL[p]}</b><i style="--w:${(pc[j] * 100).toFixed(1)}%"></i><span>${pc[j] > .999 ? "closest 1 in 1,000" : `closer than ${pc[j] > .99 ? Math.min(99.9, pc[j] * 100).toFixed(1) : Math.round(pc[j] * 100)}%`}</span></div>`).join("")}</div><div class="acts"><button class="act go" data-do="add">More like this</button><button class="act" data-do="cmp">Compare views</button><a class="act" target="_blank" rel="noopener" href="${esc(mapLink(q, i))}">Map</a><button class="act" data-do="hide">Hide</button></div></div></div>`;
    const was = old.get(id), s = was && was.querySelector(".pan") || strip(() => viewOf(q.k, i), q.face[i] * 2, i % 97 + 1); d.prepend(s); return d; }));
}
const title = (q, i) => `${q.h.own[i]} ${q.h.line[i]}, ${q.h.pc[i]}`.replace(/^\s+/, "") + (TYPES[q.t[i]] ? " · " + TYPES[q.t[i]] : "");
/* National Grid to latitude and longitude, good to a few metres */
function latlon(E, N) { const a = 6377563.396, b = 6356256.909, F = .9996012717, p0 = 49 * Math.PI / 180, l0 = -2 * Math.PI / 180, e2 = 1 - b * b / (a * a), n = (a - b) / (a + b); let p = p0, M = 0; do { p = (N + 100000 - M) / (a * F) + p; const d = p - p0, s = p + p0; M = b * F * ((1 + n + 1.25 * n * n + 1.25 * n ** 3) * d - (3 * n + 3 * n * n + 21 / 8 * n ** 3) * Math.sin(d) * Math.cos(s) + (15 / 8 * n * n + 15 / 8 * n ** 3) * Math.sin(2 * d) * Math.cos(2 * s) - 35 / 24 * n ** 3 * Math.sin(3 * d) * Math.cos(3 * s)); } while (Math.abs(N + 100000 - M) > .01);
  const s = Math.sin(p), c = Math.cos(p), t = Math.tan(p), v = a * F / Math.sqrt(1 - e2 * s * s), r = a * F * (1 - e2) / (1 - e2 * s * s) ** 1.5, h = v / r - 1, d = E - 400000, la = p - t / (2 * r * v) * d * d + t / (24 * r * v ** 3) * (5 + 3 * t * t + h - 9 * t * t * h) * d ** 4, lo = l0 + d / (v * c) - d ** 3 / (6 * v ** 3 * c) * (v / r + 2 * t * t) + d ** 5 / (120 * v ** 5 * c) * (5 + 28 * t * t + 24 * t ** 4);
  const V0 = a / Math.sqrt(1 - e2 * Math.sin(la) ** 2), x = V0 * Math.cos(la) * Math.cos(lo), y = V0 * Math.cos(la) * Math.sin(lo), z = V0 * (1 - e2) * Math.sin(la), k = 1 - 20.4894e-6, R = Math.PI / 648000, rx = .1502 * R, ry = .247 * R, rz = .8421 * R, X = 446.448 + k * x - rz * y + ry * z, Y = -125.157 + rz * x + k * y - rx * z, Z = 542.06 - ry * x + rx * y + k * z, A = 6378137, f2 = .00669438, pp = Math.hypot(X, Y); let q = Math.atan2(Z, pp * (1 - f2)); for (let i = 0; i < 5; i++) q = Math.atan2(Z + f2 * A / Math.sqrt(1 - f2 * Math.sin(q) ** 2) * Math.sin(q), pp); return [q * 180 / Math.PI, Math.atan2(Y, X) * 180 / Math.PI]; }
const mapLink = (q, i) => { const [a, b] = latlon(q.e[i] * 10, q.n[i] * 10); return `https://www.google.com/maps/search/?api=1&query=${encodeURIComponent(`${q.h.own[i]} ${q.h.line[i]}, ${q.h.pc[i]}`.trim())}&center=${a.toFixed(5)},${b.toFixed(5)}`; };

/* ---- controls ---- */
function compare(h) { const B = $("bigin"), L = [...S.ex.map(e => [e.name, e.get, e.face]), [title(h.q, h.i), () => viewOf(h.q.k, h.i), h.q.face[h.i] * 2]].reverse(); B.replaceChildren(...L.flatMap(([n, g, f]) => { const p = document.createElement("p"); p.textContent = n; return [p, strip(g, f, 5, 10)]; }), Object.assign(document.createElement("p"), {className:"note", textContent:"Each strip is the full circle from the upstairs windows, opened at the main outlook. Scroll sideways to look round."})); $("big").showModal(); }
let wait; const changed = () => { drawEx(); save(); clearTimeout(wait); shown = 12; wait = setTimeout(search, 120); }, save = () => { try { localStorage.setItem("alike2", JSON.stringify({ex:S.ex.map(e => e.id), w:S.w, top:S.top, low:S.low, type:S.type, chance:S.chance, where:S.where, miles:S.miles})); } catch {} };
async function near() { const s = tidy($("where").value); S.where = s; at = null; if (s) { try { at = await nearOf(s); } catch {} if (!at) { hello(s + " is not a postcode we hold, so results are from anywhere."); } else hello(""); } changed(); }
function controls() {
  $("sliders").innerHTML = SHOW.map(j => [PARTS[j], j]).map(([p, j]) => `<div class="sl"><b><label for="w-${p}">${LABEL[p]}</label></b><input type="range" id="w-${p}" min="0" max="6" step="1" value="${S.w[j]}"><output id="o-${p}">${WORDS[S.w[j]]}</output><small>${NOTE[p]}</small></div>`).join("");
  PARTS.forEach((p, j) => $("w-" + p).addEventListener("input", e => { S.w[j] = +e.target.value; $("o-" + p).textContent = WORDS[S.w[j]]; changed(); }));
  const M = [150, 200, 250, 300, 400, 500, 650, 800, 1000, 1250, 1500, 2000, 3000, 5000]; $("top").innerHTML = `<option value="0">Any price</option>` + M.map(v => `<option value="${v}">${money(v)}</option>`).join(""); $("low").innerHTML = $("top").innerHTML;
  for (const k of ["top", "low", "type", "chance", "miles"]) { $(k).value = S[k]; $(k).addEventListener("change", e => { S[k] = k === "type" ? e.target.value : +e.target.value; changed(); }); }
  $("where").value = S.where; $("where").addEventListener("change", near); $("addform").addEventListener("submit", e => { e.preventDefault(); findPostcode($("pc").value); });
  $("quick").addEventListener("click", e => { const k = e.target.dataset.k; if (!k) return; const i = S.ex.findIndex(x => x.id === "place:" + k); if (i < 0) S.ex.push(place(k)); else S.ex.splice(i, 1); changed(); });
  $("exs").addEventListener("click", e => { const d = e.target.closest(".ex"); if (e.target.closest("button")) { S.ex = S.ex.filter(x => x.id !== d.dataset.id); changed(); } });
  $("list").addEventListener("click", e => { const d = e.target.closest(".home"); if (!d) return; const {q, i} = d.hit, a = e.target.dataset.do; if (e.target.tagName === "CANVAS" || a === "cmp") return compare(d.hit); if (a === "hide") { S.hide.add(d.dataset.id); changed(); } if (a === "add") { S.ex.push({id:d.dataset.id, name:title(q, i), note:"from the results", z:q.z.map(c => c[i]), f:q.f.map(c => c[i]), face:q.face[i] * 2, get:() => viewOf(q.k, i)}); changed(); scrollTo({top:0, behavior:matchMedia("(prefers-reduced-motion:reduce)").matches ? "auto" : "smooth"}); } });
  $("more").addEventListener("click", () => { shown += 12; paint(); }); $("shut").addEventListener("click", () => $("big").close());
}
async function start() {
  const [ix, sm] = await Promise.all([fetch("index.json").then(r => r.json()), gz("sample.bin")]); IX = ix; PSI = ix.psi; CUT = [0]; for (const p of PARTS) CUT.push(CUT[CUT.length - 1] + ix.parts[p]); SAMPLE = open(sm, h => h.n); IX.fs = SAMPLE.f.map(c => Float32Array.from([...c].filter(v => v !== 255)).sort()); $("nhomes").textContent = ix.homes.toLocaleString("en-GB") + " homes";
  let o = {}; try { o = JSON.parse(localStorage.getItem("alike2") || "{}"); } catch {} for (const k of ["top", "low", "type", "chance", "miles", "where"]) if (o[k] !== undefined) S[k] = o[k]; if (Array.isArray(o.w) && o.w.length === PARTS.length) S.w = o.w; if (S.where) { try { at = await nearOf(S.where); } catch {} }
  const from = location.hash.match(/^#like-([A-Z]{1,2}\d[A-Z\d]?)-(\d[A-Z]{2})(?:-([a-z0-9-]+))?$/);   // the homes map sends a postcode, and the house where it knows it
  for (const id of from ? [] : o.ex && o.ex.length ? o.ex : ["place:fort"]) {
    if (id.startsWith("place:")) { if (IX.places[id.slice(6)]) S.ex.push(place(id.slice(6))); }
    else if (/^\d+:\d+$/.test(id)) { const [k, i] = id.split(":").map(Number); try { const q = await group(k); if (i < q.N) S.ex.push({id, name:title(q, i), note:"from the results", z:q.z.map(c => c[i]), f:q.f.map(c => c[i]), face:q.face[i] * 2, get:() => viewOf(k, i)}); } catch {} }
    else if (id.startsWith("at:")) { try { const [, pc, own] = id.split(":"), r = await spotOf(pc); if (r) for (let k = r.q.first[r.i]; k < r.q.first[r.i + 1]; k++) if (r.q.own[k] === own) { S.ex.push(house(r.q, r.i, k)); break; } } catch {} }
  }
  controls(); drawEx(); search(); if (from) findPostcode(from[1] + from[2], from[3]);
}
start().catch(() => { $("count").textContent = "The search did not load. Please reload the page."; });
}
