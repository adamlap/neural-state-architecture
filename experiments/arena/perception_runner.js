// Runs the dashboard's real perception code (analyseFrame) on synthetic video and prints per-frame labels as JSON.
// usage: node perception_runner.js < dashboard.js        (the dashboard script is read from stdin)
const js = require('fs').readFileSync(0, 'utf8');
let cur = null;
const document = {createElement: () => ({getContext: () => ({drawImage() {}, getImageData: () => ({data: cur})})})};
const grab = (a, b) => js.slice(js.indexOf(a), js.indexOf(b));
eval(grab('const AW=', 'let micStream') + ';globalThis.analyseFrame=analyseFrame;globalThis.eventMeta=eventMeta;globalThis.resetPerception=()=>{prevG=null;bg=null;fgHist.length=0;vel=[0,0]};');

const W = 80, H = 60;
const rng = seed => () => { seed |= 0; seed = seed + 0x6D2B79F5 | 0; let t = Math.imul(seed ^ seed >>> 15, 1 | seed); t = t + Math.imul(t ^ t >>> 7, 61 | t) ^ t; return ((t ^ t >>> 14) >>> 0) / 4294967296 };
// a textured room (so the background is not flat) with optional blobs [cx, cy, rx, ry, value], sensor noise and a global brightness offset
function frame(rand, {blobs = [], noise = 2, bright = 0}) {
  const d = new Uint8ClampedArray(W * H * 4);
  for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) {
    let v = 95 + 30 * Math.sin(x / 9) * Math.cos(y / 7) + bright + (rand() - 0.5) * 2 * noise;
    for (const [cx, cy, rx, ry, val] of blobs) if (((x - cx) / rx) ** 2 + ((y - cy) / ry) ** 2 <= 1) v = val + (rand() - 0.5) * 2 * noise;
    const i = (y * W + x) * 4; d[i] = d[i + 1] = d[i + 2] = v; d[i + 3] = 255;
  }
  return d;
}
// Scenario generators take a seeded random source and jitter their own speed, size, contrast and phase, so no single tuned example can pass them all.
const J = (r, lo, hi) => lo + (hi - lo) * r();
const S = {};
S.still = r => Array.from({length: 50}, () => frame(r, {}));
S.camera_noise = r => Array.from({length: 50}, () => frame(r, {noise: J(r, 4, 7)}));
S.slow_light_drift = r => { const k = J(r, 0.15, 0.4); return Array.from({length: 50}, (_, i) => frame(r, {bright: i * k})) };
S.flicker_light = r => Array.from({length: 50}, () => frame(r, {bright: J(r, -6, 6)}));
S.lights_on = r => { const j = J(r, 38, 70); return Array.from({length: 50}, (_, i) => frame(r, {bright: i < 25 ? 0 : j})) };
S.lights_off = r => { const j = J(r, 38, 70); return Array.from({length: 50}, (_, i) => frame(r, {bright: i < 25 ? 0 : -j})) };
S.waving = r => { const f = J(r, 0.8, 1.6), amp = J(r, 14, 26), rx = J(r, 6, 10), val = r() < 0.5 ? 40 : 200, ph = J(r, 0, 6); return Array.from({length: 50}, (_, i) => frame(r, {blobs: i < 5 ? [] : [[40 + amp * Math.sin(ph + 2 * Math.PI * f * i / 5), J(r, 29, 31), rx, J(r, 12, 16), val]]})) };
S.walking_right = r => { const v = J(r, 1.0, 2.2), val = r() < 0.5 ? 45 : 200, y = J(r, 28, 40); return Array.from({length: 50}, (_, i) => frame(r, {blobs: i < 5 || i > 45 ? [] : [[6 + (i - 5) * v, y, J(r, 6, 9), 16, val]]})) };
S.walking_left = r => { const v = J(r, 1.0, 2.2), val = r() < 0.5 ? 45 : 200; return Array.from({length: 50}, (_, i) => frame(r, {blobs: i < 5 || i > 45 ? [] : [[74 - (i - 5) * v, 34, 7, 16, val]]})) };
S.walking_slow = r => { const v = J(r, 0.8, 1.1); return Array.from({length: 50}, (_, i) => frame(r, {blobs: i < 5 ? [] : [[8 + (i - 5) * v, 34, 7, 16, 50]]})) };
S.enter_and_stay = r => { const v = J(r, 2.5, 4), stop = J(r, 25, 45), val = r() < 0.5 ? 50 : 200; return Array.from({length: 50}, (_, i) => frame(r, {blobs: i < 10 ? [] : [[Math.min(stop, (i - 10) * v), 32, 9, 18, val]]})) };
S.small_object = r => { const v = J(r, 1.4, 2.4), y0 = J(r, 12, 40); return Array.from({length: 40}, (_, i) => frame(r, {blobs: i < 5 ? [] : [[8 + (i - 5) * v, y0 + 6 * Math.sin(i / 3), 3, 3, 220]]})) };
S.bouncing = r => { const f = J(r, 0.8, 1.6), amp = J(r, 10, 16), val = r() < 0.5 ? 40 : 200, ph = J(r, 0, 6), x = J(r, 36, 44); return Array.from({length: 50}, (_, i) => frame(r, {blobs: i < 5 ? [] : [[x, 30 + amp * Math.sin(ph + 2 * Math.PI * f * i / 5), J(r, 7, 9), J(r, 9, 11), val]]})) };
S.circling = r => { const f = J(r, 0.5, 0.9), a = J(r, 14, 22), b = J(r, 10, 14), val = r() < 0.5 ? 40 : 200, ph = J(r, 0, 6); return Array.from({length: 50}, (_, i) => frame(r, {blobs: i < 5 ? [] : [[40 + a * Math.cos(ph + 2 * Math.PI * f * i / 5), 30 + b * Math.sin(ph + 2 * Math.PI * f * i / 5), 8, 11, val]]})) };
S.body_close = r => { const val = r() < 0.5 ? 30 : 230, y = J(r, 28, 34); return Array.from({length: 50}, (_, i) => frame(r, {blobs: i < 25 ? [] : [[J(r, 36, 44) + 3 * Math.sin(i), y, J(r, 24, 30), J(r, 24, 28), val]]})) };
const out = {};
for (const seed of [7, 11, 23, 41, 59]) {
  out[seed] = {};
  for (const [name, make] of Object.entries(S)) {
    const rand = rng(seed * 1000 + name.length), frames = make(rand);
    resetPerception();
    out[seed][name] = frames.map(f => {
      cur = f;
      const r = analyseFrame();
      // 16x12 thumbnail exactly as the dashboard sends it (5x5 block mean)
      const thumb = [];
      for (let ty = 0; ty < 12; ty++) for (let tx = 0; tx < 16; tx++) { let a = 0; for (let y = 0; y < 5; y++) for (let x = 0; x < 5; x++) a += f[((ty * 5 + y) * W + tx * 5 + x) * 4]; thumb.push(+(a / 25 / 255 * 2 - 1).toFixed(3)) }
      return {label: r.label, detail: r.detail, motion: +r.motion.toFixed(4), fg: r.fg, v: r.v, discrete: eventMeta(r).discrete, thumb};
    });
  }
}
console.log(JSON.stringify(out));
