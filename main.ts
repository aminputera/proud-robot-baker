// Proud Robot Baker
// Renders one 1024x1024 PNG: a tiny, earnest kitchen robot dusted in flour, proudly
// presenting a hilariously lopsided sourdough loaf ("TA-DA!").
// Pure Node (no dependencies), signed-distance-field shapes with analytic anti-aliasing,
// fully deterministic. Output: $MAKEFUN_OUTPUT_DIR/entry.png, else /output/entry.png.
import { deflateSync } from 'node:zlib';
import { mkdirSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const W = 1024;
const H = 1024;
type RGB = [number, number, number];
type SDF = (x: number, y: number) => number;
type Box = [number, number, number, number];
type ColorFn = (x: number, y: number, d: number) => RGB;
type AlphaFn = (x: number, y: number, d: number) => number;

const img = new Float32Array(W * H * 3);

// ---------- math helpers ----------
const clamp = (v: number, a = 0, b = 1): number => (v < a ? a : v > b ? b : v);
const lerp = (a: number, b: number, t: number): number => a + (b - a) * t;
const smoothstep = (e0: number, e1: number, x: number): number => {
  const t = clamp((x - e0) / (e1 - e0));
  return t * t * (3 - 2 * t);
};
const mix = (a: RGB, b: RGB, t: number): RGB => [lerp(a[0], b[0], t), lerp(a[1], b[1], t), lerp(a[2], b[2], t)];
function hex(h: string): RGB {
  const n = parseInt(h.slice(1), 16);
  return [(n >> 16) & 255, (n >> 8) & 255, n & 255];
}

// ---------- deterministic value noise ----------
function hash(ix: number, iy: number, seed: number): number {
  let h = Math.imul(ix, 374761393) ^ Math.imul(iy, 668265263) ^ Math.imul(seed, 1442695041);
  h = Math.imul(h ^ (h >>> 13), 1274126177);
  h ^= h >>> 16;
  return (h >>> 0) / 4294967296;
}
function vnoise(x: number, y: number, seed: number): number {
  const ix = Math.floor(x);
  const iy = Math.floor(y);
  const fx = x - ix;
  const fy = y - iy;
  const ux = fx * fx * (3 - 2 * fx);
  const uy = fy * fy * (3 - 2 * fy);
  const a = hash(ix, iy, seed);
  const b = hash(ix + 1, iy, seed);
  const c = hash(ix, iy + 1, seed);
  const d = hash(ix + 1, iy + 1, seed);
  return lerp(lerp(a, b, ux), lerp(c, d, ux), uy);
}
function fbm(x: number, y: number, seed: number): number {
  let s = 0;
  let amp = 0.5;
  let f = 1;
  for (let i = 0; i < 4; i++) {
    s += amp * vnoise(x * f, y * f, seed + i * 17);
    f *= 2;
    amp *= 0.5;
  }
  return s / 0.9375;
}

// ---------- signed distance primitives (pixels; negative inside) ----------
const sdCircle = (x: number, y: number, cx: number, cy: number, r: number): number => Math.hypot(x - cx, y - cy) - r;
function sdEllipse(x: number, y: number, cx: number, cy: number, rx: number, ry: number): number {
  const px = x - cx;
  const py = y - cy;
  const k0 = Math.hypot(px / rx, py / ry);
  const k1 = Math.hypot(px / (rx * rx), py / (ry * ry));
  if (k1 === 0) return -Math.min(rx, ry);
  return (k0 * (k0 - 1)) / k1;
}
function sdRoundBox(x: number, y: number, cx: number, cy: number, hx: number, hy: number, r: number): number {
  const qx = Math.abs(x - cx) - hx + r;
  const qy = Math.abs(y - cy) - hy + r;
  return Math.hypot(Math.max(qx, 0), Math.max(qy, 0)) + Math.min(Math.max(qx, qy), 0) - r;
}
function sdSeg(x: number, y: number, ax: number, ay: number, bx: number, by: number): number {
  const pax = x - ax;
  const pay = y - ay;
  const bax = bx - ax;
  const bay = by - ay;
  const h = clamp((pax * bax + pay * bay) / (bax * bax + bay * bay || 1));
  return Math.hypot(pax - bax * h, pay - bay * h);
}
function sdSegs(x: number, y: number, segs: number[]): number {
  let d = 1e9;
  for (let i = 0; i < segs.length; i += 4) {
    const s = sdSeg(x, y, segs[i], segs[i + 1], segs[i + 2], segs[i + 3]);
    if (s < d) d = s;
  }
  return d;
}
function sdTriangle(x: number, y: number, ax: number, ay: number, bx: number, by: number, cx: number, cy: number): number {
  const d = Math.min(sdSeg(x, y, ax, ay, bx, by), sdSeg(x, y, bx, by, cx, cy), sdSeg(x, y, cx, cy, ax, ay));
  const s1 = (bx - ax) * (y - ay) - (by - ay) * (x - ax);
  const s2 = (cx - bx) * (y - by) - (cy - by) * (x - bx);
  const s3 = (ax - cx) * (y - cy) - (ay - cy) * (x - cx);
  const inside = (s1 >= 0 && s2 >= 0 && s3 >= 0) || (s1 <= 0 && s2 <= 0 && s3 <= 0);
  return inside ? -d : d;
}
// 4-point sparkle (astroid-like), approximate distance
function sdSparkle(x: number, y: number, cx: number, cy: number, r: number): number {
  const qx = Math.abs(x - cx) / r;
  const qy = Math.abs(y - cy) / r;
  const v = Math.sqrt(qx) + Math.sqrt(qy);
  return (v - 1) * r * 0.35;
}
function smin(a: number, b: number, k: number): number {
  const h = clamp(0.5 + (0.5 * (b - a)) / k);
  return lerp(b, a, h) - k * h * (1 - h);
}
const smax = (a: number, b: number, k: number): number => -smin(-a, -b, k);
// rotate point (x,y) about (cx,cy) by -ang: maps world -> local frame of a shape rotated by ang
function rot(x: number, y: number, cx: number, cy: number, ang: number): [number, number] {
  const c = Math.cos(ang);
  const s = Math.sin(ang);
  const dx = x - cx;
  const dy = y - cy;
  return [cx + dx * c + dy * s, cy - dx * s + dy * c];
}
const toWorld = (lx: number, ly: number, cx: number, cy: number, ang: number): [number, number] => rot(lx, ly, cx, cy, -ang);

// ---------- painter ----------
function paint(sdf: SDF, box: Box, color: ColorFn, alpha: AlphaFn = () => 1, soft = 1): void {
  const x0 = Math.max(0, Math.floor(box[0]));
  const y0 = Math.max(0, Math.floor(box[1]));
  const x1 = Math.min(W, Math.ceil(box[2]));
  const y1 = Math.min(H, Math.ceil(box[3]));
  for (let y = y0; y < y1; y++) {
    for (let x = x0; x < x1; x++) {
      const px = x + 0.5;
      const py = y + 0.5;
      const d = sdf(px, py);
      const cov = clamp(0.5 - d / soft);
      if (cov <= 0) continue;
      const a = cov * alpha(px, py, d);
      if (a <= 0) continue;
      const c = color(px, py, d);
      const i = (y * W + x) * 3;
      img[i] = lerp(img[i], c[0], a);
      img[i + 1] = lerp(img[i + 1], c[1], a);
      img[i + 2] = lerp(img[i + 2], c[2], a);
    }
  }
}
const solid = (c: RGB): ColorFn => () => c;
const pad = (b: Box, p: number): Box => [b[0] - p, b[1] - p, b[2] + p, b[3] + p];

const INK = hex('#3b2418');
function inked(sdf: SDF, box: Box, color: ColorFn, ow = 5, ink: RGB = INK): void {
  paint((x, y) => sdf(x, y) - ow, pad(box, ow + 2), solid(ink));
  paint(sdf, box, color);
}

// soft "pillow" shading lit from the upper left
const LX = -0.62;
const LY = -0.78;
function bevel(sdf: SDF, base: RGB, hi: RGB, lo: RGB, depth: number, light = 0.75, dark = 0.7): ColorFn {
  return (x, y, d) => {
    const e = 1.5;
    const gx = sdf(x + e, y) - sdf(x - e, y);
    const gy = sdf(x, y + e) - sdf(x, y - e);
    const gl = Math.hypot(gx, gy) || 1;
    const lit = (gx / gl) * LX + (gy / gl) * LY;
    const edge = Math.exp(Math.min(d, 0) / depth);
    let c = base;
    if (lit > 0) c = mix(c, hi, clamp(edge * lit * light));
    else c = mix(c, lo, clamp(edge * -lit * dark));
    return mix(c, lo, edge * 0.12);
  };
}

// ---------- tiny stroke font ----------
function arcPts(cx: number, cy: number, r: number, a0: number, a1: number, n: number): number[][] {
  const pts: number[][] = [];
  for (let i = 0; i <= n; i++) {
    const a = lerp(a0, a1, i / n);
    pts.push([cx + r * Math.cos(a), cy + r * Math.sin(a)]);
  }
  return pts;
}
const PI = Math.PI;
// glyphs: polylines in a box of width w, height 1, y down
const GLYPHS: Record<string, { w: number; lines: number[][][] }> = {
  T: { w: 0.9, lines: [[[0, 0], [0.9, 0]], [[0.45, 0], [0.45, 1]]] },
  A: { w: 0.95, lines: [[[0, 1], [0.475, 0], [0.95, 1]], [[0.2, 0.64], [0.75, 0.64]]] },
  D: { w: 0.85, lines: [[[0, 0], [0, 1]], [[0, 0], [0.35, 0], ...arcPts(0.35, 0.5, 0.5, -PI / 2, PI / 2, 14), [0, 1]]] },
  '-': { w: 0.6, lines: [[[0.05, 0.55], [0.55, 0.55]]] },
  '!': { w: 0.2, lines: [[[0.1, 0], [0.1, 0.62]], [[0.1, 0.97], [0.1, 0.98]]] },
  F: { w: 0.75, lines: [[[0.75, 0], [0, 0], [0, 1]], [[0, 0.5], [0.6, 0.5]]] },
  L: { w: 0.7, lines: [[[0, 0], [0, 1], [0.7, 1]]] },
  O: { w: 0.9, lines: [[...arcPts(0.45, 0.5, 0.45, 0, 2 * PI, 28).map((p) => [p[0], 0.5 + (p[1] - 0.5) * 1.111])]] },
  U: { w: 0.85, lines: [[[0, 0], [0, 0.575], ...arcPts(0.425, 0.575, 0.425, PI, 0, 14), [0.85, 0]]] },
  R: { w: 0.8, lines: [[[0, 1], [0, 0], [0.45, 0], ...arcPts(0.45, 0.26, 0.26, -PI / 2, PI / 2, 10), [0, 0.52]], [[0.38, 0.52], [0.8, 1]]] },
};
// returns flat segment list, text centred at (cx, cy), cap height `size`, rotated by ang
function textSegs(str: string, cx: number, cy: number, size: number, gap: number, ang = 0): number[] {
  let total = 0;
  for (const ch of str) total += GLYPHS[ch].w + gap;
  total -= gap;
  let pen = -total / 2;
  const segs: number[] = [];
  const c = Math.cos(ang);
  const s = Math.sin(ang);
  const place = (gx: number, gy: number): [number, number] => {
    const lx = (pen + gx) * size;
    const ly = (gy - 0.5) * size;
    return [cx + lx * c - ly * s, cy + lx * s + ly * c];
  };
  for (const ch of str) {
    const g = GLYPHS[ch];
    for (const line of g.lines) {
      for (let i = 0; i + 1 < line.length; i++) {
        const a = place(line[i][0], line[i][1]);
        const b = place(line[i + 1][0], line[i + 1][1]);
        segs.push(a[0], a[1], b[0], b[1]);
      }
    }
    pen += g.w + gap;
  }
  return segs;
}
function segBox(segs: number[], p: number): Box {
  let x0 = 1e9, y0 = 1e9, x1 = -1e9, y1 = -1e9;
  for (let i = 0; i < segs.length; i += 2) {
    x0 = Math.min(x0, segs[i]);
    x1 = Math.max(x1, segs[i]);
    y0 = Math.min(y0, segs[i + 1]);
    y1 = Math.max(y1, segs[i + 1]);
  }
  return [x0 - p, y0 - p, x1 + p, y1 + p];
}

// =====================================================================
// SCENE
// =====================================================================
const FLOUR = hex('#fbf7ee');
const COUNTER_Y = 830;

// ---------- background: warm kitchen wall with soft tiles ----------
{
  const top = hex('#fff2dc');
  const bot = hex('#f6c99c');
  const glow = hex('#fff8ea');
  const grout = hex('#e9b98a');
  for (let y = 0; y < COUNTER_Y + 10; y++) {
    for (let x = 0; x < W; x++) {
      let c = mix(top, bot, smoothstep(0, COUNTER_Y, y));
      const r = Math.hypot(x - 505, y - 500) / 470;
      c = mix(c, glow, 0.75 * (1 - smoothstep(0, 1, r)));
      // soft wall tiles
      const tx = ((x + 32) % 128) - 64;
      const ty = ((y + 40) % 128) - 64;
      const tile = sdRoundBox(tx, ty, 0, 0, 60, 60, 14);
      const g = clamp(0.5 + tile / 1.2) * 0.22 * (1 - 0.6 * (1 - smoothstep(0, 1, r)));
      c = mix(c, grout, g);
      const i = (y * W + x) * 3;
      img[i] = c[0];
      img[i + 1] = c[1];
      img[i + 2] = c[2];
    }
  }
}

// ---------- wooden counter ----------
{
  const topA = hex('#eab486');
  const topB = hex('#d4956a');
  const front = hex('#a9693e');
  const frontB = hex('#7f4a2a');
  const edge = hex('#f6cf9e');
  for (let y = COUNTER_Y; y < H; y++) {
    for (let x = 0; x < W; x++) {
      let c: RGB;
      if (y < 905) {
        c = mix(topA, topB, smoothstep(COUNTER_Y, 905, y));
        const grain = fbm(x / 140, y / 9, 5);
        c = mix(c, topB, clamp((grain - 0.45) * 0.9));
      } else {
        c = mix(front, frontB, smoothstep(905, H, y));
        const grain = fbm(x / 160, y / 12, 9);
        c = mix(c, frontB, clamp((grain - 0.4) * 0.8));
      }
      const i = (y * W + x) * 3;
      img[i] = c[0];
      img[i + 1] = c[1];
      img[i + 2] = c[2];
    }
  }
  // back edge soft shadow and front edge highlight
  paint((x, y) => Math.abs(y - COUNTER_Y) - 1, [0, COUNTER_Y - 4, W, COUNTER_Y + 4], solid(hex('#b9784c')), () => 0.6);
  paint((x, y) => Math.abs(y - 906) - 2.5, [0, 900, W, 912], solid(edge), () => 0.9);
}

// ---------- contact shadows ----------
const SHADOW = hex('#6b3a1e');
paint((x, y) => sdEllipse(x, y, 505, 860, 225, 26), [250, 800, 760, 920], solid(SHADOW), () => 0.38, 30);
paint((x, y) => sdEllipse(x, y, 185, 866, 120, 18), [40, 820, 330, 910], solid(SHADOW), () => 0.35, 24);
paint((x, y) => sdEllipse(x, y, 885, 868, 60, 12), [800, 840, 970, 900], solid(SHADOW), () => 0.35, 16);

// ---------- giant flour sack (makes the robot look tiny) ----------
{
  const cx = 180;
  const cy = 690;
  const ang = -0.09;
  const sack: SDF = (x, y) => {
    const [lx, ly] = rot(x, y, cx, cy, ang);
    const body = sdRoundBox(lx, ly, cx, cy + 10, 102, 160, 34);
    // crumpled open top
    const lip = sdRoundBox(lx, ly, cx, cy - 158, 92, 26, 18) + 3 * Math.sin(lx * 0.12);
    return smin(body, lip, 14);
  };
  const box: Box = [40, 480, 330, 880];
  inked(sack, box, bevel(sack, hex('#e9d3a8'), hex('#fff4dc'), hex('#a8825a'), 40), 5);
  // fold lines
  paint((x, y) => {
    const [lx, ly] = rot(x, y, cx, cy, ang);
    return Math.min(sdSeg(lx, ly, cx - 70, cy - 128, cx - 40, cy - 100), sdSeg(lx, ly, cx + 60, cy - 130, cx + 30, cy - 104)) - 2;
  }, box, solid(hex('#a8825a')), () => 0.7);
  // label
  const label: SDF = (x, y) => {
    const [lx, ly] = rot(x, y, cx, cy, ang);
    return sdEllipse(lx, ly, cx, cy + 30, 80, 52);
  };
  inked(label, box, solid(hex('#fff9ec')), 3, hex('#a8825a'));
  const words = textSegs('FLOUR', cx, cy + 30, 30, 0.2, ang);
  const wb = segBox(words, 8);
  paint((x, y) => sdSegs(x, y, words) - 4.5, wb, solid(hex('#b4532e')));
  // flour on the sack mouth and a spill heap on the counter
  paint(sack, box, solid(FLOUR), (x, y) => {
    const [, ly] = rot(x, y, cx, cy, ang);
    return 0.9 * smoothstep(cy - 120, cy - 175, ly) * smoothstep(0.35, 0.6, fbm(x / 18, y / 18, 3));
  });
  const heap: SDF = (x, y) => smin(sdEllipse(x, y, 300, 856, 70, 16), sdEllipse(x, y, 275, 846, 34, 16), 12);
  paint(heap, [200, 820, 390, 880], bevel(heap, FLOUR, hex('#ffffff'), hex('#d9cbb2'), 10));
}

// ---------- an egg (scale reference: the robot is barely taller than 4 eggs) ----------
{
  const egg: SDF = (x, y) => {
    const t = clamp((870 - y) / 130);
    return sdEllipse(x, y, 885, 806, 50 - 8 * t, 62);
  };
  inked(egg, [810, 730, 960, 880], bevel(egg, hex('#f7e6cf'), hex('#ffffff'), hex('#c9a682'), 26), 4);
}

// =====================================================================
// THE ROBOT
// =====================================================================
const MINT = hex('#7fd4c8');
const MINT_HI = hex('#e2fff9');
const MINT_LO = hex('#2f7d78');
const METAL = hex('#a7b6c0');
const METAL_HI = hex('#ffffff');
const METAL_LO = hex('#5b6a75');
// powdery flour: soft patches with a fine grain, never camo-like blotches
const flourMask = (seed: number, amt: number) => (x: number, y: number) =>
  amt * smoothstep(0.56, 0.8, fbm(x / 34, y / 34, seed)) * (0.6 + 0.4 * vnoise(x / 2.5, y / 2.5, seed + 7));

// legs + feet
for (const fx of [462, 550]) {
  const leg: SDF = (x, y) => sdSeg(x, y, fx, 812, fx, 842) - 16;
  inked(leg, [fx - 30, 790, fx + 30, 862], bevel(leg, METAL, METAL_HI, METAL_LO, 10), 4);
  const foot: SDF = (x, y) => sdRoundBox(x, y, fx + (fx < 500 ? -6 : 6), 852, 36, 14, 12);
  inked(foot, [fx - 50, 830, fx + 50, 872], bevel(foot, MINT, MINT_HI, MINT_LO, 12), 4);
}

// body
const bodySdf: SDF = (x, y) => sdRoundBox(x, y, 506, 728, 120, 98, 58);
inked(bodySdf, [380, 620, 632, 832], bevel(bodySdf, MINT, MINT_HI, MINT_LO, 45), 5);
paint(bodySdf, [380, 620, 632, 832], solid(FLOUR), flourMask(21, 0.85));

// neck
const neck: SDF = (x, y) => sdRoundBox(x, y, 506, 612, 34, 28, 10);
inked(neck, [450, 570, 560, 650], bevel(neck, METAL, METAL_HI, METAL_LO, 8), 4);

// arms (behind the loaf)
const LOAF_CX = 512;
const LOAF_CY = 745;
const LOAF_ANG = 0.08;
const handL = toWorld(360, 768, LOAF_CX, LOAF_CY, LOAF_ANG);
const handR = toWorld(650, 772, LOAF_CX, LOAF_CY, LOAF_ANG);
for (const [sx, sy, h] of [[398, 690, handL], [614, 690, handR]] as [number, number, [number, number]][]) {
  const arm: SDF = (x, y) => sdSeg(x, y, sx, sy, h[0], h[1]) - 15;
  inked(arm, [Math.min(sx, h[0]) - 30, Math.min(sy, h[1]) - 30, Math.max(sx, h[0]) + 30, Math.max(sy, h[1]) + 30], bevel(arm, METAL, METAL_HI, METAL_LO, 10), 4);
  const joint: SDF = (x, y) => sdCircle(x, y, sx, sy, 22);
  inked(joint, [sx - 30, sy - 30, sx + 30, sy + 30], bevel(joint, METAL, METAL_HI, METAL_LO, 12), 4);
}

// ---------- head (tilted back a little: proud!) ----------
const HEAD_PX = 506;
const HEAD_PY = 630;
const HEAD_ANG = -0.07;
// the whole head group sits HEAD_LIFT px higher than its drawn coordinates (a longer neck)
const HEAD_LIFT = 30;
const headLocal = (x: number, y: number): [number, number] => {
  const [lx, ly] = rot(x, y, HEAD_PX, HEAD_PY, HEAD_ANG);
  return [lx, ly + HEAD_LIFT];
};
const H_ = (f: (lx: number, ly: number) => number): SDF => (x, y) => {
  const [lx, ly] = headLocal(x, y);
  return f(lx, ly);
};
const HEAD_BOX: Box = [330, 340, 690, 640];
// ear bolts
for (const ex of [368, 644]) {
  const bolt = H_((x, y) => sdCircle(x, y, ex, 522, 26));
  inked(bolt, HEAD_BOX, bevel(bolt, METAL, METAL_HI, METAL_LO, 12), 4);
}
const headSdf = H_((x, y) => sdRoundBox(x, y, 506, 520, 138, 102, 68));
inked(headSdf, HEAD_BOX, bevel(headSdf, MINT, MINT_HI, MINT_LO, 50), 5);
paint(headSdf, HEAD_BOX, solid(FLOUR), (x, y) => {
  const [, ly] = headLocal(x, y);
  const grain = 0.6 + 0.4 * vnoise(x / 2.5, y / 2.5, 34);
  const patches = 0.6 * smoothstep(0.56, 0.8, fbm(x / 34, y / 34, 33));
  const topDust = 0.8 * smoothstep(455, 425, ly) * smoothstep(0.3, 0.6, fbm(x / 16, y / 16, 35));
  return Math.max(patches, topDust) * grain;
});
// face screen
const screen = H_((x, y) => sdRoundBox(x, y, 506, 526, 106, 72, 46));
const SCREEN_A = hex('#3a4d78');
const SCREEN_B = hex('#18223a');
inked(screen, HEAD_BOX, (x, y) => {
  const [, ly] = headLocal(x, y);
  return mix(SCREEN_A, SCREEN_B, smoothstep(455, 600, ly));
}, 4, hex('#24324d'));
// glass reflection
paint(H_((x, y) => Math.max(screen(x, y) + 6, sdSeg(x, y, 420, 520, 480, 460) - 14)), HEAD_BOX, solid(hex('#ffffff')), () => 0.12);

const GLOW = hex('#9dfff4');
const GLOW_SOFT = hex('#5fd8de');
// happy closed eyes ^ ^
const eyeSegs: number[] = [];
for (const ex of [462, 552]) {
  const pts = arcPts(ex, 532, 23, PI + 0.35, 2 * PI - 0.35, 12);
  for (let i = 0; i + 1 < pts.length; i++) eyeSegs.push(pts[i][0], pts[i][1], pts[i + 1][0], pts[i + 1][1]);
}
const eyes = H_((x, y) => sdSegs(x, y, eyeSegs) - 6.5);
paint(eyes, HEAD_BOX, solid(GLOW_SOFT), () => 0.35, 14);
paint(eyes, HEAD_BOX, solid(GLOW));
// big open grin with a tongue
const mouthOuter = H_((x, y) => smax(sdCircle(x, y, 507, 552, 30), 552 - y, 3));
const mouthInner = H_((x, y) => smax(sdCircle(x, y, 507, 552, 23), 557 - y, 3));
paint(mouthOuter, HEAD_BOX, solid(GLOW_SOFT), () => 0.35, 12);
paint(mouthOuter, HEAD_BOX, solid(GLOW));
paint(mouthInner, HEAD_BOX, solid(hex('#0f1a2e')));
const tongue = H_((x, y) => Math.max(sdCircle(x, y, 514, 578, 13), mouthInner(x, y)));
paint(tongue, HEAD_BOX, solid(hex('#ff7fa3')));
// blush
for (const bx of [428, 586]) {
  paint(H_((x, y) => sdEllipse(x, y, bx, 566, 21, 11)), HEAD_BOX, solid(hex('#ff8db3')), () => 0.6, 4);
}

// ---------- baker's toque, worn at a jaunty angle ----------
{
  const HAT_ANG = 0.13;
  const hp = (x: number, y: number): [number, number] => {
    const [lx, ly] = rot(x, y, 506, 420 - HEAD_LIFT, HAT_ANG + HEAD_ANG);
    return [lx, ly + HEAD_LIFT];
  };
  const puff: SDF = (x, y) => {
    const [lx, ly] = hp(x, y);
    let d = sdCircle(lx, ly, 444, 364, 52);
    d = smin(d, sdCircle(lx, ly, 506, 334, 66), 18);
    d = smin(d, sdCircle(lx, ly, 572, 366, 52), 18);
    d = smin(d, sdRoundBox(lx, ly, 508, 392, 88, 30, 20), 16);
    return d;
  };
  const band: SDF = (x, y) => {
    const [lx, ly] = hp(x, y);
    return sdRoundBox(lx, ly, 507, 420, 98, 26, 12);
  };
  const HAT_BOX: Box = [360, 195, 660, 430];
  // antenna poking out through the top of the hat
  const ant: SDF = (x, y) => sdSeg(x, y, 532, 270, 548, 208) - 5;
  inked(ant, [500, 170, 590, 290], bevel(ant, METAL, METAL_HI, METAL_LO, 4), 3.5);
  const WHITE = hex('#fffdf7');
  const HAT_LO = hex('#b8c3d6');
  inked(puff, HAT_BOX, bevel(puff, WHITE, hex('#ffffff'), HAT_LO, 30, 0.6, 0.8), 5);
  inked(band, HAT_BOX, bevel(band, WHITE, hex('#ffffff'), HAT_LO, 14, 0.6, 0.8), 5);
  // pleats
  paint((x, y) => {
    const [lx, ly] = hp(x, y);
    let d = 1e9;
    for (const px of [470, 507, 544]) d = Math.min(d, sdSeg(lx, ly, px, 352, px + 2, 392));
    return d - 2;
  }, HAT_BOX, solid(HAT_LO), () => 0.55);
  // antenna bulb (in front of the puff)
  const bulb: SDF = (x, y) => sdCircle(x, y, 549, 202, 13);
  paint(bulb, [500, 150, 600, 255], solid(hex('#ffe38a')), () => 0.45, 22);
  inked(bulb, [520, 175, 580, 230], bevel(bulb, hex('#ffcf4a'), hex('#fff8d0'), hex('#d98a1a'), 8), 3.5);
}

// ---------- THE LOPSIDED SOURDOUGH ----------
const L = (f: (lx: number, ly: number) => number): SDF => (x, y) => {
  const [lx, ly] = rot(x, y, LOAF_CX, LOAF_CY, LOAF_ANG);
  return f(lx, ly);
};
// a round sourdough boule that ballooned up on one side and slumped on the other
const loaf = L((x, y) => {
  let d = sdEllipse(x, y, 515, 765, 140, 92); // the round boule
  d = smin(d, sdCircle(x, y, 445, 685, 102), 50); // over-proofed side, towering up
  d = smax(d, -sdCircle(x, y, 660, 655, 78), 26); // the other shoulder caved right in
  return smax(d, y - 815, 14); // flat bottom
});
const LOAF_BOX: Box = [320, 580, 750, 850];
{
  const crust = hex('#dc9442');
  const crustHi = hex('#ffd98f');
  const crustLo = hex('#7a3a12');
  const baseShade = bevel(loaf, crust, crustHi, crustLo, 52, 0.85, 0.8);
  inked(loaf, LOAF_BOX, (x, y, d) => {
    const [, ly] = rot(x, y, LOAF_CX, LOAF_CY, LOAF_ANG);
    let c = baseShade(x, y, d);
    // lightly blistered, well-baked crust
    c = mix(c, hex('#b8692a'), 0.25 * smoothstep(0.55, 0.85, fbm(x / 14, y / 14, 51)));
    c = mix(c, crustLo, 0.45 * smoothstep(770, 815, ly));
    return c;
  }, 5.5);
  // classic floury cap: a bright white dusting over the dome, ragged at its edge
  paint(loaf, LOAF_BOX, solid(FLOUR), (x, y, d) => {
    const [lx, ly] = rot(x, y, LOAF_CX, LOAF_CY, LOAF_ANG);
    const grain = 0.7 + 0.3 * vnoise(x / 2.2, y / 2.2, 62);
    const edge = 690 - 0.25 * (lx - 445) + 40 * (fbm(lx / 40, ly / 40, 61) - 0.5);
    return 0.92 * smoothstep(edge + 22, edge - 18, ly) * grain * clamp(-d / 7);
  });
  // the score: one big curved "ear" opening across the dome
  const toSegs = (pts: number[][]): number[] => {
    const s: number[] = [];
    for (let i = 0; i + 1 < pts.length; i++) s.push(pts[i][0], pts[i][1], pts[i + 1][0], pts[i + 1][1]);
    return s;
  };
  const cutSegs = toSegs(arcPts(500, 900, 240, -2.1, -1.3, 20));
  const lipSegs = toSegs(arcPts(500, 900, 254, -2.06, -1.34, 20));
  // raised crust lip above the cut (the "ear")
  const lip = L((x, y) => sdSegs(x, y, lipSegs) - 7);
  paint(lip, LOAF_BOX, (x, y) => mix(hex('#e8a557'), hex('#8a4517'), smoothstep(0.3, 0.8, fbm(x / 8, y / 8, 73))));
  const cutOuter = L((x, y) => sdSegs(x, y, cutSegs) - 11);
  const cutInner = L((x, y) => sdSegs(x, y, cutSegs) - 6.5);
  paint(cutOuter, LOAF_BOX, solid(hex('#5a2a0f')));
  paint(cutInner, LOAF_BOX, (x, y) => mix(hex('#f8e2b0'), hex('#e3b877'), fbm(x / 6, y / 6, 71)));
  // glossy highlight on the towering side
  paint(L((x, y) => sdEllipse(x, y, 420, 646, 38, 16)), LOAF_BOX, solid(hex('#fff0cf')), () => 0.4, 12);
}

// hands gripping the loaf ends (in front of it)
for (const [hx, hy] of [handL, handR]) {
  const mitt: SDF = (x, y) => sdCircle(x, y, hx, hy, 27);
  inked(mitt, [hx - 40, hy - 40, hx + 40, hy + 40], bevel(mitt, MINT, MINT_HI, MINT_LO, 14), 4);
  const dir = hx < 500 ? 1 : -1;
  for (const k of [-1, 0, 1]) {
    const f: SDF = (x, y) => sdCircle(x, y, hx + dir * 24, hy + k * 15, 9);
    inked(f, [hx - 50, hy - 50, hx + 50, hy + 50], bevel(f, MINT, MINT_HI, MINT_LO, 6), 3.5);
  }
  paint(mitt, [hx - 40, hy - 40, hx + 40, hy + 40], solid(FLOUR), flourMask(81, 0.9));
}

// ---------- flour puffs in the air ----------
for (const [px, py, r, a] of [
  [318, 812, 16, 0.3], [300, 790, 9, 0.25], [738, 820, 14, 0.3], [758, 800, 8, 0.25],
] as number[][]) {
  paint((x, y) => sdCircle(x, y, px, py, r), [px - r - 20, py - r - 20, px + r + 20, py + r + 20], solid(FLOUR), () => a, 10);
}

// ---------- pride sparkles ----------
for (const [sx, sy, r] of [[318, 610, 26], [770, 660, 32], [740, 580, 16], [302, 488, 13]] as number[][]) {
  const sp: SDF = (x, y) => sdSparkle(x, y, sx, sy, r);
  const b: Box = [sx - r - 20, sy - r - 20, sx + r + 20, sy + r + 20];
  paint(sp, b, solid(hex('#fff3b0')), () => 0.5, 10);
  paint(sp, b, solid(hex('#ffd84a')));
  paint((x, y) => sdSparkle(x, y, sx, sy, r * 0.45), b, solid(hex('#fffbe6')));
}

// ---------- speech bubble: "TA-DA!" ----------
{
  const bubble: SDF = (x, y) =>
    smin(sdRoundBox(x, y, 800, 176, 182, 78, 62), sdTriangle(x, y, 680, 228, 738, 240, 652, 318), 10);
  const BB: Box = [600, 80, 1000, 350];
  inked(bubble, BB, bevel(bubble, hex('#ffffff'), hex('#ffffff'), hex('#d8dde6'), 22, 0.2, 0.6), 5.5);
  const words = textSegs('TA-DA!', 800, 176, 62, 0.22);
  const wb = segBox(words, 20);
  paint((x, y) => sdSegs(x, y, words) - 13, wb, solid(INK));
  paint((x, y) => sdSegs(x, y, words) - 8.5, wb, (x, y) => mix(hex('#ff8a3d'), hex('#e0442c'), smoothstep(150, 205, y)));
}

// ---------- gentle vignette ----------
for (let y = 0; y < H; y++) {
  for (let x = 0; x < W; x++) {
    const r = Math.hypot((x - 512) / 512, (y - 540) / 540);
    const k = 1 - 0.22 * smoothstep(0.75, 1.45, r);
    const i = (y * W + x) * 3;
    img[i] *= k;
    img[i + 1] *= k;
    img[i + 2] *= k;
  }
}

// =====================================================================
// PNG encoder (RGB, 8-bit, Paeth filter, zlib level 9)
// =====================================================================
const CRC_TABLE = (() => {
  const t = new Uint32Array(256);
  for (let n = 0; n < 256; n++) {
    let c = n;
    for (let k = 0; k < 8; k++) c = c & 1 ? 0xedb88320 ^ (c >>> 1) : c >>> 1;
    t[n] = c >>> 0;
  }
  return t;
})();
function crc32(buf: Uint8Array): number {
  let c = 0xffffffff;
  for (let i = 0; i < buf.length; i++) c = CRC_TABLE[(c ^ buf[i]) & 0xff] ^ (c >>> 8);
  return (c ^ 0xffffffff) >>> 0;
}
function chunk(type: string, data: Uint8Array): Buffer {
  const out = Buffer.alloc(12 + data.length);
  out.writeUInt32BE(data.length, 0);
  out.write(type, 4, 'ascii');
  Buffer.from(data).copy(out, 8);
  out.writeUInt32BE(crc32(out.subarray(4, 8 + data.length)), 8 + data.length);
  return out;
}
function encodePNG(): Buffer {
  const stride = W * 3;
  const px = new Uint8Array(W * H * 3);
  for (let i = 0; i < px.length; i++) px[i] = Math.round(clamp(img[i], 0, 255));
  const raw = new Uint8Array((stride + 1) * H);
  for (let y = 0; y < H; y++) {
    const o = y * (stride + 1);
    raw[o] = 4; // Paeth
    for (let x = 0; x < stride; x++) {
      const cur = px[y * stride + x];
      const a = x >= 3 ? px[y * stride + x - 3] : 0;
      const b = y > 0 ? px[(y - 1) * stride + x] : 0;
      const c = x >= 3 && y > 0 ? px[(y - 1) * stride + x - 3] : 0;
      const p = a + b - c;
      const pa = Math.abs(p - a);
      const pb = Math.abs(p - b);
      const pc = Math.abs(p - c);
      const pred = pa <= pb && pa <= pc ? a : pb <= pc ? b : c;
      raw[o + 1 + x] = (cur - pred) & 255;
    }
  }
  const ihdr = Buffer.alloc(13);
  ihdr.writeUInt32BE(W, 0);
  ihdr.writeUInt32BE(H, 4);
  ihdr[8] = 8; // bit depth
  ihdr[9] = 2; // RGB
  ihdr[10] = 0;
  ihdr[11] = 0;
  ihdr[12] = 0;
  const sig = Buffer.from([137, 80, 78, 71, 13, 10, 26, 10]);
  return Buffer.concat([sig, chunk('IHDR', ihdr), chunk('IDAT', deflateSync(raw, { level: 9 })), chunk('IEND', new Uint8Array(0))]);
}

const outDir = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
mkdirSync(outDir, { recursive: true });
const png = encodePNG();
writeFileSync(join(outDir, 'entry.png'), png);
console.log(`wrote ${join(outDir, 'entry.png')} (${png.length} bytes)`);
