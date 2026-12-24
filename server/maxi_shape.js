'use strict';

/* How the points a Maxi Yatzy sheet has yet to earn are spread around their mean.

   A small network, fitted by trainer/exact/train_shape.py to 60 million sheets
   played out by the exact Max-EV strategy. The bots only take the *shape* from it
   when the exact table is available; `NetValues` also exposes its estimate of the
   mean (within about 0.8 points) for machines that have no table. */

const fs = require('node:fs');
const path = require('node:path');
const X = require('./maxi_exact.js');

const { N_CELLS, N_UPPER, FULL_MASK, TARGET, popcount } = X;
const DEFAULT_SHAPE_PATH = path.join(__dirname, 'maxi_shape.bin');
/* The output changes slowly with banked rolls, so it is evaluated at these counts
   and interpolated in between. */
const ROLL_GRID = [0, 1, 3, 6, 11, 20, 40];

class ShapeNet {
    constructor(file = DEFAULT_SHAPE_PATH) {
        const buf = fs.readFileSync(file), headerLength = buf.readUInt32LE(0);
        const h = JSON.parse(buf.subarray(4, 4 + headerLength).toString('utf8'));
        if (h.format !== 'maxi-shape-v1' || h.inputs !== 32) throw new Error(`Unsupported model format: ${h.format}`);
        const H = h.hidden, size = { 'i.weight': H * 32, 'i.bias': H, 'p.weight': h.bins * H, 'p.bias': h.bins, 'v.weight': H, 'v.bias': 1 };
        let at = 4 + headerLength;
        this.t = {};
        for (const name of h.tensors) {
            const n = size[name] ?? (name.endsWith('.weight') ? H * H : H);
            this.t[name] = new Float32Array(buf.buffer.slice(buf.byteOffset + at, buf.byteOffset + at + n * 4));
            at += n * 4;
        }
        Object.assign(this, { hidden: H, blocks: h.blocks, bins: h.bins, lo: h.lo, width: h.width });
        this.cache = new Map();
    }

    /* { p, shift, mean }: bin b sits at `mean + shift + lo + width * b` points,
       with `shift` chosen so the distribution averages exactly `mean`. */
    at(mask, upper, banked) {
        const key = (mask * 128 + X.classOf(mask, upper)) * 64 + banked;
        let s = this.cache.get(key);
        if (!s) {
            s = this.evaluate(mask, X.classUpper[mask & 63][X.classOf(mask, upper)], banked);
            if (this.cache.size >= 20000) this.cache.clear();
            this.cache.set(key, s);
        }
        return s;
    }

    evaluate(mask, upper, banked) {
        const H = this.hidden, t = this.t;
        const h = silu(dense(t['i.weight'], t['i.bias'], features(mask, upper, banked), H));
        for (let b = 0; b < this.blocks; b++) {
            const z = silu(dense(t[`a.${b}.weight`], t[`a.${b}.bias`], h, H));
            const y = dense(t[`b.${b}.weight`], t[`b.${b}.bias`], z, H);
            for (let i = 0; i < H; i++) h[i] += y[i];
        }
        silu(h);
        const p = dense(t['p.weight'], t['p.bias'], h, this.bins);
        const mean = 100 * dense(t['v.weight'], t['v.bias'], h, 1)[0];
        let top = -Infinity, sum = 0, mu = 0;
        for (const v of p) if (v > top) top = v;
        for (let b = 0; b < p.length; b++) sum += p[b] = Math.exp(p[b] - top);
        for (let b = 0; b < p.length; b++) { p[b] /= sum; mu += p[b] * (this.lo + this.width * b); }
        return { p, shift: -mu, mean };
    }
}

function features(mask, upper, banked) {
    const x = new Float32Array(32);
    let open = 0, openUpper = 0, left = 0, par = 0;
    for (let c = 0; c < N_CELLS; c++) {
        const isOpen = !(mask >> c & 1);
        if (isOpen) { x[c] = 1; open++; }
        if (c < N_UPPER) {
            if (isOpen) { openUpper++; left += 6 * (c + 1); } else par += 4 * (c + 1);
        }
    }
    const done = upper >= TARGET, dead = upper + left < TARGET, live = !done && !dead;
    x.set([
        upper / 84, done ? 1 : 0, dead ? 1 : 0, live ? (upper - par) / 20 : 0, live ? (84 - upper) / Math.max(1, left) : 0,
        openUpper / 6, open / 20, banked / 20, Math.log1p(banked) / 3.7, banked === 0 ? 1 : 0, Math.min(banked, 4) / 4,
        Math.min(banked / (open + 1), 3) / 3,
    ], N_CELLS);
    return x;
}

function dense(weight, bias, x, outputs) {
    const y = new Float32Array(outputs), n = x.length;
    for (let o = 0; o < outputs; o++) {
        let sum = bias[o];
        for (let i = 0, w = o * n; i < n; i++, w++) sum += weight[w] * x[i];
        y[o] = sum;
    }
    return y;
}

function silu(x) {
    for (let i = 0; i < x.length; i++) x[i] /= 1 + Math.exp(-x[i]);
    return x;
}

/* Same interface as EvTable, but estimated. */
class NetValues {
    constructor(net) { this.net = net; this.rows = new Map(); }

    row(mask, upper) {
        const n = 2 * popcount(mask) + 1;
        if (mask === FULL_MASK) return new Float32Array(n);
        const key = mask * 128 + X.classOf(mask, upper);
        let row = this.rows.get(key);
        if (!row) {
            const at = ROLL_GRID.map(e => this.net.at(mask, upper, Math.min(n - 1, e)).mean);
            row = Float32Array.from({ length: n }, (_, e) => {
                let i = 0;
                while (ROLL_GRID[i + 2] <= e) i++;
                const lo = ROLL_GRID[i], hi = Math.min(n - 1, ROLL_GRID[i + 1]);
                return hi > lo ? at[i] + (at[i + 1] - at[i]) * (e - lo) / (hi - lo) : at[i];
            });
            if (this.rows.size >= 20000) this.rows.clear();
            this.rows.set(key, row);
        }
        return row;
    }
}

module.exports = { ShapeNet, NetValues, ROLL_GRID, DEFAULT_SHAPE_PATH };
