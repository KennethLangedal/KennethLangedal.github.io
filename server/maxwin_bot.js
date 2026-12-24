'use strict';

/* TURID da DESTROYER: Target-Uncertainty Representations from Iterative
   Dynamic-programming, distribution-aware, with Deep Exact Search over Turns and
   Rolls, Outplaying Your Every Response. Its id in rooms and the API is `maxwin`.

   Plays Maxi Yatzy to finish first, not to score the most.

   Every way of ending the turn is valued by the probability of winning the game
   from there, and the turn is then solved exactly for that value. The win
   probability combines three parts:

     1. The expected remaining score of every player: exact, from the solved game
        (tools/build_maxi_table.js).
     2. How that remaining score is spread around its mean. Scores are lumpy and
        skewed (a missed bonus or Maxi Yatzy costs 100+), so this comes from a
        small network fitted to 60 million sheets played out optimally.
     3. The last three turns, where nothing is estimated: the search covers every
        remaining roll of ours, against opponents' exact score distributions.

   Opponents are assumed to maximise their own score from here on. */

const X = require('./maxi_exact.js');
const { createKernel, LANES, STRIDE } = require('./turn_kernel.js');
const { ShapeNet, NetValues, ROLL_GRID } = require('./maxi_shape.js');

const { N_CELLS, N_OUTCOMES, N_UPPER, FULL_MASK, TARGET, BONUS, REROLLS, popcount, applyOutcome } = X;
const T_MAX = 1400;                          // final scores are below this
const EXACT_TURNS = 3;
/* Worth of one expected point, in win probability. Only large enough to choose
   between moves that win equally often, such as when the game is already decided. */
const TIE_BREAK = 2e-9;

// --- win probability ------------------------------------------------------------

/* Exact distribution of the points a sheet still earns under Max-EV play. */
function remainingPmf(values, mask, upper, banked, cache = new Map()) {
    if (mask === FULL_MASK) return Float64Array.of(1);
    const key = `${mask}|${X.classOf(mask, upper)}|${banked}`;
    if (cache.has(key)) return cache.get(key);
    const pmf = [];
    X.evTurn(values, mask, upper, REROLLS + banked).outcomeProbabilities().forEach((probs, k) => {
        for (let o = 0; o < N_OUTCOMES; o++) {
            if (!probs[o]) continue;
            const to = applyOutcome(mask, upper, o);
            const rest = remainingPmf(values, to.mask, to.upper, to.mask === FULL_MASK ? 0 : k, cache);
            for (let t = 0; t < rest.length; t++) pmf[to.points + t] = (pmf[to.points + t] || 0) + probs[o] * rest[t];
        }
    });
    const out = Float64Array.from({ length: pmf.length }, (_, t) => pmf[t] || 0);
    cache.set(key, out);
    return out;
}

class MaxWinEngine {
    /* `values` supplies expected remaining scores: an EvTable, or NetValues. */
    constructor(values, net) {
        this.values = values;
        this.net = net;
        this.kernel = createKernel();
    }

    /* P(final < t) + P(final = t) / 2 for a player who still has turns left. */
    finalCdf(sheet) {
        const cdf = new Float64Array(T_MAX), { mask, upper, extra, total } = sheet;
        if (N_CELLS - popcount(mask) <= EXACT_TURNS) {
            const pmf = remainingPmf(this.values, mask, upper, extra);
            let below = 0;
            for (let t = total; t < T_MAX; t++) {
                const p = pmf[t - total] || 0;
                cdf[t] = below + p / 2;
                below += p;
            }
            return cdf;
        }
        const { p, shift } = this.net.at(mask, upper, extra), { bins, lo, width } = this.net;
        const origin = total + this.values.row(mask, upper)[extra] + shift + lo;
        const below = new Float64Array(bins + 1);
        for (let b = 0; b < bins; b++) below[b + 1] = below[b] + p[b];
        // Each bin is spread linearly towards its neighbours.
        for (let t = 0; t < T_MAX; t++) {
            const y = (t - origin) / width, b = Math.floor(y), f = y - b;
            if (b >= bins) cdf[t] = 1;
            else if (b >= -1) cdf[t] = Math.min(1, (b > 0 ? below[b] : 0) + (b >= 0 ? p[b] * (1 - (1 - f) ** 2 / 2) : 0) + (b + 1 < bins ? p[b + 1] * f * f / 2 : 0));
        }
        return cdf;
    }

    /* equity[t] = our share of the win if we finish on t points. Ties are shared. */
    equity(opponents) {
        const g = new Float64Array(T_MAX);
        let best = -1, tied = 0;
        const active = [];
        for (const o of opponents) {
            if (o.mask !== FULL_MASK) active.push(this.finalCdf(o));
            else if (o.total > best) { best = o.total; tied = 1; } else if (o.total === best) tied++;
        }
        for (let t = 0; t < T_MAX; t++) {
            let v = t > best ? 1 : t === best ? 1 / (1 + tied) : 0;
            for (const cdf of active) v *= cdf[t];
            g[t] = v;
        }
        return g;
    }

    /* leaf[k][outcome] = probability of winning after ending the turn that way. */
    leaves(me, equity, kMax) {
        const { net } = this, { mask, upper, total } = me;
        const leaf = Array.from({ length: kMax + 1 }, () => new Float64Array(N_OUTCOMES).fill(-Infinity));
        const mix = new Float64Array(net.bins);
        for (let o = 0; o < N_OUTCOMES; o++) {
            if (mask >> X.outcomeCell[o] & 1) continue;
            const to = applyOutcome(mask, upper, o), most = 2 * popcount(to.mask), means = this.values.row(to.mask, to.upper);
            for (let k = 0, i = 0; k <= kMax; k++) {
                while (ROLL_GRID[i + 1] <= k) i++;
                const a = net.at(to.mask, to.upper, Math.min(most, ROLL_GRID[i])), w = i + 1 < ROLL_GRID.length ? (k - ROLL_GRID[i]) / (ROLL_GRID[i + 1] - ROLL_GRID[i]) : 0;
                const b = w > 0 ? net.at(to.mask, to.upper, Math.min(most, ROLL_GRID[i + 1])) : a;
                for (let j = 0; j < net.bins; j++) mix[j] = a.p[j] * (1 - w) + b.p[j] * w;
                const origin = total + to.points + means[k] + a.shift * (1 - w) + b.shift * w + net.lo;
                let win = 0;
                for (let j = 0; j < net.bins; j++) {
                    if (mix[j] < 1e-7) continue;
                    const t = Math.min(T_MAX - 2, Math.max(0, origin + net.width * j)), n = Math.floor(t);
                    win += mix[j] * (equity[n] + (t - n) * (equity[n + 1] - equity[n]));
                }
                leaf[k][o] = win;
            }
        }
        return leaf;
    }

    /* The same values with nothing estimated: our best play over every remaining
       turn, re-planned after every roll. Sheets are (filled, upper, total). */
    exactLeaves(me, equity, kMax) {
        const depth = N_CELLS - popcount(me.mask);
        const layers = Array.from({ length: depth + 1 }, () => new Map());
        const at = t => equity[Math.min(T_MAX - 1, t)];
        const visit = (layer, mask, upper, total) => {
            const u = X.classUpper[mask & 63][X.classOf(mask, upper)], key = (mask * 128 + u) * 2048 + total;
            let node = layers[layer].get(key);
            if (!node) {
                node = { mask, upper: u, total, next: null, value: null };
                layers[layer].set(key, node);
                // Already won or lost whatever happens: no need to look further.
                if (at(total) >= 1 - 1e-9) node.value = 1;
                else if (at(total + mostPoints(mask, u)) <= 1e-9) node.value = 0;
                else if (mask === FULL_MASK) node.value = at(total);
                else node.next = expand(layer, node);
            }
            return node;
        };
        const expand = (layer, { mask, upper, total }) => {
            const next = [];
            for (let o = 0; o < N_OUTCOMES; o++) {
                if (mask >> X.outcomeCell[o] & 1) continue;
                const to = applyOutcome(mask, upper, o);
                next.push([o, visit(layer + 1, to.mask, to.upper, total + to.points)]);
            }
            return next;
        };
        const root = expand(0, me);
        const { leaf, start, solve } = this.kernel;
        for (let layer = depth - 1; layer >= 1; layer--) {
            const k = me.extra + 2 * layer + REROLLS;  // most rolls a player can have here
            const pending = [...layers[layer].values()].filter(n => n.next).sort((a, b) => a.mask - b.mask);
            for (let i = 0; i < pending.length;) {
                const group = [pending[i]];
                while (group.length < LANES && pending[i + group.length]?.mask === pending[i].mask) group.push(pending[i + group.length]);
                group.forEach((node, lane) => {
                    for (const [o, child] of node.next) for (let j = 0, to = o * LANES + lane; j <= k; j++, to += STRIDE)
                        leaf[to] = typeof child.value === 'number' ? child.value : child.value[j];
                });
                solve(group[0].mask, k);
                group.forEach((node, lane) => {
                    node.value = Float32Array.from({ length: k - REROLLS + 1 }, (_, e) => start[(e + REROLLS) * LANES + lane]);
                    node.next = null;
                });
                i += group.length;
            }
        }
        const out = Array.from({ length: kMax + 1 }, () => new Float64Array(N_OUTCOMES).fill(-Infinity));
        for (const [o, child] of root) for (let k = 0; k <= kMax; k++) out[k][o] = typeof child.value === 'number' ? child.value : child.value[k];
        return out;
    }

    /* Solves the whole turn. Sheets are { mask, upper, extra, total }; `kMax` is
       the number of rolls left after the first one. */
    turn(me, opponents, kMax = REROLLS + me.extra) {
        const equity = this.equity(opponents);
        const leaf = N_CELLS - popcount(me.mask) <= EXACT_TURNS ? this.exactLeaves(me, equity, kMax) : this.leaves(me, equity, kMax);
        for (let o = 0; o < N_OUTCOMES; o++) {
            if (me.mask >> X.outcomeCell[o] & 1) continue;
            const to = applyOutcome(me.mask, me.upper, o), means = this.values.row(to.mask, to.upper);
            for (let k = 0; k <= kMax; k++) leaf[k][o] += TIE_BREAK * (to.points + means[k]);
        }
        return new X.Turn(me.mask, kMax, leaf);
    }
}

function mostPoints(mask, upper) {
    let sum = upper < TARGET && (mask & 63) !== 63 ? BONUS : 0;
    for (let c = 0; c < N_CELLS; c++) if (!(mask >> c & 1)) sum += X.maxPoints[c];
    return sum;
}

// --- bot interface ----------------------------------------------------------------

const sheetOf = p => ({ mask: p.mask, upper: X.clampUpper(p.upper), extra: p.mask === FULL_MASK ? 0 : p.extra, total: p.score + p.bonus });

class MaxWinBot {
    /* `table`: an EvTable, or null to fall back to the network's estimate of the
       expected scores (no 2.7 GB file needed, slightly weaker). */
    constructor({ table = null, net = new ShapeNet() } = {}) {
        this.mode = table ? 'max-win' : 'max-win-approximate';
        this.engine = new MaxWinEngine(table || new NetValues(net), net);
    }

    planTurn(room, seat) {
        const me = sheetOf(room.players[seat]), others = room.players.filter((_, i) => i !== seat).map(sheetOf);
        const kMax = room.rolls - (room.rolled ? 0 : 1), { mode, engine } = this;
        // Alone at the table there is nobody to beat, so play for points.
        const turn = others.length ? engine.turn(me, others, kMax) : X.evTurn(engine.values, me.mask, me.upper, kMax);
        return { mode, decide: (dice, rollsLeft) => X.toMove(turn, dice, rollsLeft, mode) };
    }
}

module.exports = { MaxWinBot, MaxWinEngine, remainingPmf };
