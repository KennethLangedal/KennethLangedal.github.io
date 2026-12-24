'use strict';

/* Exact Maxi Yatzy mathematics, shared by the bots and by tools/build_maxi_table.js.

   A turn boundary is fully described by (filled cells, upper sum, banked rolls),
   and the value of such a state is the exact expected number of points still to
   come under optimal play. There are 713,572,352 distinct states once upper sums
   that can no longer matter are merged, so the game is solved outright: nothing
   in this file is learned or approximated.

   Dice are handled on the lattice of multisets of 0..6 dice. Nodes 0..461 are the
   dice you may keep (0..5 of them); node 462 + rollId is a full roll. Rolling one
   more die moves up one level, so one pass of averages gives the value of every
   possible keep, and one pass of maxima gives the best keep for every roll. */

const fs = require('node:fs');
const os = require('node:os');
const path = require('node:path');
const { buildRules } = require('../shared/rules.js');

const rules = buildRules('maxi');
const N_CELLS = rules.nCells;
const N_ROLLS = rules.nRolls;
const FULL_MASK = (1 << N_CELLS) - 1;
const TARGET = rules.bonusTarget;
const BONUS = rules.bonusPoints;
const REROLLS = rules.rollsPerTurn - 1;  // rolls left after the compulsory first one
const N_NODES = 924;
const ROLL0 = N_NODES - N_ROLLS;
const N_UPPER = 6;

// --- dice lattice -----------------------------------------------------------

const nodeCounts = [];
const nodeByKey = new Map();
const addNode = c => { nodeByKey.set(c.join(), nodeCounts.length); nodeCounts.push([...c]); };
for (let size = 0; size < 6; size++) {
    (function fill(face, left, c) {
        if (face === 5) { c[5] = left; addNode(c); return; }
        for (let v = 0; v <= left; v++) { c[face] = v; fill(face + 1, left - v, c); }
    })(0, size, [0, 0, 0, 0, 0, 0]);
}
for (let r = 0; r < N_ROLLS; r++) addNode(rules.counts[r]);

const up = new Int16Array(ROLL0 * 6);        // node reached by adding a die of each face
const downStart = new Int16Array(N_NODES + 1);
const downList = [];                         // nodes reached by dropping one die
for (let i = 0; i < N_NODES; i++) {
    const c = [...nodeCounts[i]];
    downStart[i] = downList.length;
    for (let f = 0; f < 6; f++) {
        if (i < ROLL0) { c[f]++; up[i * 6 + f] = nodeByKey.get(c.join()); c[f]--; }
        if (c[f] > 0) { c[f]--; downList.push(nodeByKey.get(c.join())); c[f]++; }
    }
}
downStart[N_NODES] = downList.length;
const down = Int16Array.from(downList);

// --- outcomes: the distinct (category, points) results of a turn -------------

const outcomeCell = [];
const outcomePoints = [];
const rollOutcome = new Uint8Array(N_ROLLS * N_CELLS);
for (let c = 0; c < N_CELLS; c++) {
    const ids = new Map();
    for (let r = 0; r < N_ROLLS; r++) {
        const s = rules.score[r][c];
        if (!ids.has(s)) { ids.set(s, outcomeCell.length); outcomeCell.push(c); outcomePoints.push(s); }
        rollOutcome[r * N_CELLS + c] = ids.get(s);
    }
}
const N_OUTCOMES = outcomeCell.length;
const maxPoints = Array.from({ length: N_CELLS }, (_, c) => Math.max(...rules.score.map(s => s[c])));

// --- state indexing ----------------------------------------------------------

const popcount = x => { let n = 0; for (; x; x &= x - 1) n++; return n; };

/* Upper sums reachable with a given set of filled upper cells, with every sum
   from which the bonus is already out of reach merged into one class. */
const upperClass = new Int16Array(64 * (TARGET + 1)).fill(-1);
const classUpper = [];                       // [filled upper cells][class] -> a representative sum
for (let um = 0; um < 64; um++) {
    let sums = new Set([0]);
    let left = 0;
    for (let f = 0; f < N_UPPER; f++) {
        if (um >> f & 1) {
            const next = new Set();
            for (const s of sums) for (let k = 0; k <= 6; k++) next.add(Math.min(TARGET, s + k * (f + 1)));
            sums = next;
        } else left += 6 * (f + 1);
    }
    classUpper[um] = [];
    let dead = -1;
    for (const s of [...sums].sort((a, b) => a - b)) {
        if (s + left < TARGET && dead >= 0) { upperClass[um * (TARGET + 1) + s] = dead; continue; }
        if (s + left < TARGET) dead = classUpper[um].length;
        upperClass[um * (TARGET + 1) + s] = classUpper[um].length;
        classUpper[um].push(s);
    }
}

const N_LOWER = N_CELLS - N_UPPER;
const innerOffset = [];                      // [filled lower count][filled upper cells]
const blockSize = [];
for (let nl = 0; nl <= N_LOWER; nl++) {
    innerOffset[nl] = [];
    let o = 0;
    for (let um = 0; um < 64; um++) {
        innerOffset[nl][um] = o;
        o += classUpper[um].length * (2 * (nl + popcount(um)) + 1);
    }
    blockSize[nl] = o;
}
const blockOffset = new Float64Array((1 << N_LOWER) + 1);
for (let L = 0; L < 1 << N_LOWER; L++) blockOffset[L + 1] = blockOffset[L] + blockSize[popcount(L)];
const TOTAL_STATES = blockOffset[1 << N_LOWER];

const clampUpper = u => Math.min(TARGET, u);
const classOf = (mask, upper) => upperClass[(mask & 63) * (TARGET + 1) + clampUpper(upper)];

/* Position of the first banked-roll value of a sheet; 2 * filled + 1 follow. */
function rowIndex(mask, upper) {
    const um = mask & 63, L = mask >> 6, nl = popcount(L);
    return blockOffset[L] + innerOffset[nl][um] + classOf(mask, upper) * (2 * (nl + popcount(um)) + 1);
}

// --- table file ---------------------------------------------------------------

const TABLE_NAME = 'maxi-ev-v1.f32';
const START_EV = 496.6332;

/* Kept out of the repository on purpose: it is 2.7 GB, and checkouts often live
   in synchronised folders. Override with YATZY_TABLES. */
function defaultTablePath() {
    const dir = process.env.YATZY_TABLES
        || path.join(process.env.LOCALAPPDATA || process.env.XDG_DATA_HOME || path.join(os.homedir(), '.local', 'share'), 'yatzy-tables');
    return path.join(dir, TABLE_NAME);
}

class EvTable {
    constructor(file) {
        this.file = file;
        this.fd = fs.openSync(file, 'r');
        this.rows = new Map();
        const start = fs.fstatSync(this.fd).size === TOTAL_STATES * 4 ? this.row(0, 0)[0] : NaN;
        if (!(Math.abs(start - START_EV) < 0.01)) {
            this.close();
            throw new Error(`${file} is not a complete Maxi Yatzy table; rebuild it with "npm run build:tables".`);
        }
    }

    /* Null when no table has been built; throws if one is there but unusable. */
    static open(file = defaultTablePath()) {
        return fs.existsSync(file) ? new EvTable(file) : null;
    }

    close() { if (this.fd !== null) fs.closeSync(this.fd); this.fd = null; }

    /* Expected points still to come, indexed by banked rolls. */
    row(mask, upper) {
        const n = 2 * popcount(mask) + 1;
        if (mask === FULL_MASK) return new Float32Array(n);
        const at = rowIndex(mask, upper);
        let row = this.rows.get(at);
        if (!row) {
            row = new Float32Array(n);
            const got = fs.readSync(this.fd, new Uint8Array(row.buffer), 0, n * 4, at * 4);
            if (got !== n * 4) throw new Error(`Short read from ${this.file}`);
            if (this.rows.size >= 20000) this.rows.clear();
            this.rows.set(at, row);
        }
        return row;
    }
}

// --- one turn, solved exactly --------------------------------------------------

/* Works for any utility: `leaf[k][outcome]` is what it is worth to end the turn
   with that outcome and `k` rolls banked. */
class Turn {
    constructor(mask, kMax, leaf) {
        const open = [];
        for (let c = 0; c < N_CELLS; c++) if (!(mask >> c & 1)) open.push(c);
        this.leaf = leaf;
        this.kMax = kMax;
        this.levels = [];
        const best = new Float64Array(N_NODES);
        let prev = null;
        for (let k = 0; k <= kMax; k++) {
            const w = new Float64Array(N_NODES), cell = new Uint8Array(N_ROLLS), hold = new Float64Array(N_ROLLS).fill(-Infinity), stop = new Float64Array(N_ROLLS);
            if (prev) {
                bestKeeps(prev, best);
                for (let r = 0; r < N_ROLLS; r++) hold[r] = best[ROLL0 + r];
            }
            const lk = leaf[k];
            for (let r = 0; r < N_ROLLS; r++) {
                let top = -Infinity, at = open[0];
                for (let i = 0; i < open.length; i++) {
                    const v = lk[rollOutcome[r * N_CELLS + open[i]]];
                    if (v > top) { top = v; at = open[i]; }
                }
                stop[r] = top;
                cell[r] = at;
                w[ROLL0 + r] = hold[r] > top ? hold[r] : top;
            }
            averageKeeps(w);
            this.levels.push({ w, cell, hold, stop });
            prev = w;
        }
        this.value = prev[0];                // before the first roll of the turn
    }

    decide(rollId, k) {
        const { cell, hold, stop } = this.levels[k];
        if (stop[rollId] >= hold[rollId]) return { type: 'score', cell: cell[rollId], value: stop[rollId] };
        return { type: 'hold', node: this.bestKeep(rollId, k), value: hold[rollId] };
    }

    bestKeep(rollId, k) {
        const w = this.levels[k - 1].w, target = this.levels[k].hold[rollId];
        const stack = [ROLL0 + rollId], seen = new Set(stack);
        let top = -1;
        while (stack.length) {
            const i = stack.pop();
            // Prefer keeping more dice among exact ties, so a pointless reroll is never shown.
            if (i < ROLL0 && w[i] === target && i > top) top = i;
            for (let s = downStart[i]; s < downStart[i + 1]; s++) if (!seen.has(down[s])) { seen.add(down[s]); stack.push(down[s]); }
        }
        return top;
    }

    /* Probability of every outcome when the turn is played by this solution. */
    outcomeProbabilities() {
        const out = Array.from({ length: this.kMax + 1 }, () => new Float64Array(N_OUTCOMES));
        let flow = new Float64Array(N_NODES);
        flow[0] = 1;
        for (let k = this.kMax; k >= 0; k--) {
            const { cell, hold, stop } = this.levels[k], next = new Float64Array(N_NODES);
            for (let i = 0; i < ROLL0; i++) {
                if (!flow[i]) continue;
                const p = flow[i] / 6;
                for (let f = 0; f < 6; f++) flow[up[i * 6 + f]] += p;
            }
            for (let r = 0; r < N_ROLLS; r++) {
                const p = flow[ROLL0 + r];
                if (!p) continue;
                if (stop[r] >= hold[r]) out[k][rollOutcome[r * N_CELLS + cell[r]]] += p;
                else next[this.bestKeep(r, k)] += p;
            }
            flow = next;
        }
        return out;
    }
}

/* Fill nodes below the rolls with the mean over the next die. Relies on every
   node having a higher index than the nodes beneath it. */
function averageKeeps(w) {
    for (let i = ROLL0 - 1, u = i * 6; i >= 0; i--, u -= 6)
        w[i] = (w[up[u]] + w[up[u + 1]] + w[up[u + 2]] + w[up[u + 3]] + w[up[u + 4]] + w[up[u + 5]]) / 6;
}

/* best[node] = value of the best keep contained in that node. */
function bestKeeps(w, best) {
    for (let i = 0; i < N_NODES; i++) {
        let v = i < ROLL0 ? w[i] : -Infinity;
        for (let s = downStart[i], e = downStart[i + 1]; s < e; s++) { const x = best[down[s]]; if (x > v) v = x; }
        best[i] = v;
    }
}

/* Points a turn outcome pays immediately (including the upper bonus if it is
   crossed), and the sheet it leads to. */
function applyOutcome(mask, upper, o) {
    const c = outcomeCell[o], pts = outcomePoints[o];
    const sum = c < N_UPPER ? upper + pts : upper;
    return {
        mask: mask | 1 << c,
        upper: clampUpper(sum),
        points: pts + (c < N_UPPER && upper < TARGET && sum >= TARGET ? BONUS : 0),
    };
}

/* The Max-EV turn: every leaf is points now plus the value of what remains.
   `values.row(mask, upper)` is an EvTable, or anything else shaped like one. */
function evTurn(values, mask, upper, kMax) {
    const leaf = Array.from({ length: kMax + 1 }, () => new Float64Array(N_OUTCOMES).fill(-Infinity));
    for (let o = 0; o < N_OUTCOMES; o++) {
        if (mask >> outcomeCell[o] & 1) continue;
        const to = applyOutcome(mask, upper, o), row = values.row(to.mask, to.upper);
        for (let k = 0; k <= kMax; k++) leaf[k][o] = to.points + row[k];
    }
    return new Turn(mask, kMax, leaf);
}

/* Which physical dice to keep for a lattice node. */
function diceToKeep(dice, node) {
    const need = [...nodeCounts[node]];
    return dice.map(d => need[d - 1] > 0 && need[d - 1]-- > 0);
}

/* The decision of a solved turn, in the form the server plays. */
function toMove(turn, dice, rollsLeft, mode) {
    const d = turn.decide(rules.rollId(dice), rollsLeft);
    return d.type === 'score'
        ? { type: 'score', cell: d.cell, value: d.value, mode }
        : { type: 'hold', held: diceToKeep(dice, d.node), value: d.value, mode };
}

module.exports = {
    rules, N_CELLS, N_ROLLS, N_NODES, ROLL0, N_OUTCOMES, N_UPPER, N_LOWER, FULL_MASK, TARGET, BONUS, REROLLS, TOTAL_STATES, START_EV,
    nodeCounts, up, down, downStart, outcomeCell, outcomePoints, rollOutcome, maxPoints,
    popcount, clampUpper, classOf, classUpper, innerOffset, blockOffset, blockSize, rowIndex,
    averageKeeps, bestKeeps, applyOutcome, evTurn, toMove, diceToKeep, Turn, EvTable, defaultTablePath,
};
