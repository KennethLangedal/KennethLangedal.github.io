'use strict';

/* Max-EV robot: always makes the move with the highest expected final score.

   Values come from the first source that can answer:
     1. the local exact table (npm run build:tables),
     2. the exact solver service that "Play vs robot" and the analysis use,
     3. as a last resort, the shape network's estimate of the mean.
   The first two are the same solved game and give the same moves. The third is
   not exact, so it is reported in the decision's `mode` and logged once. */

const { rules } = require('./game.js');
const X = require('./maxi_exact.js');

const DEFAULT_SOLVER_HOST = 'https://89.167.37.171';
const MAX_CACHE_ENTRIES = 50000;
const REQUEST_TIMEOUT_MS = 2500;
const ATTEMPTS = 2;

class EvSolverBot {
    /* `fallbackValues()` returns approximate values shaped like an EvTable. */
    constructor({ table = null, solverHost = DEFAULT_SOLVER_HOST, fallbackValues = null } = {}) {
        this.table = table;
        this.solverHost = solverHost;
        this.fallbackValues = fallbackValues;
        this.cache = new Map();
        this.warned = false;
    }

    get mode() {
        return this.table ? 'exact-ev-table' : (this.solverHost ? 'exact-ev-solver' : 'approximate-ev');
    }

    async fetchEV(variant, pos) {
        if (!this.solverHost) return null;
        const key = `${variant}|${pos.mask}|${pos.bonus}|${pos.rolls}|${pos.id}|${pos.joker}`;
        if (this.cache.has(key)) return this.cache.get(key);
        const joker = pos.joker ? '&joker=1' : '';
        const url = `${this.solverHost}/${variant}/?table=${pos.mask}&bonus=${pos.bonus}&rolls=${pos.rolls}&id=${pos.id}${joker}`;
        for (let attempt = 0; attempt < ATTEMPTS; attempt++) {
            try {
                const res = await fetch(url, { signal: AbortSignal.timeout(REQUEST_TIMEOUT_MS) });
                if (!res.ok) continue;
                const data = new Float64Array(await res.arrayBuffer());
                if (this.cache.size >= MAX_CACHE_ENTRIES) this.cache.clear();
                this.cache.set(key, data);
                return data;
            } catch { /* unreachable or too slow: try again, then give up */ }
        }
        return null;
    }

    planTurn(room, seatIndex) {
        const r = rules.get(room.variant), p = room.players[seatIndex];
        const mask = p.mask, upper = Math.min(p.upper, r.bonusTarget);
        const solved = (values, mode) => {
            const turn = X.evTurn(values, mask, upper, room.rolls - (room.rolled ? 0 : 1));
            return (dice, rollsLeft) => X.toMove(turn, dice, rollsLeft, mode);
        };
        if (room.variant === 'maxi' && this.table) return { mode: this.mode, decide: solved(this.table, this.mode) };

        let approximate = null;
        return {
            mode: this.mode,
            decide: async (dice, rollsLeft) => {
                const id = r.rollId(dice), placement = r.placements(id, mask, p.alikeScored);
                const pos = { mask, bonus: upper, rolls: rollsLeft, id, joker: (r.jokerRule && p.alikeScored) ? 1 : 0 };
                const data = await this.fetchEV(room.variant, pos);
                if (data && data.length >= r.nCells + (1 << r.dice)) return bestOf(data, placement.legal, dice, rollsLeft, r);

                if (!this.warned) {
                    this.warned = true;
                    console.warn('EV Robot: exact values are unavailable, so it is playing from estimates. Run "npm run build:tables" to make it exact offline.');
                }
                if (room.variant === 'maxi' && this.fallbackValues) {
                    approximate ??= solved(this.fallbackValues(), 'approximate-ev');
                    return approximate(dice, rollsLeft);
                }
                let cell = -1;
                for (let i = 0; i < r.nCells; i++)
                    if ((placement.legal >> i & 1) && (cell < 0 || placement.scores[i] > placement.scores[cell])) cell = i;
                return { type: 'score', cell, value: placement.scores[cell], mode: 'greedy-fallback' };
            },
        };
    }
}

/* The solver replies with one value per category, then one per subset of the
   dice sorted by face. */
function bestOf(data, legal, dice, rollsLeft, r) {
    const mode = 'exact-ev-solver';
    let choice = -1;
    for (let i = 0; i < r.nCells; i++) if ((legal >> i & 1) && (choice < 0 || data[i] > data[choice])) choice = i;
    // Keeping every die is not a roll, so the full subset is left out.
    if (rollsLeft > 0) for (let m = 0; m < (1 << r.dice) - 1; m++) if (data[r.nCells + m] > data[choice]) choice = r.nCells + m;
    if (choice < r.nCells) return { type: 'score', cell: choice, value: data[choice], mode };
    const held = new Array(r.dice).fill(false);
    dice.map((_, i) => i).sort((a, b) => dice[a] - dice[b]).forEach((d, i) => { held[d] = Boolean((choice - r.nCells) >> i & 1); });
    return { type: 'hold', held, value: data[choice], mode };
}

module.exports = { EvSolverBot, DEFAULT_SOLVER_HOST };
