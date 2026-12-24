'use strict';

/* Plays the shipped bots against each other and reports win rates.

       node tools/benchmark_bots.js <bot> <opponents> [--players 2] [--games 400] [--threads N] [--seed 1]
       node tools/benchmark_bots.js maxwin ev --players 5 --games 1000

   Bots: maxwin, ev, carolina_v2, turid, carolina. The first bot takes one seat
   (rotating) and the second bot takes all the others. Uses the real game rules in
   server/game.js. Win rates in this game are noisy: 400 two-player games only pin
   one down to about +-5%, and the margins worth measuring are smaller than that. */

const os = require('node:os');
const { Worker, isMainThread, parentPort, workerData } = require('node:worker_threads');
const { createRoom, act } = require('../server/game.js');

const BOTS = {
    maxwin: table => new (require('../server/maxwin_bot.js').MaxWinBot)({ table }),
    ev: table => new (require('../server/ev_bot.js').EvSolverBot)({ table, solverHost: null }),
    carolina_v2: () => new (require('../server/carolina_v2_bot.js').CarolinaV2Bot)(),
    turid: () => new (require('../server/turid_bot.js').TuridBot)(),
    carolina: () => new (require('../server/bot.js').MaxiWinBot)(),
};

/* mulberry32; one stream per game, so a seed reproduces a run whatever the thread count. */
function dice(seed) {
    return () => {
        seed = seed + 0x6D2B79F5 | 0;
        let t = Math.imul(seed ^ seed >>> 15, 1 | seed);
        t = t + Math.imul(t ^ t >>> 7, 61 | t) ^ t;
        return 1 + Math.floor(6 * ((t ^ t >>> 14) >>> 0) / 4294967296);
    };
}

async function playGame(seats, die) {
    const room = createRoom('maxi', 'Benchmark', seats.length, seats.length - 1, 'ev');
    const go = action => act(room, room.turn, { ...action, revision: room.revision }, die);
    while (room.phase === 'playing') {
        const seat = room.turn;
        go({ type: 'roll' });
        const plan = seats[seat].planTurn(room, seat);
        for (;;) {
            const move = await plan.decide(room.dice, room.rolls);
            if (move.type === 'score') { go({ type: 'score', cell: move.cell }); break; }
            move.held.forEach((h, d) => { if (room.held[d] !== h) go({ type: 'hold', die: d }); });
            go({ type: 'roll' });
        }
    }
    return room.players.map(p => p.score + p.bonus);
}

async function runWorker() {
    const { hero, others, players, games, seed, next } = workerData;
    const table = require('../server/maxi_exact.js').EvTable.open();
    const heroBot = BOTS[hero](table), otherBot = BOTS[others](table), counter = new Int32Array(next);
    for (let g; (g = Atomics.add(counter, 0, 1)) < games;) {
        const at = g % players;
        const totals = await playGame(Array.from({ length: players }, (_, i) => i === at ? heroBot : otherBot), dice(Math.imul(seed, 1000003) + g));
        const best = Math.max(...totals);
        parentPort.postMessage({
            win: totals[at] === best ? 1 / totals.filter(t => t === best).length : 0,
            hero: totals[at], others: (totals.reduce((a, b) => a + b, 0) - totals[at]) / (players - 1),
        });
    }
}

async function main() {
    const [hero, others] = process.argv.slice(2), option = (name, value) => { const i = process.argv.indexOf(`--${name}`); return i > 0 ? Number(process.argv[i + 1]) : value; };
    const players = option('players', 2), games = option('games', 400), seed = option('seed', 1), threads = option('threads', Math.max(1, os.availableParallelism() - 4));
    if (!BOTS[hero] || !BOTS[others] || !(players >= 2 && players <= 5) || !(games >= 1) || !(threads >= 1)) {
        console.error(`Usage: node tools/benchmark_bots.js <bot> <opponents> [--players 2-5] [--games N] [--threads N] [--seed N]\nBots: ${Object.keys(BOTS).join(', ')}`);
        process.exit(1);
    }
    const table = require('../server/maxi_exact.js').EvTable.open();
    if (!table) console.log('No exact table on this machine: ev and maxwin play from estimates. Run "npm run build:tables" first for real figures.');
    table?.close();
    try { os.setPriority(os.constants.priority.PRIORITY_BELOW_NORMAL); } catch { /* best effort */ }
    const next = new SharedArrayBuffer(4), results = [], started = Date.now();
    await Promise.all(Array.from({ length: Math.min(threads, games) }, () => new Promise((resolve, reject) => {
        const w = new Worker(__filename, { workerData: { hero, others, players, games, seed, next } });
        w.on('message', r => results.push(r));
        w.on('error', reject);
        w.on('exit', resolve);
    })));
    const mean = key => results.reduce((s, r) => s + r[key], 0) / results.length, win = mean('win');
    const error = 1.96 * Math.sqrt(results.reduce((s, r) => s + (r.win - win) ** 2, 0) / results.length / results.length);
    console.log(`${players}P  ${hero} vs ${others}: wins ${(100 * win).toFixed(1)}% +-${(100 * error).toFixed(1)} (fair share ${(100 / players).toFixed(1)}%), mean score ${mean('hero').toFixed(0)} vs ${mean('others').toFixed(0)}, ${results.length} games in ${Math.round((Date.now() - started) / 1000)} s`);
}

if (isMainThread) main().catch(err => { console.error(err); process.exitCode = 1; });
else runWorker();
