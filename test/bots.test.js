'use strict';
const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const http = require('node:http');
const os = require('node:os');
const path = require('node:path');
const X = require('../server/maxi_exact.js');
const { createKernel, LANES, STRIDE } = require('../server/turn_kernel.js');
const { MaxWinBot, MaxWinEngine, remainingPmf } = require('../server/maxwin_bot.js');
const { ShapeNet, NetValues } = require('../server/maxi_shape.js');
const { EvSolverBot } = require('../server/ev_bot.js');
const { createRoom, act } = require('../server/game.js');
const { createServer } = require('../server/index.js');

const { FULL_MASK } = X;
const without = (...cells) => cells.reduce((m, c) => m & ~(1 << c), FULL_MASK);
const [ONES, FIVES, SIXES, LARGE_STRAIGHT, FULL_STRAIGHT, CASTLE, CHANCE, MAXI] = [0, 4, 5, 13, 14, 16, 18, 19];
const close = (a, b, eps, msg) => assert.ok(Math.abs(a - b) <= eps, `${msg ?? 'value'}: ${a} vs ${b}`);
const random = seed => () => (seed = (seed * 1103515245 + 12345) & 0x7fffffff) / 0x80000000;

/* Exact values by plain recursion, for sheets that are nearly full. */
class Solved {
    constructor() { this.rows = new Map(); }
    row(mask, upper) {
        const n = 2 * X.popcount(mask) + 1, key = `${mask}|${X.classOf(mask, upper)}`;
        if (mask === FULL_MASK) return new Float64Array(n);
        if (!this.rows.has(key)) this.rows.set(key, Float64Array.from({ length: Math.min(n, 9) }, (_, e) => X.evTurn(this, mask, upper, 2 + e).value));
        return this.rows.get(key);
    }
}
const solved = new Solved();
const net = new ShapeNet();
const seat = (mask, total, extra = 0, upper = 84) => ({ mask, upper, extra, total });
const player = (mask, score, extra = 0) => ({ mask, upper: 84, score, bonus: 100, extra });

test('exact turn values match closed-form answers', () => {
    const dead = 0;  // upper sum from which the bonus is out of reach
    for (const extra of [0, 1, 5]) {
        // Ones: every die independently gets 3 + extra chances to show a one.
        close(solved.row(without(ONES), dead)[extra], 6 * (1 - (5 / 6) ** (3 + extra)), 1e-9, 'ones');
        // Chance: every die is its own optimal-stopping problem.
        let die = 3.5;
        for (let i = 1; i < 3 + extra; i++) die = [1, 2, 3, 4, 5, 6].reduce((s, f) => s + Math.max(f, die), 0) / 6;
        close(solved.row(without(CHANCE), 84)[extra], 6 * die, 1e-9, 'chance');
    }
    const probabilities = X.evTurn(solved, without(CHANCE, MAXI), 84, 3).outcomeProbabilities();
    close(probabilities.reduce((s, p) => s + p.reduce((a, b) => a + b, 0), 0), 1, 1e-12, 'probabilities sum to one');
});

test('state index is a gap-free numbering of the published state count', () => {
    assert.equal(X.TOTAL_STATES, 713572352);
    let at = 0;
    for (const L of [0, 1, 2, 3, 4096, 16382, 16383]) {
        at = X.blockOffset[L];
        for (let um = 0; um < 64; um++) for (const u of X.classUpper[um]) {
            assert.equal(X.rowIndex(L << 6 | um, u), at);
            at += 2 * X.popcount(L << 6 | um) + 1;
        }
        assert.equal(at, X.blockOffset[L + 1]);
    }
    assert.equal(at, X.TOTAL_STATES);
});

test('SIMD kernel agrees with the plain turn solver for arbitrary utilities', () => {
    const kernel = createKernel(), rnd = random(7);
    for (const mask of [0, without(CASTLE), without(ONES, SIXES, CHANCE, MAXI), 0b1010101]) {
        const kMax = 6, lanes = Array.from({ length: LANES }, () => Array.from({ length: kMax + 1 }, () => Float64Array.from({ length: X.N_OUTCOMES }, () => 400 * rnd())));
        lanes.forEach((leaf, lane) => leaf.forEach((values, k) => values.forEach((v, o) => { kernel.leaf[k * STRIDE + o * LANES + lane] = v; })));
        kernel.solve(mask, kMax);
        lanes.forEach((leaf, lane) => close(kernel.start[kMax * LANES + lane], new X.Turn(mask, kMax, leaf).value, 2e-4, `mask ${mask}`));
    }
});

test('Max-Win endgame search equals brute force over every remaining roll', () => {
    const engine = new MaxWinEngine(solved, net);
    const me = seat(without(CASTLE, CHANCE), 400, 1);
    for (const opponents of [[seat(FULL_MASK, 440)], [seat(FULL_MASK, 440), seat(FULL_MASK, 440)], [seat(without(MAXI), 400), seat(FULL_MASK, 431)]]) {
        const equity = engine.equity(opponents);
        const best = (mask, total, kMax) => {
            const leaf = Array.from({ length: kMax + 1 }, () => new Float64Array(X.N_OUTCOMES).fill(-Infinity));
            const memo = new Map();
            for (let k = 0; k <= kMax; k++) for (let o = 0; o < X.N_OUTCOMES; o++) {
                if (mask >> X.outcomeCell[o] & 1) continue;
                const to = X.applyOutcome(mask, 84, o), sum = total + to.points, key = `${to.mask}|${sum}|${k}`;
                if (!memo.has(key)) memo.set(key, to.mask === FULL_MASK ? equity[sum] : best(to.mask, sum, 2 + k).value);
                leaf[k][o] = memo.get(key);
            }
            return new X.Turn(mask, kMax, leaf);
        };
        close(engine.turn(me, opponents).value, best(me.mask, me.total, 3).value, 1e-5, 'win probability');
    }
});

test('ties are shared and finished opponents are compared to the point', () => {
    const engine = new MaxWinEngine(solved, net);
    const one = engine.equity([seat(FULL_MASK, 473)]), two = engine.equity([seat(FULL_MASK, 473), seat(FULL_MASK, 473)]);
    assert.deepEqual([one[472], one[473], one[474]], [0, 0.5, 1]);
    close(two[473], 1 / 3, 1e-12);
});

test('Max-Win takes a certain win where Max-EV gambles, and gambles when it must', () => {
    const bot = new MaxWinBot({ table: solved, net }), mask = without(CHANCE, MAXI), dice = [6, 6, 6, 6, 6, 5];
    const room = theirs => ({ variant: 'maxi', rolls: 1, rolled: true, players: [player(mask, 400), player(FULL_MASK, theirs)] });
    const chase = [true, true, true, true, true, false];
    // For points, rerolling the five is right: one time in six it is a Maxi Yatzy.
    assert.deepEqual(X.toMove(X.evTurn(solved, mask, 84, 1), dice, 1).held, chase);
    // 34 behind: the 35 on the table wins outright, a bad reroll might not.
    const ahead = bot.planTurn(room(434), 0).decide(dice, 1);
    assert.deepEqual([ahead.type, ahead.cell], ['score', CHANCE]);
    close(ahead.value, 1, 1e-5, 'certain win');
    // 70 behind: nothing but a Maxi Yatzy can win.
    const behind = bot.planTurn(room(470), 0).decide(dice, 1);
    assert.deepEqual(behind.held, chase);
    assert.ok(behind.value > 1 / 6 && behind.value < 0.25, `win probability ${behind.value}`);
    // Hopeless or already won: play on for points instead of throwing them away.
    const forPoints = X.toMove(X.evTurn(solved, mask, 84, 1), [6, 6, 5, 5, 4, 4], 1);
    for (const theirs of [900, 100]) {
        const decided = bot.planTurn(room(theirs), 0).decide([6, 6, 5, 5, 4, 4], 1);
        assert.deepEqual([decided.type, decided.cell, decided.held], [forPoints.type, forPoints.cell, forPoints.held]);
    }
});

test('remaining-score distributions average to the exact expected value', () => {
    for (const mask of [without(CASTLE, CHANCE), without(FIVES, MAXI), without(LARGE_STRAIGHT, FULL_STRAIGHT)]) {
        const pmf = remainingPmf(solved, mask, 84, 2);
        close(pmf.reduce((s, p) => s + p, 0), 1, 1e-9);
        close(pmf.reduce((s, p, t) => s + p * t, 0), solved.row(mask, 84)[2], 1e-9);
    }
});

test('EV Robot uses the local table without touching the network', async () => {
    const bot = new EvSolverBot({ table: solved, solverHost: 'http://127.0.0.1:1' });
    bot.fetchEV = () => assert.fail('must not call the solver');
    const mask = without(CASTLE, CHANCE);
    const room = { variant: 'maxi', rolls: 2, rolled: true, players: [player(mask, 300)] };
    const move = await bot.planTurn(room, 0).decide([6, 6, 6, 5, 5, 1], 2);
    assert.equal(move.mode, 'exact-ev-table');
    assert.deepEqual(move.held, [true, true, true, true, true, false]);
});

test('EV Robot plays the solver service exactly, retries once, and reports estimates honestly', async t => {
    const mask = without(CASTLE, CHANCE), dice = [6, 6, 6, 5, 5, 1];
    const room = { variant: 'maxi', rolls: 2, rolled: true, players: [player(mask, 300)] };
    let calls = 0;
    const service = http.createServer((req, res) => {
        if (++calls === 1) { res.writeHead(503); return res.end(); }
        const q = new URL(req.url, 'http://x').searchParams, k = Number(q.get('rolls')), id = Number(q.get('id'));
        const turn = X.evTurn(solved, Number(q.get('table')), Number(q.get('bonus')), k), reply = new Float64Array(84).fill(-Infinity);
        for (let c = 0; c < 20; c++) reply[c] = turn.leaf[k][X.rollOutcome[id * 20 + c]];
        const sorted = X.rules.counts[id].flatMap((n, f) => Array(n).fill(f));
        for (let m = 0; m < 63; m++) {
            const kept = [0, 0, 0, 0, 0, 0];
            sorted.forEach((f, i) => { if (m >> i & 1) kept[f]++; });
            reply[20 + m] = turn.levels[k - 1].w[X.nodeCounts.findIndex(c => c.join() === kept.join())];
        }
        res.end(Buffer.from(reply.buffer));
    });
    await new Promise(resolve => service.listen(0, '127.0.0.1', resolve));
    t.after(() => { service.closeAllConnections(); service.close(); });
    const online = await new EvSolverBot({ solverHost: `http://127.0.0.1:${service.address().port}` }).planTurn(room, 0).decide(dice, 2);
    assert.equal(calls, 2);
    assert.equal(online.mode, 'exact-ev-solver');
    assert.deepEqual(online.held, [true, true, true, true, true, false]);

    const warnings = t.mock.method(console, 'warn', () => {});
    const offline = new EvSolverBot({ solverHost: null, fallbackValues: () => new NetValues(net) });
    assert.equal(offline.mode, 'approximate-ev');
    for (let i = 0; i < 2; i++) assert.equal((await offline.planTurn(room, 0).decide(dice, 2)).mode, 'approximate-ev');
    assert.equal(warnings.mock.callCount(), 1);
});

test('incomplete table files are rejected', t => {
    const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'yatzy-table-'));
    t.after(() => fs.rmSync(dir, { recursive: true, force: true }));
    const file = path.join(dir, 'maxi.f32');
    assert.equal(X.EvTable.open(file), null);
    fs.writeFileSync(file, Buffer.alloc(64));
    assert.throws(() => X.EvTable.open(file), /not a complete Maxi Yatzy table/);
});

test('TURID da DESTROYER plays a legal full game without a table', () => {
    const bot = new MaxWinBot({ net });
    assert.equal(bot.mode, 'max-win-approximate');
    assert.deepEqual(createRoom('maxi', 'Human', 3, 2, 'maxwin').players.slice(1).map(p => [p.name, p.botModel]), [['TURID da DESTROYER 1', 'maxwin'], ['TURID da DESTROYER 2', 'maxwin']]);
    const room = createRoom('maxi', 'Human', 2, 1, 'maxwin');
    const rnd = random(11), die = () => 1 + Math.floor(6 * rnd()), go = action => act(room, room.turn, { ...action, revision: room.revision }, die);
    while (room.phase === 'playing') {
        const who = room.turn;
        go({ type: 'roll' });
        if (who === 0) { go({ type: 'score', cell: room.players[0].cells.indexOf(null) }); continue; }
        const plan = bot.planTurn(room, who);
        for (;;) {
            const move = plan.decide(room.dice, room.rolls);
            assert.ok(move.value >= 0 && move.value <= 1 + 1e-6);
            if (move.type === 'score') { go({ type: 'score', cell: move.cell }); break; }
            move.held.forEach((h, d) => { if (room.held[d] !== h) go({ type: 'hold', die: d }); });
            go({ type: 'roll' });
        }
    }
    const { score, bonus } = room.players[1];
    assert.ok(score + bonus > 250, `implausible score ${score + bonus}`);
});

test('the server gives every robot seat to its own strategy', async t => {
    const calls = [], spy = name => ({ planTurn: () => ({ decide: () => { calls.push(name); return { type: 'score', cell: calls.length - 1 }; } }) });
    const server = createServer({
        highscoresPath: null, botDelayMs: 0, evTable: null,
        maxWinBot: spy('maxwin'), evBot: spy('ev'), turidBot: spy('turid'), carolinaV2Bot: spy('carolina_v2'), bot: spy('carolina'),
    });
    await new Promise(resolve => server.listen(0, '127.0.0.1', resolve));
    t.after(() => { server.closeAllConnections(); server.close(); });
    const base = `http://127.0.0.1:${server.address().port}`;
    for (const botModel of ['maxwin', 'ev', 'turid', 'carolina_v2', 'carolina']) {
        calls.length = 0;
        const post = (url, body, token) => fetch(base + url, { method: 'POST', headers: { 'Content-Type': 'application/json', ...(token && { Authorization: `Bearer ${token}` }) }, body: JSON.stringify(body) });
        const created = await post('/api/rooms', { name: 'Tester', variant: 'maxi', playerCount: 2, botCount: 1, botModel });
        assert.equal(created.status, 201, botModel);
        const { id, token } = await created.json(), url = `/api/rooms/${id}`;
        const read = async () => (await fetch(base + url, { headers: { Authorization: `Bearer ${token}` } })).json();
        await post(`${url}/action`, { type: 'roll', revision: (await read()).revision }, token);
        await post(`${url}/action`, { type: 'score', cell: 0, revision: (await read()).revision }, token);
        for (let i = 0; i < 100 && (await read()).turn !== 0; i++) await new Promise(resolve => setTimeout(resolve, 10));
        assert.deepEqual(calls, [botModel]);
    }
});

test('built table is the solved game', { skip: !fs.existsSync(X.defaultTablePath()) && 'run "npm run build:tables" to include this' }, () => {
    const table = X.EvTable.open(), rnd = random(3);
    try {
        close(X.evTurn(table, 0, 0, 2).value, 496.63326, 1e-3, 'optimal expected score');
        // Bellman equation on random sheets: one exact turn on top of the table gives the table.
        for (let i = 0; i < 40; i++) {
            const mask = Math.floor(rnd() * FULL_MASK), sums = X.classUpper[mask & 63], upper = sums[Math.floor(rnd() * sums.length)];
            const e = Math.floor(rnd() * Math.min(10, 2 * X.popcount(mask) + 1));
            close(X.evTurn(table, mask, upper, 2 + e).value, table.row(mask, upper)[e], 5e-4, `mask ${mask}`);
        }
    } finally { table.close(); }
});
