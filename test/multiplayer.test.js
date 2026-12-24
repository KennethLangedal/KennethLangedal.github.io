'use strict';
const { test } = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const os = require('node:os');
const path = require('node:path');
const { createRoom, joinRoom, act, snapshot, rules } = require('../server/game.js');
const { createHighscoreStore, LIMIT } = require('../server/highscores.js');
const { createServer } = require('../server/index.js');
const start = (variant = 'yatzy', playerCount = 2) => {
    const room = createRoom(variant, 'Alice', playerCount);
    for (let i = 1; i < playerCount; i++) joinRoom(room, 'Player ' + (i + 1));
    return room;
};
const move = (room, type, extra = {}, die = () => 6) => act(room, room.turn, { type, revision: room.revision, ...extra }, die);
function eventReader(response) {
    const reader = response.body.getReader(), decoder = new TextDecoder();
    let buffer = '';
    return async () => {
        while (!buffer.includes('\n\n')) {
            const { value, done } = await reader.read();
            assert.ok(!done);
            buffer += decoder.decode(value, { stream: true });
        }
        const end = buffer.indexOf('\n\n'), event = buffer.slice(0, end);
        buffer = buffer.slice(end + 2);
        return JSON.parse(event.slice(6));
    };
}

test('turns, stale requests, held dice and roll limit are enforced', () => {
    const room = start();
    assert.throws(() => act(room, 1, { type: 'roll', revision: room.revision }), /turn/);
    assert.throws(() => move(room, 'score', { cell: 0 }), /Roll before/);
    assert.throws(() => move(room, 'hold', { die: 0 }), /Roll first/);
    move(room, 'roll'); move(room, 'hold', { die: 0 }); move(room, 'roll', {}, () => 1);
    assert.deepEqual(room.dice, [6, 1, 1, 1, 1]);
    assert.throws(() => act(room, 0, { type: 'roll', revision: 0 }), /changed/);
    move(room, 'roll', {}, () => 1); assert.throws(() => move(room, 'roll'), /No rolls/);
    move(room, 'score', { cell: 0 }); assert.equal(room.turn, 1); assert.equal(room.rolls, 3);
    assert.equal(room.players[0].cells[0], 4); assert.equal(room.rolled, false);
    assert.ok(room.held.every(v => !v));
    assert.equal(room.log.length, 3);
    assert.equal(room.log[0].who, 0);
    assert.equal(room.log[2].choice, 0);
});

test('completed games, ties, and clean rematches for every variant and room size', () => {
    for (const variant of ['yatzy', 'maxi', 'yahtzee']) for (const playerCount of [2, 3, 4, 5]) {
        const room = start(variant, playerCount), r = rules.get(variant);
        for (let cell = 0; cell < r.nCells; cell++) for (let player = 0; player < playerCount; player++) {
            assert.equal(room.turn, player);
            move(room, 'roll', {}, () => cell < 6 ? cell + 1 : 6);
            if (cell > 0) assert.throws(() => move(room, 'score', { cell: 0 }), /available/);
            move(room, 'score', { cell });
        }
        assert.equal(room.phase, 'finished');
        for (const p of room.players) {
            assert.equal(p.upper, r.dice * 21); assert.equal(p.bonus, r.bonusPoints);
            assert.equal(p.mask, (1 << r.nCells) - 1);
            assert.equal(p.score, p.cells.reduce((a, b) => a + b, 0));
        }
        assert.equal(room.players[0].score, room.players[1].score);
        assert.throws(() => move(room, 'roll'), /not in progress/);

        const players = room.players.map(({ name, token }) => ({ name, token }));
        const finishedRevision = room.revision;
        assert.throws(() => act(room, playerCount - 1, { type: 'replay', revision: finishedRevision }), /room creator/);
        act(room, 0, { type: 'replay', revision: finishedRevision });
        assert.equal(room.phase, 'playing');
        assert.equal(room.round, 2);
        assert.equal(room.revision, finishedRevision + 1);
        assert.equal(room.variant, variant);
        assert.equal(room.playerCount, playerCount);
        assert.equal(room.turn, 0);
        assert.equal(room.rolls, r.rollsPerTurn);
        assert.deepEqual(room.dice, Array(r.dice).fill(1));
        assert.deepEqual(room.held, Array(r.dice).fill(false));
        assert.equal(room.rolled, false);
        assert.deepEqual(room.log, []);
        assert.deepEqual(room.players, players.map(p => ({
            ...p, cells: Array(r.nCells).fill(null), mask: 0, upper: 0, score: 0, bonus: 0, extra: 0, alikeScored: false
        })));
        assert.throws(() => act(room, 0, { type: 'replay', revision: finishedRevision }), /changed/);
        assert.throws(() => act(room, 0, { type: 'replay', revision: room.revision }), /Finish/);
        move(room, 'roll');
        move(room, 'score', { cell: 0 });
        assert.equal(room.players[0].cells[0], 0);
    }
});

test('Maxi unused rolls carry to the same player on their next turn', () => {
    const room = start('maxi');
    move(room, 'roll'); move(room, 'score', { cell: 0 });
    assert.equal(room.rolls, 3);
    move(room, 'roll'); move(room, 'score', { cell: 0 });
    assert.equal(room.rolls, 5);
});

test('Yahtzee joker forces matching upper box and awards extra bonus', () => {
    const room = start('yahtzee'), r = rules.get('yahtzee');
    for (let player = 0; player < 2; player++) { move(room, 'roll'); move(room, 'score', { cell: r.allAlikeCell }); }
    move(room, 'roll');
    assert.throws(() => move(room, 'score', { cell: 0 }), /available/);
    move(room, 'score', { cell: 5 });
    assert.equal(room.players[0].cells[5], 130); assert.equal(room.players[0].upper, 30);
});

test('room validation, full rooms and public snapshots never expose tokens', () => {
    assert.throws(() => createRoom('unknown', 'Alice'), /variant/);
    assert.throws(() => createRoom('yatzy', ' '), /name/);
    const room = createRoom('yatzy', '<b>Alice</b>');
    assert.throws(() => move(room, 'roll'), /not in progress/);
    joinRoom(room, 'Bob'); assert.throws(() => joinRoom(room, 'Eve'), /full/);
    assert.ok(!JSON.stringify(snapshot(room)).includes(room.players[0].token));
    assert.throws(() => move(room, 'nonsense'), /Unknown action/);
});

test('five-player rooms wait for every seat, reject overflow and validate the player count', () => {
    for (const count of [0, 6, 2.5, '5', null]) assert.throws(() => createRoom('maxi', 'Alice', count), /1–5/);
    assert.equal(createRoom('maxi', 'Alice').playerCount, 2);
    const room = createRoom('maxi', 'Alice', 5);
    for (let i = 1; i < 5; i++) {
        assert.equal(room.phase, 'waiting');
        assert.throws(() => move(room, 'roll'), /not in progress/);
        joinRoom(room, 'Player ' + (i + 1));
    }
    assert.equal(room.phase, 'playing');
    assert.throws(() => joinRoom(room, 'Sixth player'), /full/);
    for (const p of room.players) assert.ok(!JSON.stringify(snapshot(room)).includes(p.token));
});

test('five Maxi players keep their own bank of rolls and wrap back to the first player', () => {
    const room = start('maxi', 5);
    for (let player = 0; player < 5; player++) {
        assert.equal(room.turn, player);
        assert.equal(room.rolls, 3);
        for (let roll = 0; roll < (player % 3) + 1; roll++) move(room, 'roll');
        move(room, 'score', { cell: 0 });
    }
    assert.equal(room.turn, 0);
    for (let player = 0; player < 5; player++) {
        assert.equal(room.turn, player);
        assert.equal(room.rolls, 3 + 2 - player % 3);
        const before = JSON.stringify(snapshot(room));
        assert.throws(() => act(room, (player + 1) % 5, { type: 'roll', revision: room.revision }), /turn/);
        assert.equal(JSON.stringify(snapshot(room)), before);
        move(room, 'roll'); move(room, 'score', { cell: 1 });
    }
    assert.equal(room.turn, 0);
});

test('HTTP room lifecycle, rematch, authentication, SSE sync, reload and public file isolation', { timeout: 10000 }, async t => {
    const server = createServer({ highscoresPath: null });
    await new Promise(resolve => server.listen(0, '127.0.0.1', resolve));
    t.after(() => { server.closeAllConnections(); server.close(); });
    const base = `http://127.0.0.1:${server.address().port}`;
    const post = (url, body, token) => fetch(base + url, { method: 'POST', headers: { 'Content-Type': 'application/json', ...(token ? { Authorization: `Bearer ${token}` } : {}) }, body: JSON.stringify(body) });
    const created = await post('/api/rooms', { name: 'Alice', variant: 'yatzy' });
    assert.equal(created.status, 201);
    const { id, token } = await created.json();
    const endpoint = `/api/rooms/${id}`;
    assert.equal((await post(endpoint + '/action', { type: 'roll' })).status, 401);
    assert.equal((await fetch(base + endpoint + '/events?token=wrong')).status, 401);
    const abort = new AbortController(); t.after(() => abort.abort());
    const events = await fetch(base + endpoint + '/events?token=' + token, { signal: abort.signal });
    assert.equal(events.headers.get('content-type'), 'text/event-stream');
    const nextEvent = eventReader(events);
    const initial = await nextEvent(); assert.equal(initial.you, 0); assert.equal(initial.phase, 'waiting');
    const guest = await (await post(endpoint + '/join', { name: 'Bob' })).json();
    const joined = await nextEvent(); assert.equal(joined.phase, 'playing');
    assert.ok(!JSON.stringify(joined).includes(guest.token));
    const guestEvents = await fetch(base + endpoint + '/events?token=' + guest.token, { signal: abort.signal });
    const nextGuestEvent = eventReader(guestEvents);
    assert.deepEqual(await nextGuestEvent(), { ...joined, you: 1 });
    assert.equal((await post(endpoint + '/join', { name: 'Eve' })).status, 400);
    assert.equal((await post(endpoint + '/action', { type: 'roll', revision: joined.revision }, guest.token)).status, 400);
    assert.equal((await post(endpoint + '/action', { type: 'roll', revision: joined.revision }, token)).status, 200);
    const rolled = await nextEvent(); assert.equal(rolled.rolled, true); assert.equal(rolled.rolls, 2);
    assert.deepEqual(await nextGuestEvent(), { ...rolled, you: 1 });
    assert.equal((await post(endpoint + '/action', { type: 'hold', die: 0, revision: rolled.revision }, token)).status, 200);
    const held = await nextEvent();
    assert.equal(held.held[0], true);
    assert.deepEqual(await nextGuestEvent(), { ...held, you: 1 });
    assert.equal((await post(endpoint + '/action', { type: 'score', cell: 0, revision: held.revision }, token)).status, 200);
    const scored = await nextEvent();
    assert.equal(scored.turn, 1);
    assert.notEqual(scored.players[0].cells[0], null);
    assert.deepEqual(await nextGuestEvent(), { ...scored, you: 1 });
    const restored = await (await fetch(base + endpoint, { headers: { Authorization: `Bearer ${guest.token}` } })).json();
    assert.deepEqual(restored, { ...scored, you: 1 });

    const tokens = [token, guest.token];
    let current = scored;
    while (current.phase === 'playing') {
        const playerToken = tokens[current.turn];
        const cell = current.players[current.turn].cells.indexOf(null);
        assert.equal((await post(endpoint + '/action', { type: 'roll', revision: current.revision }, playerToken)).status, 200);
        const roll = await nextEvent();
        assert.deepEqual(await nextGuestEvent(), { ...roll, you: 1 });
        assert.equal((await post(endpoint + '/action', { type: 'score', cell, revision: roll.revision }, playerToken)).status, 200);
        current = await nextEvent();
        assert.deepEqual(await nextGuestEvent(), { ...current, you: 1 });
    }
    const replay = { type: 'replay', revision: current.revision };
    assert.equal((await post(endpoint + '/action', replay)).status, 401);
    assert.equal((await post(endpoint + '/action', replay, guest.token)).status, 400);
    assert.equal((await post(endpoint + '/action', replay, token)).status, 200);
    const rematch = await nextEvent();
    assert.equal(rematch.phase, 'playing');
    assert.equal(rematch.round, 2);
    assert.deepEqual(await nextGuestEvent(), { ...rematch, you: 1 });
    for (const [you, playerToken] of tokens.entries()) {
        const response = await fetch(base + endpoint, { headers: { Authorization: `Bearer ${playerToken}` } });
        assert.deepEqual(await response.json(), { ...rematch, you });
    }
    assert.equal((await fetch(base + '/multiplayer/')).status, 200);
    assert.equal((await fetch(base + '/multiplayer/analysis.js')).status, 200);
    assert.ok(Array.isArray(restored.log) && restored.log.length > 0);
    for (const file of ['/server/index.js', '/.git/config', '/package.json', '/shared/%2e%2e/server/index.js']) assert.equal((await fetch(base + file)).status, 404);
    assert.equal((await post('/api/rooms', null)).status, 400);
    assert.equal((await post('/api/rooms', { name: 'x'.repeat(5000) })).status, 413);
    abort.abort();
});

test('five authenticated players receive live rolls and scores, restore their seats and rotate turns', { timeout: 10000 }, async t => {
    const server = createServer({ highscoresPath: null });
    await new Promise(resolve => server.listen(0, '127.0.0.1', resolve));
    const abort = new AbortController();
    t.after(() => { abort.abort(); server.closeAllConnections(); server.close(); });
    const base = `http://127.0.0.1:${server.address().port}`;
    const post = (path, body, token) => fetch(base + path, {
        method: 'POST', headers: { 'Content-Type': 'application/json', ...(token ? { Authorization: `Bearer ${token}` } : {}) }, body: JSON.stringify(body)
    });
    assert.equal((await post('/api/rooms', { name: 'Alice', variant: 'maxi', playerCount: 6 })).status, 400);
    const created = await post('/api/rooms', { name: 'Alice', variant: 'maxi', playerCount: 5 });
    assert.equal(created.status, 201);
    const { id, token } = await created.json(), endpoint = '/api/rooms/' + id, tokens = [token];
    const get = token => fetch(base + endpoint, { headers: { Authorization: 'Bearer ' + token } }).then(r => r.json());
    for (let player = 1; player < 5; player++) {
        const waiting = await get(token);
        assert.equal(waiting.phase, 'waiting');
        assert.equal(waiting.players.length, player);
        assert.equal((await post(endpoint + '/action', { type: 'roll', revision: waiting.revision }, token)).status, 400);
        const joined = await post(endpoint + '/join', { name: 'Player ' + (player + 1) });
        assert.equal(joined.status, 200); tokens.push((await joined.json()).token);
    }
    assert.equal((await post(endpoint + '/join', { name: 'Sixth' })).status, 400);
    const readers = await Promise.all(tokens.map(async playerToken => {
        const response = await fetch(base + endpoint + '/events?token=' + playerToken, { signal: abort.signal });
        assert.equal(response.status, 200);
        return eventReader(response);
    }));
    async function readAll() {
        const states = await Promise.all(readers.map(read => read()));
        states.forEach((state, you) => {
            assert.deepEqual(state, { ...states[0], you });
            for (const secret of tokens) assert.ok(!JSON.stringify(state).includes(secret));
        });
        return states[0];
    }
    let current = await readAll();
    assert.equal(current.phase, 'playing'); assert.equal(current.playerCount, 5);
    for (let player = 0; player < 5; player++) {
        assert.equal(current.turn, player);
        assert.equal((await post(endpoint + '/action', { type: 'roll', revision: current.revision }, tokens[(player + 1) % 5])).status, 400);
        assert.equal((await post(endpoint + '/action', { type: 'roll', revision: current.revision }, tokens[player])).status, 200);
        current = await readAll(); assert.equal(current.rolled, true);
        assert.equal((await post(endpoint + '/action', { type: 'score', cell: 0, revision: current.revision }, tokens[player])).status, 200);
        current = await readAll(); assert.notEqual(current.players[player].cells[0], null);
    }
    assert.equal(current.turn, 0); assert.equal(current.rolls, 5);
    for (let player = 0; player < 5; player++) assert.deepEqual(await get(tokens[player]), { ...current, you: player });
});

test('1-player solo rooms start immediately, reject joins, finish and support rematches', () => {
    const room = createRoom('yatzy', 'SoloPlayer', 1);
    assert.equal(room.phase, 'playing');
    assert.equal(room.playerCount, 1);
    assert.throws(() => joinRoom(room, 'Intruder'), /full/);
    const r = rules.get('yatzy');
    for (let cell = 0; cell < r.nCells; cell++) {
        assert.equal(room.turn, 0);
        move(room, 'roll', {}, () => 6);
        move(room, 'score', { cell });
    }
    assert.equal(room.phase, 'finished');
    act(room, 0, { type: 'replay', revision: room.revision });
    assert.equal(room.phase, 'playing');
    assert.equal(room.round, 2);
    assert.equal(room.players[0].score, 0);
});

test('highscores store persists, sorts descending, caps at 50 and is served via HTTP with CORS', { timeout: 10000 }, async t => {
    const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'yatzy-hs-'));
    const filePath = path.join(dir, 'highscores.json');
    t.after(() => fs.rmSync(dir, { recursive: true, force: true }));

    const store = createHighscoreStore(filePath);
    for (let i = 0; i < LIMIT + 10; i++) {
        store.record({ variant: 'maxi', playerCount: 1, players: [{ name: `P${i}`, score: i * 10, bonus: 0 }] });
    }
    await store.flush();
    const reloaded = createHighscoreStore(filePath);
    const maxiList = reloaded.get().maxi;
    assert.equal(maxiList.length, LIMIT);
    assert.equal(maxiList[0].score, (LIMIT + 9) * 10);
    assert.equal(maxiList[LIMIT - 1].score, 100);

    const server = createServer({ highscoresPath: filePath });
    await new Promise(resolve => server.listen(0, '127.0.0.1', resolve));
    t.after(() => { server.closeAllConnections(); server.close(); });
    const base = `http://127.0.0.1:${server.address().port}`;
    const post = (url, body, token) => fetch(base + url, {
        method: 'POST', headers: { 'Content-Type': 'application/json', ...(token ? { Authorization: `Bearer ${token}` } : {}) }, body: JSON.stringify(body)
    });

    const created = await post('/api/rooms', { name: 'Kenneth', variant: 'yahtzee', playerCount: 1 });
    assert.equal(created.status, 201);
    const { id, token } = await created.json();
    const endpoint = `/api/rooms/${id}`;
    let state = await (await fetch(base + endpoint, { headers: { Authorization: `Bearer ${token}` } })).json();
    assert.equal(state.phase, 'playing');
    while (state.phase === 'playing') {
        const cell = state.players[0].cells.indexOf(null);
        state = await (await post(endpoint + '/action', { type: 'roll', revision: state.revision }, token)).json();
        state = await (await post(endpoint + '/action', { type: 'score', cell, revision: state.revision }, token)).json();
    }

    const res = await fetch(base + '/api/highscores');
    assert.equal(res.status, 200);
    assert.equal(res.headers.get('access-control-allow-origin'), '*');
    const board = await res.json();
    assert.equal(board.yahtzee.length, 1);
    assert.equal(board.yahtzee[0].name, 'Kenneth');
    assert.equal(board.yahtzee[0].score, state.players[0].score + state.players[0].bonus);
    assert.equal(board.yahtzee[0].players, 1);
    assert.equal((await fetch(base + '/highscores/')).status, 200);
    assert.equal((await fetch(base + '/data/highscores.json')).status, 404);
    assert.equal((await fetch(base + '/trainer/README.md')).status, 404);
    assert.equal((await fetch(base + '/server/bot.js')).status, 404);
});

test('Max-Win AI bot rooms validate bot counts, play complete 3P games, support rematches and exclude bots from highscores', { timeout: 15000 }, async t => {
    assert.throws(() => createRoom('maxi', 'Solo', 2, 2), /fewer bots/);
    assert.throws(() => createRoom('maxi', 'Solo', 2, -1), /fewer bots/);
    assert.throws(() => createRoom('yatzy', 'Solo', 2, 1), /Maxi Yatzy/);

    // Mixed human + bot room waits for remaining human seats
    const mixed = createRoom('maxi', 'Alice', 3, 1);
    assert.equal(mixed.phase, 'waiting');
    assert.equal(mixed.players.length, 2);
    assert.equal(Boolean(mixed.players[0].isBot), false);
    assert.equal(mixed.players[1].isBot, true);
    assert.equal(mixed.players[1].token, null);
    joinRoom(mixed, 'Bob');
    assert.equal(mixed.phase, 'playing');
    assert.equal(mixed.players.length, 3);

    // Full HTTP + SSE solo-vs-2-bots (3P Maxi Yatzy) match
    const server = createServer({ highscoresPath: null, botDelayMs: 0 });
    await new Promise(resolve => server.listen(0, '127.0.0.1', resolve));
    t.after(() => { server.closeAllConnections(); server.close(); });
    const base = `http://127.0.0.1:${server.address().port}`;
    const post = (url, body, token) => fetch(base + url, {
        method: 'POST', headers: { 'Content-Type': 'application/json', ...(token ? { Authorization: `Bearer ${token}` } : {}) }, body: JSON.stringify(body)
    });
    const get = (url, token) => fetch(base + url, { headers: { Authorization: `Bearer ${token}` } }).then(r => r.json());

    const created = await post('/api/rooms', { name: 'HumanHero', variant: 'maxi', playerCount: 3, botCount: 2 });
    assert.equal(created.status, 201);
    const { id, token } = await created.json();
    const endpoint = `/api/rooms/${id}`;

    // Wait until it's the human's turn or game finishes
    async function waitForHumanOrFinish() {
        for (let tries = 0; tries < 200; tries++) {
            const st = await get(endpoint, token);
            if (st.phase === 'finished' || (st.phase === 'playing' && st.turn === 0)) return st;
            await new Promise(r => setTimeout(r, 15));
        }
        throw new Error('Timed out waiting for bots to complete their turns');
    }

    let state = await waitForHumanOrFinish();
    assert.equal(state.phase, 'playing');
    assert.equal(state.players.length, 3);
    assert.equal(state.players[1].isBot, true);
    assert.equal(state.players[2].isBot, true);

    // Play all 20 turns as human while the 2 bots play automatically between rounds
    while (state.phase === 'playing') {
        const cell = state.players[0].cells.indexOf(null);
        state = await (await post(endpoint + '/action', { type: 'roll', revision: state.revision }, token)).json();
        await post(endpoint + '/action', { type: 'score', cell, revision: state.revision }, token);
        state = await waitForHumanOrFinish();
    }

    assert.equal(state.phase, 'finished');
    for (const p of state.players) {
        assert.equal(p.cells.every(c => c !== null), true);
    }

    // Highscores must record ONLY the human player, never the bots
    const hs = await (await fetch(base + '/api/highscores')).json();
    assert.equal(hs.maxi.length, 1);
    assert.equal(hs.maxi[0].name, 'HumanHero');
    assert.equal(hs.maxi[0].score, state.players[0].score + state.players[0].bonus);

    // Rematch works cleanly with bots
    const rematch = await post(endpoint + '/action', { type: 'replay', revision: state.revision }, token);
    assert.equal(rematch.status, 200);
    const rState = await rematch.json();
    assert.equal(rState.phase, 'playing');
    assert.equal(rState.round, 2);
    assert.equal(rState.turn, 0);
});

test('TURID, CaROLINa v2, and CaROLINa bots coexist, validate botModel, and play mixed 4P rooms cleanly', { timeout: 20000 }, async t => {
    assert.throws(() => createRoom('maxi', 'Hero', 2, 1, 'unknown'), /AI model/);

    const turidRoom = createRoom('maxi', 'Hero', 2, 1, 'turid');
    assert.equal(turidRoom.players[1].name, 'TURID');
    assert.equal(turidRoom.players[1].botModel, 'turid');

    const v2Room = createRoom('maxi', 'Hero', 2, 1, 'carolina_v2');
    assert.equal(v2Room.players[1].name, 'CaROLINa v2');
    assert.equal(v2Room.players[1].botModel, 'carolina_v2');

    const carolinaRoom = createRoom('maxi', 'Hero', 2, 1, 'carolina');
    assert.equal(carolinaRoom.players[1].name, 'CaROLINa');
    assert.equal(carolinaRoom.players[1].botModel, 'carolina');

    const mixRoom = createRoom('maxi', 'Hero', 4, 3, 'mixed');
    assert.equal(mixRoom.players[1].name, 'TURID');
    assert.equal(mixRoom.players[1].botModel, 'turid');
    assert.equal(mixRoom.players[2].name, 'CaROLINa v2');
    assert.equal(mixRoom.players[2].botModel, 'carolina_v2');
    assert.equal(mixRoom.players[3].name, 'CaROLINa');
    assert.equal(mixRoom.players[3].botModel, 'carolina');

    const evRoom = createRoom('maxi', 'Hero', 2, 1, 'ev');
    assert.equal(evRoom.players[1].name, 'EV Robot');
    assert.equal(evRoom.players[1].botModel, 'ev');

    const mix5Room = createRoom('maxi', 'Hero', 5, 4, 'mixed');
    assert.deepEqual(mix5Room.players.slice(1).map(p => [p.name, p.botModel]), [
        ['TURID', 'turid'],
        ['CaROLINa v2', 'carolina_v2'],
        ['CaROLINa', 'carolina'],
        ['EV Robot', 'ev'],
    ]);

    // Verify full 5P HTTP match with 1 human vs TURID + CaROLINa v2 + CaROLINa + EV Robot
    const server = createServer({ highscoresPath: null, botDelayMs: 0, evSolverHost: null });
    await new Promise(resolve => server.listen(0, '127.0.0.1', resolve));
    t.after(() => { server.closeAllConnections(); server.close(); });
    const base = `http://127.0.0.1:${server.address().port}`;
    const post = (url, body, token) => fetch(base + url, {
        method: 'POST', headers: { 'Content-Type': 'application/json', ...(token ? { Authorization: `Bearer ${token}` } : {}) }, body: JSON.stringify(body)
    });
    const get = (url, token) => fetch(base + url, { headers: { Authorization: `Bearer ${token}` } }).then(r => r.json());

    const created = await post('/api/rooms', { name: 'Tester', variant: 'maxi', playerCount: 5, botCount: 4, botModel: 'mixed' });
    assert.equal(created.status, 201);
    const { id, token } = await created.json();
    const endpoint = `/api/rooms/${id}`;

    async function waitForHumanOrFinish() {
        for (let tries = 0; tries < 250; tries++) {
            const st = await get(endpoint, token);
            if (st.phase === 'finished' || (st.phase === 'playing' && st.turn === 0)) return st;
            await new Promise(r => setTimeout(r, 15));
        }
        throw new Error('Timed out waiting for TURID + CaROLINa v2 + CaROLINa + EV Robot turns');
    }

    let state = await waitForHumanOrFinish();
    assert.equal(state.players[1].name, 'TURID');
    assert.equal(state.players[2].name, 'CaROLINa v2');
    assert.equal(state.players[3].name, 'CaROLINa');
    assert.equal(state.players[4].name, 'EV Robot');
    while (state.phase === 'playing') {
        const cell = state.players[0].cells.indexOf(null);
        state = await (await post(endpoint + '/action', { type: 'roll', revision: state.revision }, token)).json();
        await post(endpoint + '/action', { type: 'score', cell, revision: state.revision }, token);
        state = await waitForHumanOrFinish();
    }
    assert.equal(state.phase, 'finished');
    for (const p of state.players) assert.equal(p.cells.every(c => c !== null), true);
    const hs = await (await fetch(base + '/api/highscores')).json();
    assert.equal(hs.maxi.length, 1);
    assert.equal(hs.maxi[0].name, 'Tester');
    assert.equal(hs.maxi[0].score, state.players[0].score + state.players[0].bonus);
    assert.equal(hs.maxi[0].players, 5);
    const allRecordedNames = Object.values(hs).flat().map(e => e.name);
    for (const botName of ['TURID', 'CaROLINa v2', 'CaROLINa', 'EV Robot']) {
        assert.equal(allRecordedNames.includes(botName), false);
    }
    assert.equal((await fetch(base + '/server/turid_bot.js')).status, 404);
    assert.equal((await fetch(base + '/server/carolina_v2_bot.js')).status, 404);
    assert.equal((await fetch(base + '/server/ev_bot.js')).status, 404);
});

test('AI bots are excluded from highscores across store unit tests, human-finished mixed rooms, and rematches', { timeout: 25000 }, async t => {
    // (a) Direct createHighscoreStore.record() unit tests: mixed humans + bots and all-bot rooms
    const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'yatzy-bot-hs-'));
    const allBotFile = path.join(dir, 'all-bots.json');
    const mixedFile = path.join(dir, 'mixed.json');
    t.after(() => fs.rmSync(dir, { recursive: true, force: true }));

    const allBotStore = createHighscoreStore(allBotFile);
    allBotStore.record(null);
    allBotStore.record({ variant: 'maxi', playerCount: 1, players: null });
    allBotStore.record({
        variant: 'maxi',
        playerCount: 3,
        players: [
            { name: 'TURID', score: 620, bonus: 100, isBot: true },
            { name: 'CaROLINa v2', score: 610, bonus: 100, botModel: 'turid' },
            { name: 'CaROLINa', score: 600, bonus: 100, token: null },
        ],
    });
    await allBotStore.flush();
    assert.deepEqual(allBotStore.get().maxi, []);
    assert.equal(fs.existsSync(allBotFile), false);
    assert.deepEqual(createHighscoreStore(allBotFile).get().maxi, []);

    const mixedStore = createHighscoreStore(mixedFile);
    mixedStore.record({
        variant: 'maxi',
        playerCount: 5,
        players: [
            { name: 'Alice', score: 310, bonus: 100, token: 'human-token' },
            { name: 'Bob', score: 250, bonus: 0 }, // token: undefined remains a valid human
            { name: 'FlagBot', score: 590, bonus: 100, isBot: true, token: 'bogus' },
            { name: 'ModelBot', score: 580, bonus: 100, botModel: 'turid', token: 'bogus' },
            { name: 'NullTokenBot', score: 570, bonus: 100, token: null },
            null,
        ],
    });
    // Recording an all-bot room afterward must not add entries or corrupt saved human scores
    mixedStore.record({
        variant: 'maxi',
        playerCount: 3,
        players: [
            { name: 'TURID', score: 650, bonus: 100, isBot: true, botModel: 'turid', token: null },
            { name: 'CaROLINa v2', score: 640, bonus: 100, isBot: true, botModel: 'carolina_v2', token: null },
            { name: 'CaROLINa', score: 630, bonus: 100, isBot: true, botModel: 'carolina', token: null },
        ],
    });
    await mixedStore.flush();
    const reloaded = createHighscoreStore(mixedFile).get();
    assert.equal(reloaded.maxi.length, 2);
    assert.deepEqual(reloaded.maxi.map(e => [e.name, e.score, e.players]), [
        ['Alice', 410, 5],
        ['Bob', 250, 5],
    ]);
    assert.deepEqual(reloaded.yatzy, []);
    assert.deepEqual(reloaded.yahtzee, []);

    // (b) Mixed 3P HTTP room (2 humans + 1 bot): seat 2 human finishes final turn via /action
    const server = createServer({ highscoresPath: null, botDelayMs: 0 });
    await new Promise(resolve => server.listen(0, '127.0.0.1', resolve));
    t.after(() => { server.closeAllConnections(); server.close(); });
    const base = `http://127.0.0.1:${server.address().port}`;
    const post = (url, body, token) => fetch(base + url, {
        method: 'POST', headers: { 'Content-Type': 'application/json', ...(token ? { Authorization: `Bearer ${token}` } : {}) }, body: JSON.stringify(body)
    });
    const get = (url, token) => fetch(base + url, { headers: { Authorization: `Bearer ${token}` } }).then(r => r.json());

    const created = await post('/api/rooms', { name: 'Human1', variant: 'maxi', playerCount: 3, botCount: 1, botModel: 'turid' });
    assert.equal(created.status, 201);
    const { id, token: token1 } = await created.json();
    const endpoint = `/api/rooms/${id}`;

    const joined = await post(endpoint + '/join', { name: 'Human2' });
    assert.equal(joined.status, 200);
    const { token: token2 } = await joined.json();

    async function waitForSeatOrFinish(expectedSeat, tok) {
        for (let tries = 0; tries < 250; tries++) {
            const st = await get(endpoint, tok);
            if (st.phase === 'finished' || (st.phase === 'playing' && st.turn === expectedSeat)) return st;
            await new Promise(r => setTimeout(r, 15));
        }
        throw new Error(`Timed out waiting for seat ${expectedSeat} or finish`);
    }

    async function playMixedGame(initialState) {
        let state = initialState;
        assert.equal(state.phase, 'playing');
        assert.equal(state.turn, 0);
        assert.equal(state.players.length, 3);
        assert.equal(state.players[0].name, 'Human1');
        assert.equal(state.players[1].name, 'TURID');
        assert.equal(state.players[1].isBot, true);
        assert.equal(state.players[2].name, 'Human2');

        while (state.phase === 'playing') {
            assert.equal(state.turn, 0);
            const cell0 = state.players[0].cells.indexOf(null);
            let res = await post(endpoint + '/action', { type: 'roll', revision: state.revision }, token1);
            assert.equal(res.status, 200);
            state = await res.json();
            res = await post(endpoint + '/action', { type: 'score', cell: cell0, revision: state.revision }, token1);
            assert.equal(res.status, 200);

            // Bot (seat 1) plays automatically, then hands turn to Human2 (seat 2)
            state = await waitForSeatOrFinish(2, token2);
            assert.equal(state.phase, 'playing');
            assert.equal(state.turn, 2);

            const cell2 = state.players[2].cells.indexOf(null);
            res = await post(endpoint + '/action', { type: 'roll', revision: state.revision }, token2);
            assert.equal(res.status, 200);
            state = await res.json();
            res = await post(endpoint + '/action', { type: 'score', cell: cell2, revision: state.revision }, token2);
            assert.equal(res.status, 200);
            state = await res.json();
        }
        assert.equal(state.phase, 'finished');
        assert.equal(state.turn, 2); // Seat 2 human finished the game on /action
        for (const p of state.players) assert.equal(p.cells.every(c => c !== null), true);
        return state;
    }

    const round1State = await playMixedGame(await get(endpoint, token1));
    assert.equal(round1State.round, 1);

    const expectedScores = (st) => [
        { name: 'Human1', score: st.players[0].score + st.players[0].bonus, players: 3 },
        { name: 'Human2', score: st.players[2].score + st.players[2].bonus, players: 3 },
    ];
    const sortEntries = (entries) => [...entries].sort((a, b) => b.score - a.score || a.name.localeCompare(b.name));
    const normalizeBoard = (entries) => sortEntries(entries.map(({ name, score, players }) => ({ name, score, players })));

    const hs1 = await (await fetch(base + '/api/highscores')).json();
    assert.equal(hs1.maxi.length, 2);
    assert.deepEqual(normalizeBoard(hs1.maxi), sortEntries(expectedScores(round1State)));
    assert.equal(hs1.maxi.some(e => e.name === 'TURID'), false);

    // (c) Rematch (replay) played to completion in the bot room: bots remain excluded
    const rematchRes = await post(endpoint + '/action', { type: 'replay', revision: round1State.revision }, token1);
    assert.equal(rematchRes.status, 200);
    const rematchStart = await rematchRes.json();
    assert.equal(rematchStart.phase, 'playing');
    assert.equal(rematchStart.round, 2);
    assert.equal(rematchStart.turn, 0);

    const round2State = await playMixedGame(rematchStart);
    assert.equal(round2State.round, 2);

    const hs2 = await (await fetch(base + '/api/highscores')).json();
    assert.equal(hs2.maxi.length, 4);
    assert.deepEqual(
        normalizeBoard(hs2.maxi),
        sortEntries([...expectedScores(round1State), ...expectedScores(round2State)])
    );
    assert.equal(hs2.maxi.some(e => e.name === 'TURID'), false);
});

test('AI bots clamp upper section scores above 84 identically for self and opponents', () => {
    const { MaxiWinBot } = require('../server/bot.js');
    const { TuridBot } = require('../server/turid_bot.js');
    const { CarolinaV2Bot } = require('../server/carolina_v2_bot.js');

    const bots = [
        ['CaROLINa v1', new MaxiWinBot()],
        ['TURID', new TuridBot()],
        ['CaROLINa v2', new CarolinaV2Bot()],
    ];

    // Mid-game mask (all 6 upper cells + 3 lower cells filled -> 11 open cells, so CaROLINa v2 is in Max-Win phase)
    const midMask = 0b00000000000111111111;
    const dice = [6, 6, 5, 5, 4, 2];

    for (const [label, bot] of bots) {
        const enc84 = bot.model.encodeSheet(midMask, 84, 1);
        const enc108 = bot.model.encodeSheet(midMask, 108, 1);
        assert.equal(enc108.ev, enc84.ev, `${label}: encodeSheet EV must not change for upper > 84`);

        const makeRoom = (oppUpper, myUpper) => ({
            variant: 'maxi',
            rolls: 2,
            rolled: true,
            players: [
                { mask: midMask, upper: myUpper, score: 210, bonus: 100, extra: 1 },
                { mask: midMask, upper: oppUpper, score: 230, bonus: 100, extra: 1 },
            ],
        });

        const d84 = bot.planTurn(makeRoom(84, 84), 0).decide(dice, 2);
        const d108 = bot.planTurn(makeRoom(108, 108), 0).decide(dice, 2);
        assert.equal(d108.type, d84.type, `${label}: action type must match when upper > 84`);
        assert.equal(d108.cell, d84.cell, `${label}: scored cell must match when upper > 84`);
        assert.equal(d108.holdId, d84.holdId, `${label}: holdId must match when upper > 84`);
        assert.equal(d108.value, d84.value, `${label}: evaluated value must match when upper > 84`);
    }
});
