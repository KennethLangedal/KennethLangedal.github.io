'use strict';
const http = require('node:http');
const fs = require('node:fs/promises');
const fsSync = require('node:fs');
const path = require('node:path');
const { randomBytes } = require('node:crypto');
const { createRoom, joinRoom, act, snapshot } = require('./game.js');
const { createHighscoreStore } = require('./highscores.js');
const { MaxiWinBot } = require('./bot.js');
const { TuridBot } = require('./turid_bot.js');
const { CarolinaV2Bot } = require('./carolina_v2_bot.js');
const { EvSolverBot } = require('./ev_bot.js');
const { MaxWinBot } = require('./maxwin_bot.js');
const { ShapeNet, NetValues } = require('./maxi_shape.js');
const { EvTable, defaultTablePath } = require('./maxi_exact.js');
const ROOT = path.resolve(__dirname, '..');
const TTL = 24 * 60 * 60 * 1000;
const MAX_ROOMS = 1000;

/* The solved game, if it has been built on this machine. */
function openTable() {
    try { return EvTable.open(); } catch (err) { console.error(err.message); return null; }
}

function createServer(options = {}) {
    const rooms = new Map(), streams = new Map(), limits = new Map(), botActive = new Set();
    const highscoresPath = options.highscoresPath !== undefined ? options.highscoresPath : path.join(ROOT, 'data', 'highscores.json');
    const highscores = createHighscoreStore(highscoresPath);
    const carolinaBot = options.bot !== undefined ? options.bot : new MaxiWinBot(options.botWeightsPath);
    const turidBot = options.turidBot !== undefined
        ? options.turidBot
        : (options.bot !== undefined ? options.bot : new TuridBot(options.turidWeightsPath));
    const carolinaV2Bot = options.carolinaV2Bot !== undefined
        ? options.carolinaV2Bot
        : (options.bot !== undefined ? options.bot : new CarolinaV2Bot(options.carolinaV2WeightsPath));
    const table = options.evTable !== undefined ? options.evTable : openTable();
    const shapeNet = new ShapeNet();
    const evBot = options.evBot !== undefined
        ? options.evBot
        : new EvSolverBot({ table, solverHost: options.evSolverHost, fallbackValues: () => new NetValues(shapeNet) });
    const maxWinBot = options.maxWinBot !== undefined ? options.maxWinBot : new MaxWinBot({ table, net: shapeNet });
    const bots = { turid: turidBot, carolina_v2: carolinaV2Bot, carolina: carolinaBot, ev: evBot, maxwin: maxWinBot };
    const botDelayMs = options.botDelayMs !== undefined ? options.botDelayMs : 550;
    let closed = false;

    const pause = ms => ms <= 0 ? Promise.resolve() : new Promise(resolve => {
        const t = setTimeout(resolve, ms);
        t.unref();
    });

    function publish(id) {
        const room = rooms.get(id);
        if (!room) return;
        for (const stream of streams.get(id) || []) stream.write(`data: ${JSON.stringify({ ...snapshot(room), you: stream.playerIndex })}\n\n`);
    }

    function maybeDriveBots(id) {
        if (closed || botActive.has(id)) return;
        const room = rooms.get(id);
        if (!room || room.phase !== 'playing' || !room.players[room.turn]?.isBot) return;
        botActive.add(id);
        (async () => {
            try {
                while (!closed) {
                    const current = rooms.get(id);
                    if (!current || current.phase !== 'playing') break;
                    const seat = current.turn;
                    if (!current.players[seat]?.isBot) break;

                    // Mandatory initial roll of the bot's turn
                    if (!current.rolled) {
                        await pause(botDelayMs);
                        if (closed || rooms.get(id) !== current || current.phase !== 'playing' || current.turn !== seat) break;
                        act(current, seat, { type: 'roll', revision: current.revision });
                        publish(id);
                    }

                    // Solve the entire turn once; every roll of it is then a lookup
                    const plan = (bots[current.players[seat].botModel] || carolinaBot).planTurn(current, seat);

                    while (!closed && rooms.get(id) === current && current.phase === 'playing' && current.turn === seat) {
                        await pause(botDelayMs);
                        if (closed || rooms.get(id) !== current || current.phase !== 'playing' || current.turn !== seat) break;

                        const decision = await plan.decide(current.dice, current.rolls);
                        if (closed || rooms.get(id) !== current || current.phase !== 'playing' || current.turn !== seat) break;
                        if (decision.type === 'score') {
                            const wasFinished = current.phase === 'finished';
                            act(current, seat, { type: 'score', cell: decision.cell, revision: current.revision });
                            if (!wasFinished && current.phase === 'finished') highscores.record(current);
                            publish(id);
                            break;
                        }

                        // Apply target hold mask so humans see which dice the bot keeps
                        let toggled = false;
                        for (let d = 0; d < decision.held.length; d++) {
                            if (current.held[d] !== decision.held[d]) {
                                act(current, seat, { type: 'hold', die: d, revision: current.revision });
                                toggled = true;
                            }
                        }
                        if (toggled) {
                            publish(id);
                            await pause(Math.round(botDelayMs * 0.75));
                            if (closed || rooms.get(id) !== current || current.phase !== 'playing' || current.turn !== seat) break;
                        }
                        act(current, seat, { type: 'roll', revision: current.revision });
                        publish(id);
                    }
                }
            } catch (err) {
                console.error('Bot turn error:', err);
            } finally {
                botActive.delete(id);
                // Re-check in case a rematch or state change handed turn back to a bot
                const latest = rooms.get(id);
                if (!closed && latest && latest.phase === 'playing' && latest.players[latest.turn]?.isBot) {
                    maybeDriveBots(id);
                }
            }
        })();
    }
    const timer = setInterval(() => {
        const now = Date.now();
        for (const [id, room] of rooms) if (now - room.updated > TTL) {
            for (const stream of streams.get(id) || []) stream.end();
            streams.delete(id); rooms.delete(id);
        }
        for (const [ip, limit] of limits) if (now - limit.start > 60000) limits.delete(ip);
        for (const clients of streams.values()) for (const stream of clients) stream.write(': heartbeat\n\n');
    }, 20000);
    timer.unref();
    const server = http.createServer(async (req, res) => {
        const send = (status, body) => { res.writeHead(status, { 'Content-Type': 'application/json', 'Cache-Control': 'no-store' }); res.end(JSON.stringify(body)); };
        try {
            const url = new URL(req.url, 'http://localhost');
            if (url.pathname.startsWith('/api/')) {
                if (req.method === 'POST') {
                    // Same-origin JSON requests only; do not permit cross-site room changes.
                    if (req.headers['sec-fetch-site'] === 'cross-site') return send(403, { error: 'Open the game on this server to play.' });
                    if (!req.headers['content-type']?.startsWith('application/json')) return send(415, { error: 'JSON required.' });
                    const ip = req.socket.remoteAddress;
                    const now = Date.now(); let limit = limits.get(ip);
                    if (!limit || now - limit.start > 60000) { limit = { start: now, count: 0 }; limits.set(ip, limit); }
                    if (++limit.count > 180) return send(429, { error: 'Too many requests. Try again in a minute.' });
                    let body = '';
                    for await (const chunk of req) { body += chunk; if (body.length > 4096) return send(413, { error: 'Request too large.' }); }
                    let data; try { data = JSON.parse(body); } catch { return send(400, { error: 'Invalid JSON.' }); }
                    if (!data || typeof data !== 'object' || Array.isArray(data)) return send(400, { error: 'Invalid request.' });
                    if (url.pathname === '/api/rooms') {
                        if (rooms.size >= MAX_ROOMS) return send(503, { error: 'Server full. Try again later.' });
                        const botCount = data.botCount === undefined ? 0 : data.botCount;
                        const botModel = data.botModel === undefined ? 'carolina' : data.botModel;
                        const room = createRoom(data.variant, data.name, data.playerCount, botCount, botModel);
                        const id = randomBytes(6).toString('hex'); rooms.set(id, room);
                        maybeDriveBots(id);
                        return send(201, { id, token: room.players[0].token });
                    }
                    const match = url.pathname.match(/^\/api\/rooms\/([a-f0-9]{12})\/(join|action)$/);
                    if (!match) return send(404, { error: 'Not found.' });
                    const [, id, op] = match, room = rooms.get(id);
                    if (!room) return send(404, { error: 'Room expired or not found. Create a new game.' });
                    if (op === 'join') {
                        const p = joinRoom(room, data.name); publish(id); maybeDriveBots(id);
                        return send(200, { id, token: p.token });
                    }
                    const index = room.players.findIndex(p => p.token && `Bearer ${p.token}` === req.headers.authorization);
                    if (index < 0) return send(401, { error: 'Rejoin this room from your original browser.' });
                    const wasFinished = room.phase === 'finished';
                    act(room, index, data);
                    if (!wasFinished && room.phase === 'finished') highscores.record(room);
                    publish(id); maybeDriveBots(id); return send(200, snapshot(room));
                }
                if (req.method === 'GET' && url.pathname === '/api/highscores') {
                    res.writeHead(200, { 'Content-Type': 'application/json', 'Cache-Control': 'no-store', 'Access-Control-Allow-Origin': '*' });
                    return res.end(JSON.stringify(highscores.get()));
                }
                const stateMatch = url.pathname.match(/^\/api\/rooms\/([a-f0-9]{12})$/);
                if (req.method === 'GET' && stateMatch) {
                    const room = rooms.get(stateMatch[1]);
                    if (!room) return send(404, { error: 'Room expired or not found.' });
                    const you = room.players.findIndex(p => p.token && `Bearer ${p.token}` === req.headers.authorization);
                    if (you < 0) return send(401, { error: 'Invalid player.' });
                    return send(200, { ...snapshot(room), you });
                }
                const match = url.pathname.match(/^\/api\/rooms\/([a-f0-9]{12})\/events$/);
                if (req.method === 'GET' && match) {
                    const id = match[1], room = rooms.get(id);
                    if (!room) return send(404, { error: 'Room expired or not found.' });
                    // EventSource cannot send Authorization headers. Tokens stay out of invite links.
                    const you = room.players.findIndex(p => p.token && p.token === url.searchParams.get('token'));
                    if (you < 0) return send(401, { error: 'Invalid player.' });
                    const clients = streams.get(id) || new Set();
                    if (clients.size >= room.playerCount * 4) return send(429, { error: 'Too many open tabs for this room.' });
                    res.writeHead(200, { 'Content-Type': 'text/event-stream', 'Cache-Control': 'no-cache, no-store', 'X-Accel-Buffering': 'no' });
                    res.playerIndex = you;
                    res.write(`data: ${JSON.stringify({ ...snapshot(room), you })}\n\n`);
                    clients.add(res); streams.set(id, clients);
                    req.on('close', () => { clients.delete(res); if (!clients.size) streams.delete(id); });
                    return;
                }
                return send(404, { error: 'Not found.' });
            }
            if (req.method !== 'GET' && req.method !== 'HEAD') return send(405, { error: 'Method not allowed.' });
            let file = decodeURIComponent(url.pathname);
            if (file.endsWith('/')) file += 'index.html';
            // Explicit public directories: never serve server code, credentials, or dotfiles.
            if (!(file === '/index.html' || /^\/(shared|img|maxi|yatzy|yahtzee|multiplayer|highscores)\/[a-zA-Z0-9_./-]+$/.test(file)) || file.split('/').some(p => p.startsWith('.'))) return send(404, { error: 'Not found.' });
            const absolute = path.resolve(ROOT, '.' + file);
            if (!absolute.startsWith(ROOT + path.sep)) return send(404, { error: 'Not found.' });
            const content = await fs.readFile(absolute);
            const mime = { '.html': 'text/html; charset=utf-8', '.js': 'text/javascript; charset=utf-8', '.css': 'text/css; charset=utf-8', '.jpg': 'image/jpeg' };
            res.writeHead(200, { 'Content-Type': mime[path.extname(file)] || 'application/octet-stream', 'X-Content-Type-Options': 'nosniff', 'Referrer-Policy': 'no-referrer' });
            res.end(req.method === 'HEAD' ? undefined : content);
        } catch (error) {
            if (res.headersSent) { res.end(); return; }
            send(error.code === 'ENOENT' || error.code === 'EISDIR' ? 404 : 400, { error: error.code ? 'Not found.' : error.message });
        }
    });
    server.on('close', () => { closed = true; clearInterval(timer); if (options.evTable === undefined) table?.close(); });
    return server;
}
if (require.main === module) {
    const port = Number(process.env.PORT || 3000);
    createServer().listen(port, '0.0.0.0', () => {
        console.log(`Yatzy ready at http://localhost:${port}/multiplayer/`);
        if (!fsSync.existsSync(defaultTablePath())) console.log('Tip: "npm run build:tables" solves Maxi Yatzy on this machine (once, a few minutes) for full-strength, offline bots.');
    });
}
module.exports = { createServer };
