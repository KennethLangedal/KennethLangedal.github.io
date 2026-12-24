'use strict';
const fs = require('node:fs');
const fsp = require('node:fs/promises');
const path = require('node:path');

const VARIANTS = ['maxi', 'yatzy', 'yahtzee'];
const LIMIT = 50;

function isBotPlayer(p) {
    return !p || p.isBot === true || Boolean(p.botModel) || p.token === null;
}

function emptyBoard() {
    return Object.fromEntries(VARIANTS.map(v => [v, []]));
}

function compareEntries(a, b) {
    if (b.score !== a.score) return b.score - a.score;
    return String(a.date || '').localeCompare(String(b.date || ''));
}

function normalize(raw) {
    const board = emptyBoard();
    if (!raw || typeof raw !== 'object') return board;
    for (const v of VARIANTS) {
        if (!Array.isArray(raw[v])) continue;
        board[v] = raw[v]
            .filter(e => e && typeof e.name === 'string' && typeof e.score === 'number' && Number.isFinite(e.score))
            .map(e => ({
                name: e.name.slice(0, 24),
                score: e.score,
                players: Number.isInteger(e.players) ? e.players : 1,
                date: typeof e.date === 'string' ? e.date : ''
            }))
            .sort(compareEntries)
            .slice(0, LIMIT);
    }
    return board;
}

function createHighscoreStore(filePath) {
    let board = emptyBoard();
    if (filePath) {
        try {
            board = normalize(JSON.parse(fs.readFileSync(filePath, 'utf8')));
        } catch (err) {
            if (err.code !== 'ENOENT') console.error('Failed to load highscores:', err);
        }
    }

    let writeQueue = Promise.resolve();
    function persist() {
        if (!filePath) return writeQueue;
        const payload = JSON.stringify(board, null, 2);
        writeQueue = writeQueue.then(async () => {
            const dir = path.dirname(filePath);
            await fsp.mkdir(dir, { recursive: true });
            const tmp = `${filePath}.${process.pid}.${Date.now()}.tmp`;
            await fsp.writeFile(tmp, payload, 'utf8');
            await fsp.rename(tmp, filePath);
        }).catch(err => {
            console.error('Failed to save highscores:', err);
        });
        return writeQueue;
    }

    function record(room) {
        if (!room || !VARIANTS.includes(room.variant) || !Array.isArray(room.players)) return;
        const date = new Date().toISOString();
        const list = board[room.variant];
        let added = 0;
        for (const p of room.players) {
            if (isBotPlayer(p)) continue;
            list.push({
                name: p.name,
                score: p.score + p.bonus,
                players: room.playerCount,
                date
            });
            added++;
        }
        if (added === 0) return;
        list.sort(compareEntries);
        if (list.length > LIMIT) list.length = LIMIT;
        persist();
    }

    function get() {
        return Object.fromEntries(VARIANTS.map(v => [v, board[v].map(e => ({ ...e }))]));
    }

    return { get, record, flush: () => writeQueue };
}

module.exports = { createHighscoreStore, isBotPlayer, VARIANTS, LIMIT };
