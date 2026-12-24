'use strict';

/* Solves Maxi Yatzy exactly and writes the table the bots read.

       npm run build:tables                 (all but two CPU threads)
       npm run build:tables -- --threads 4

   Backward induction over all 713,572,352 states: sheets are processed from
   fullest to emptest, and each value is an exact expectation over every dice
   outcome of a turn played optimally. Needs about 3 GB of free memory and 2.7 GB
   of disk. The file is only put in place once the result has been checked. */

const fs = require('node:fs');
const os = require('node:os');
const path = require('node:path');
const { Worker, isMainThread, parentPort, workerData } = require('node:worker_threads');
const X = require('../server/maxi_exact.js');

const { createKernel, LANES, STRIDE } = require('../server/turn_kernel.js');

const { N_LOWER, N_UPPER, TARGET, BONUS, popcount } = X;
const N_BLOCKS = 1 << N_LOWER;

// --- worker: solve every sheet sharing one set of filled lower cells -----------

function createBlockSolver(table) {
    const { leaf, start, solve } = createKernel();
    return function solveBlock(L) {
        const nl = popcount(L);
        for (let um = 63; um >= 0; um--) {
            const filled = nl + popcount(um), stride = 2 * filled + 1, kMax = 2 * filled + X.REROLLS;
            const base = X.blockOffset[L] + X.innerOffset[nl][um], classes = X.classUpper[um];
            if (filled === X.N_CELLS) { table.fill(0, base, base + classes.length * stride); continue; }
            const mask = L << 6 | um;
            for (let first = 0; first < classes.length; first += LANES) {
                const lanes = Math.min(LANES, classes.length - first);
                for (let lane = 0; lane < lanes; lane++) {
                    const u = classes[first + lane];
                    for (let o = 0; o < X.N_OUTCOMES; o++) {
                        const c = X.outcomeCell[o];
                        if (mask >> c & 1) continue;
                        const sum = c < N_UPPER ? u + X.outcomePoints[o] : u;
                        const points = X.outcomePoints[o] + (u < TARGET && sum >= TARGET ? BONUS : 0);
                        const at = X.rowIndex(mask | 1 << c, sum);
                        for (let k = 0, to = o * LANES + lane; k <= kMax; k++, to += STRIDE) leaf[to] = points + table[at + k];
                    }
                }
                solve(mask, kMax);
                for (let lane = 0; lane < lanes; lane++)
                    for (let e = 0; e < stride; e++) table[base + (first + lane) * stride + e] = start[(e + X.REROLLS) * LANES + lane];
            }
        }
    };
}

function runWorker() {
    const { tableBuffer, jobsBuffer, order } = workerData;
    const table = new Float32Array(tableBuffer), jobs = new Int32Array(jobsBuffer);
    const solve = createBlockSolver(table);
    parentPort.on('message', end => {
        for (let j; (j = Atomics.add(jobs, 0, 1)) < end;) solve(order[j]);
        parentPort.postMessage('done');
    });
}

// --- main thread ----------------------------------------------------------------

async function build({ threads, file, stopAfter = N_LOWER, log = console.log }) {
    const started = Date.now();
    const layers = Array.from({ length: N_LOWER + 1 }, () => []);
    for (let L = 0; L < N_BLOCKS; L++) layers[N_LOWER - popcount(L)].push(L);
    const order = Int32Array.from(layers.flat());
    const tableBuffer = new SharedArrayBuffer(X.TOTAL_STATES * 4), jobsBuffer = new SharedArrayBuffer(4);
    const jobs = new Int32Array(jobsBuffer);
    const workers = Array.from({ length: threads }, () => new Worker(__filename, { workerData: { tableBuffer, jobsBuffer, order } }));
    try {
        let done = 0;
        for (let i = 0; i <= stopAfter; i++) {
            const end = done + layers[i].length;
            Atomics.store(jobs, 0, done);
            await Promise.all(workers.map(w => new Promise((resolve, reject) => {
                w.once('message', () => { w.off('error', reject); resolve(); });
                w.once('error', reject);
                w.postMessage(end);
            })));
            done = end;
            log(`  ${String(Math.round(100 * done / N_BLOCKS)).padStart(3)}%  ${Math.round((Date.now() - started) / 1000)} s`);
        }
    } finally {
        await Promise.all(workers.map(w => w.terminate()));
    }
    const table = new Float32Array(tableBuffer);
    if (!file) return table;

    const start = table[X.rowIndex(0, 0)];
    if (!(Math.abs(start - X.START_EV) < 0.01)) throw new Error(`Unexpected start value ${start}; expected ${X.START_EV}. Nothing was written.`);
    fs.mkdirSync(path.dirname(file), { recursive: true });
    const tmp = `${file}.${process.pid}.tmp`, fd = fs.openSync(tmp, 'w');
    try {
        const bytes = new Uint8Array(tableBuffer), step = 1 << 26;
        for (let at = 0; at < bytes.length;) at += fs.writeSync(fd, Buffer.from(bytes.subarray(at, Math.min(bytes.length, at + step))));
        fs.fsyncSync(fd);
    } finally { fs.closeSync(fd); }
    fs.renameSync(tmp, file);
    log(`Optimal expected score ${start.toFixed(4)}. Wrote ${file}`);
    return table;
}

if (!isMainThread) runWorker();
else if (require.main === module) {
    const at = process.argv.indexOf('--threads');
    const threads = at > 0 ? Number(process.argv[at + 1]) : Math.max(1, os.availableParallelism() - 2);
    if (!Number.isInteger(threads) || threads < 1) { console.error('Usage: npm run build:tables -- [--threads N]'); process.exit(1); }
    try { os.setPriority(os.constants.priority.PRIORITY_BELOW_NORMAL); } catch { /* best effort */ }
    const file = X.defaultTablePath();
    console.log(`Solving Maxi Yatzy exactly on ${threads} threads (${X.TOTAL_STATES.toLocaleString('en-US')} states)`);
    build({ threads, file }).catch(err => { console.error(err.message); process.exitCode = 1; });
}

module.exports = { build };
