'use strict';

/* Loads the SIMD turn solver (server/kernel/turn_kernel.c). Each instance has its
   own memory, so give every worker thread one. */

const fs = require('node:fs');
const path = require('node:path');
const X = require('./maxi_exact.js');

const LANES = 4;
const STRIDE = 256 * LANES;                  // leaf values per banked-roll level
let compiled = null;

function createKernel() {
    compiled ??= new WebAssembly.Module(fs.readFileSync(path.join(__dirname, 'kernel', 'turn_kernel.wasm')));
    const x = new WebAssembly.Instance(compiled, {}).exports, mem = x.memory.buffer;
    new Int16Array(mem, x.up_ptr(), X.up.length).set(X.up);
    new Int16Array(mem, x.down_ptr(), X.down.length).set(X.down);
    new Int16Array(mem, x.down_start_ptr(), X.downStart.length).set(X.downStart);
    new Uint8Array(mem, x.roll_outcome_ptr(), X.rollOutcome.length).set(X.rollOutcome);
    const open = new Uint8Array(mem, x.open_cells_ptr(), X.N_CELLS);
    return {
        /* leaf[k * STRIDE + outcome * LANES + lane]; only open categories are read. */
        leaf: new Float32Array(mem, x.leaf_ptr(), 44 * STRIDE),
        /* start[k * LANES + lane] after solve(): value of a turn with k rolls after the first. */
        start: new Float32Array(mem, x.start_ptr(), 44 * LANES),
        solve(mask, kMax) {
            let n = 0;
            for (let c = 0; c < X.N_CELLS; c++) if (!(mask >> c & 1)) open[n++] = c;
            x.solve(kMax, n);
        },
    };
}

module.exports = { createKernel, LANES, STRIDE };
