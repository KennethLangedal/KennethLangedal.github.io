'use strict';

/* Zero-dependency Node.js inference engine for TURID:
   Target-Uncertainty Representations from Iterative Dynamic-programming.

   Mirrors `trainer/turid/model.py` + `trainer/turid/dp.py` bit-for-bit:
   - Exact 462 canonical 6-dice rolls and 462 proper holds (0..5 dice kept)
   - Sparse CSR `462 x 462` multinomial hold-to-roll transition matrix
   - 37-dim FiLM-modulated ResNet `TuridSheetEncoder` (dual clean EV + 131-bin Dist)
   - Exact integer finished-opponent step handling + 11-point Target-Uncertainty profile
   - Twin-Head (ensemble) residual win-probability head with exact terminal delta = 0
   - Graceful exact-DP fallback if `server/turid_weights.bin` is not yet exported */

const fs = require('node:fs');
const path = require('node:path');
const { buildRules } = require('../shared/rules.js');

const N_DICE = 6;
const N_FACES = 6;
const N_CELLS = 20;
const BONUS_TARGET = 84;
const BONUS_POINTS = 100;
const FULL_MASK = (1 << N_CELLS) - 1;
const BIN_STEP = 5;
const MAX_SCORE = 650;
const N_BINS = MAX_SCORE / BIN_STEP + 1; // 131
const SHEET_FEAT_DIM = 37;
const FILM_CTX_DIM = 17;
const TARGET_FEAT_DIM = 28;
const LOG1P_15 = Math.log1p(15.0);
const PROFILE_OFFSETS = [-150, -100, -60, -30, -15, 0, 15, 30, 60, 100, 150];
const QUANTILE_PROBS = [0.10, 0.25, 0.50, 0.75, 0.90];
const HARD_CELLS = [11, 14, 16, 17, 19];
const BAILOUT_CELLS = [0, 1, 6, 18];
const DEFAULT_WEIGHTS_PATH = path.join(__dirname, 'turid_weights.bin');

// --- Combinatorics & exact Maxi Yatzy DP tables -----------------------------

function binom(n, k) {
    if (k < 0 || n < 0 || k > n) return 0;
    if (k > n - k) k = n - k;
    let r = 1;
    for (let i = 1; i <= k; i++) r = Math.round(r * (n - k + i) / i);
    return r;
}

const msetCount = (faces, k) =>
    faces <= 0 ? (k === 0 ? 1 : 0) : binom(k + faces - 1, faces - 1);

function msetUnrank(rank, faces, k) {
    const counts = new Int32Array(faces);
    for (let f = 0; f < faces - 1; f++) {
        let v = 0;
        for (;;) {
            const block = msetCount(faces - 1 - f, k - v);
            if (rank < block) break;
            rank -= block;
            v++;
        }
        counts[f] = v;
        k -= v;
    }
    counts[faces - 1] = k;
    return counts;
}

const countsKey = c => `${c[0]},${c[1]},${c[2]},${c[3]},${c[4]},${c[5]}`;

let _tables = null;

function getMaxiTables() {
    if (_tables) return _tables;
    const rules = buildRules('maxi');
    const nRolls = rules.nRolls;
    const rollCounts = rules.counts;
    const rollIdByKey = new Map();
    for (let r = 0; r < nRolls; r++) rollIdByKey.set(countsKey(rollCounts[r]), r);

    const holdCounts = [];
    const holdIdByKey = new Map();
    for (let k = 0; k < N_DICE; k++) {
        const cntK = msetCount(N_FACES, k);
        for (let rank = 0; rank < cntK; rank++) {
            const c = msetUnrank(rank, N_FACES, k);
            holdIdByKey.set(countsKey(c), holdCounts.length);
            holdCounts.push(c);
        }
    }
    const nHolds = holdCounts.length;

    const fact = [1, 1, 2, 6, 24, 120, 720];
    const rowPtr = new Int32Array(nHolds + 1);
    const colList = [];
    const probList = [];
    for (let h = 0; h < nHolds; h++) {
        const hc = holdCounts[h];
        let kept = 0;
        for (let f = 0; f < N_FACES; f++) kept += hc[f];
        const reroll = N_DICE - kept;
        const denom = Math.pow(N_FACES, reroll);
        const nFact = fact[reroll];
        const nDelta = msetCount(N_FACES, reroll);
        rowPtr[h] = colList.length;
        for (let dRank = 0; dRank < nDelta; dRank++) {
            const delta = msetUnrank(dRank, N_FACES, reroll);
            let ways = nFact;
            const target = [0, 0, 0, 0, 0, 0];
            for (let f = 0; f < N_FACES; f++) {
                ways /= fact[delta[f]];
                target[f] = hc[f] + delta[f];
            }
            colList.push(rollIdByKey.get(countsKey(target)));
            probList.push(ways / denom);
        }
    }
    rowPtr[nHolds] = colList.length;
    const colIdx = new Int32Array(colList);
    const probVal = new Float32Array(probList);

    const rollToHolds = new Array(nRolls);
    for (let r = 0; r < nRolls; r++) {
        const rc = rollCounts[r];
        const valid = [];
        const cur = [0, 0, 0, 0, 0, 0];
        function gen(face, kept) {
            if (face === N_FACES) {
                if (kept < N_DICE) valid.push(holdIdByKey.get(countsKey(cur)));
                return;
            }
            for (let v = 0; v <= rc[face]; v++) {
                cur[face] = v;
                gen(face + 1, kept + v);
            }
        }
        gen(0, 0);
        rollToHolds[r] = new Int32Array(valid);
    }

    const scoreFlat = new Int16Array(nRolls * N_CELLS);
    const outcomeCell = [];
    const outcomeScore = [];
    const outcomeMap = new Map();
    const rollCellToOutcome = new Int32Array(nRolls * N_CELLS);

    for (let cell = 0; cell < N_CELLS; cell++) {
        const uniq = new Set();
        for (let r = 0; r < nRolls; r++) {
            const s = rules.score[r][cell];
            scoreFlat[r * N_CELLS + cell] = s;
            uniq.add(s);
        }
        for (const s of [...uniq].sort((a, b) => a - b)) {
            const idx = outcomeCell.length;
            outcomeCell.push(cell);
            outcomeScore.push(s);
            outcomeMap.set(`${cell}:${s}`, idx);
        }
    }
    for (let r = 0; r < nRolls; r++) {
        for (let cell = 0; cell < N_CELLS; cell++) {
            const s = scoreFlat[r * N_CELLS + cell];
            rollCellToOutcome[r * N_CELLS + cell] = outcomeMap.get(`${cell}:${s}`);
        }
    }

    const nOutcomes = outcomeCell.length;
    const sheetTransCell = [];
    const sheetTransUpperAdd = [];
    const sheetTransMap = new Map();
    const outcomeToSheetTrans = new Int32Array(nOutcomes);

    for (let m = 0; m < nOutcomes; m++) {
        const c = outcomeCell[m];
        const uAdd = c < 6 ? outcomeScore[m] : 0;
        const key = `${c}:${uAdd}`;
        let st = sheetTransMap.get(key);
        if (st === undefined) {
            st = sheetTransCell.length;
            sheetTransMap.set(key, st);
            sheetTransCell.push(c);
            sheetTransUpperAdd.push(uAdd);
        }
        outcomeToSheetTrans[m] = st;
    }

    const atoms = new Float32Array(N_BINS);
    for (let i = 0; i < N_BINS; i++) atoms[i] = i * BIN_STEP;

    _tables = {
        rules,
        nRolls,
        nHolds,
        nOutcomes,
        nSheetTrans: sheetTransCell.length,
        rollCounts,
        holdCounts,
        rowPtr,
        colIdx,
        probVal,
        rollToHolds,
        scoreFlat,
        outcomeCell: new Int32Array(outcomeCell),
        outcomeScore: new Int32Array(outcomeScore),
        rollCellToOutcome,
        sheetTransCell: new Int32Array(sheetTransCell),
        sheetTransUpperAdd: new Int32Array(sheetTransUpperAdd),
        outcomeToSheetTrans,
        atoms,
    };
    return _tables;
}

// --- Pure-JS Neural Network primitives --------------------------------------

function linear(x, weight, bias, outDim, inDim) {
    const y = new Float32Array(outDim);
    for (let o = 0; o < outDim; o++) {
        let sum = bias[o];
        const base = o * inDim;
        for (let i = 0; i < inDim; i++) sum += weight[base + i] * x[i];
        y[o] = sum;
    }
    return y;
}

function layerNormInPlace(x, weight, bias) {
    const n = x.length;
    let mean = 0;
    for (let i = 0; i < n; i++) mean += x[i];
    mean /= n;
    let v = 0;
    for (let i = 0; i < n; i++) {
        const d = x[i] - mean;
        v += d * d;
    }
    const invStd = 1.0 / Math.sqrt(v / n + 1e-5);
    for (let i = 0; i < n; i++) x[i] = (x[i] - mean) * invStd * weight[i] + bias[i];
}

function siluInPlace(x) {
    for (let i = 0; i < x.length; i++) {
        const v = x[i];
        x[i] = v / (1.0 + Math.exp(-v));
    }
}

function softmax(logits) {
    const n = logits.length;
    let maxV = -Infinity;
    for (let i = 0; i < n; i++) if (logits[i] > maxV) maxV = logits[i];
    const probs = new Float32Array(n);
    let sum = 0;
    for (let i = 0; i < n; i++) {
        const e = Math.exp(logits[i] - maxV);
        probs[i] = e;
        sum += e;
    }
    const inv = 1.0 / sum;
    for (let i = 0; i < n; i++) probs[i] *= inv;
    return probs;
}

function clamp(v, lo, hi) {
    return v < lo ? lo : v > hi ? hi : v;
}

function buildTuridSheetFeatures(mask, upper, extra) {
    const feats = new Float32Array(SHEET_FEAT_DIM);
    let openUpper = 0;
    let openLower = 0;
    let parSoFar = 0;
    let maxRemUpper = 0;

    for (let c = 0; c < N_CELLS; c++) {
        const open = ((mask >>> c) & 1) === 0 ? 1.0 : 0.0;
        feats[c] = open;
        if (c < 6) {
            const faceVal = c + 1;
            if (open) {
                openUpper++;
                maxRemUpper += 6 * faceVal;
            } else {
                parSoFar += 4 * faceVal;
            }
        } else if (open) {
            openLower++;
        }
    }

    const totalOpen = openUpper + openLower;
    const uClamped = clamp(upper, 0, BONUS_TARGET);
    const uDeficitRaw = clamp(BONUS_TARGET - uClamped, 0.0, BONUS_TARGET);
    let uReqRatio = 0.0;
    if (uClamped < BONUS_TARGET) {
        uReqRatio = maxRemUpper <= 0 ? 1.5 : clamp(uDeficitRaw / Math.max(1.0, maxRemUpper), 0.0, 1.5);
    }

    const eEff = totalOpen > 0 ? Math.max(0, extra) : 0;
    let openHard = 0;
    for (let i = 0; i < HARD_CELLS.length; i++) openHard += feats[HARD_CELLS[i]];
    let openBailout = 0;
    for (let i = 0; i < BAILOUT_CELLS.length; i++) openBailout += feats[BAILOUT_CELLS[i]];

    feats[20] = uClamped / BONUS_TARGET;
    feats[21] = uClamped >= BONUS_TARGET ? 1.0 : 0.0;
    feats[22] = clamp((uClamped - parSoFar) / BONUS_TARGET, -1.5, 1.5);
    feats[23] = uClamped + maxRemUpper >= BONUS_TARGET ? 1.0 : 0.0;
    feats[24] = clamp((uClamped + maxRemUpper - BONUS_TARGET) / BONUS_TARGET, -1.0, 1.0);
    feats[25] = uDeficitRaw / BONUS_TARGET;
    feats[26] = uReqRatio;
    feats[27] = Math.min(eEff, 20.0) / 10.0;
    feats[28] = eEff > 0 ? 1.0 : 0.0;
    feats[29] = Math.log1p(Math.min(eEff, 20.0)) / LOG1P_15;
    feats[30] = clamp(eEff / Math.max(1.0, totalOpen), 0.0, 3.0) / 3.0;
    feats[31] = Math.min(eEff, totalOpen * 2.5) / 20.0;
    feats[32] = totalOpen / 20.0;
    feats[33] = openUpper / 6.0;
    feats[34] = openLower / 14.0;
    feats[35] = openHard / 5.0;
    feats[36] = openBailout / 4.0;
    return feats;
}

function shiftDistribution(probs, shiftPoints) {
    const out = new Float32Array(N_BINS);
    const sPos = clamp(shiftPoints, 0, MAX_SCORE) / BIN_STEP;
    const lo = Math.floor(sPos);
    const frac = sPos - lo;
    const wLo = 1.0 - frac;
    for (let i = 0; i < N_BINS; i++) {
        const p = probs[i];
        if (p === 0) continue;
        const dLo = Math.min(N_BINS - 1, i + lo);
        const dHi = Math.min(N_BINS - 1, dLo + 1);
        out[dLo] += p * wLo;
        out[dHi] += p * frac;
    }
    return out;
}

function evalEquityAtScore(score, activeF, activeG, finMax, finMaxCnt) {
    let fVal;
    let gVal;
    if (score < 0.0) {
        fVal = 0.0;
        gVal = 0.0;
    } else if (score >= MAX_SCORE) {
        fVal = 1.0;
        gVal = 1.0;
    } else {
        const pos = score / BIN_STEP;
        const lo = Math.floor(pos);
        const frac = pos - lo;
        const loC = clamp(lo, 0, N_BINS - 1);
        const hiC = clamp(lo + 1, 0, N_BINS - 1);
        fVal = (1.0 - frac) * activeF[loC] + frac * activeF[hiC];
        gVal = (1.0 - frac) * activeG[loC] + frac * activeG[hiC];
    }
    const eqActive = 0.5 * (fVal + gVal);
    if (finMax < 0.0) return clamp(eqActive, 0.0, 1.0);
    if (score < finMax - 0.5) return 0.0;
    if (score <= finMax + 0.5) {
        const diff = gVal - fVal > 0.0 ? gVal - fVal : 0.0;
        return clamp(fVal / (1.0 + finMaxCnt) + diff / (2.0 + finMaxCnt), 0.0, 1.0);
    }
    return clamp(eqActive, 0.0, 1.0);
}

// --- Neural Network Wrapper -------------------------------------------------

class NeuralTuridModel {
    constructor(manifest, tensors) {
        this.manifest = manifest;
        this.stage = manifest.stage || 1;
        this.cfg = manifest.config;
        this.t = tensors;
        this.tables = getMaxiTables();
    }

    static loadFromFile(filePath) {
        const buf = fs.readFileSync(filePath);
        const headerLen = buf.readUInt32LE(0);
        const manifest = JSON.parse(buf.subarray(4, 4 + headerLen).toString('utf8'));
        if (manifest.format !== 'turid-net-v1') {
            throw new Error(`Unsupported TURID format: ${manifest.format}`);
        }
        const dataStart = 4 + headerLen;
        const tensors = {};
        for (const meta of manifest.tensors) {
            const start = dataStart + meta.offset;
            const byteLen = meta.length * 4;
            const slice = buf.subarray(start, start + byteLen);
            const ab = new ArrayBuffer(byteLen);
            new Uint8Array(ab).set(slice);
            tensors[meta.name] = new Float32Array(ab);
        }
        return new NeuralTuridModel(manifest, tensors);
    }

    encodeSheet(mask, upper, extra) {
        const t = this.t;
        const H = this.cfg.hidden_dim;
        const E = this.cfg.embed_dim;
        const DH = this.cfg.dist_hidden;
        const nBlocks = this.cfg.n_blocks;

        const feats = buildTuridSheetFeatures(mask, upper, extra);
        const ctx = feats.subarray(20, SHEET_FEAT_DIM);

        let h = linear(feats, t['encoder.in_proj.weight'], t['encoder.in_proj.bias'], H, SHEET_FEAT_DIM);
        layerNormInPlace(h, t['encoder.in_ln.weight'], t['encoder.in_ln.bias']);
        siluInPlace(h);

        for (let b = 0; b < nBlocks; b++) {
            const p = `encoder.blocks.${b}.`;
            const z = linear(h, t[p + 'fc1.weight'], t[p + 'fc1.bias'], H, H);
            layerNormInPlace(z, t[p + 'ln1.weight'], t[p + 'ln1.bias']);
            siluInPlace(z);

            const gb = linear(ctx, t[p + 'film.weight'], t[p + 'film.bias'], 2 * H, FILM_CTX_DIM);
            for (let i = 0; i < H; i++) {
                z[i] = z[i] * (1.0 + 0.5 * Math.tanh(gb[i])) + gb[H + i];
            }

            const z2 = linear(z, t[p + 'fc2.weight'], t[p + 'fc2.bias'], H, H);
            layerNormInPlace(z2, t[p + 'ln2.weight'], t[p + 'ln2.bias']);
            for (let i = 0; i < H; i++) h[i] = h[i] + z2[i];
            siluInPlace(h);
        }

        const embed = linear(h, t['encoder.embed_head.weight'], t['encoder.embed_head.bias'], E, H);
        siluInPlace(embed);

        let ev = 0.0;
        let probs;
        if (mask === FULL_MASK) {
            probs = new Float32Array(N_BINS);
            probs[0] = 1.0;
            ev = 0.0;
        } else {
            const ew = t['encoder.ev_head.weight'];
            ev = t['encoder.ev_head.bias'][0];
            for (let i = 0; i < E; i++) ev += ew[i] * embed[i];

            const dh = linear(h, t['encoder.dist_fc1.weight'], t['encoder.dist_fc1.bias'], DH, H);
            layerNormInPlace(dh, t['encoder.dist_ln1.weight'], t['encoder.dist_ln1.bias']);
            siluInPlace(dh);
            const logits = linear(dh, t['encoder.dist_out.weight'], t['encoder.dist_out.bias'], N_BINS, DH);
            probs = softmax(logits);
        }
        return { embed, probs, ev };
    }

    encodeOpponents(opponents) {
        const atoms = this.tables.atoms;
        const activeF = new Float32Array(N_BINS).fill(1.0);
        const activeG = new Float32Array(N_BINS).fill(1.0);

        let finMax = -1.0;
        let finMaxCnt = 0.0;
        let hasActive = false;
        let sumOppOpen = 0;
        let maxOppOpen = 0;
        const nOpps = opponents.length;

        for (let j = 0; j < nOpps; j++) {
            const opp = opponents[j];
            const oppTotal = opp.score + opp.bonus;
            if (opp.mask === FULL_MASK) {
                if (oppTotal > finMax) {
                    finMax = oppTotal;
                    finMaxCnt = 1.0;
                } else if (oppTotal === finMax) {
                    finMaxCnt += 1.0;
                }
            } else {
                hasActive = true;
                const oppUpper = Math.min(opp.upper, BONUS_TARGET);
                const { probs, ev } = this.encodeSheet(opp.mask, oppUpper, opp.extra);
                let distEv = 0.0;
                for (let b = 0; b < N_BINS; b++) distEv += probs[b] * atoms[b];
                const alignShift = clamp(ev - distEv, -25.0, 25.0);
                const finalProbs = shiftDistribution(probs, oppTotal + alignShift);
                let cum = 0.0;
                for (let b = 0; b < N_BINS; b++) {
                    const fVal = clamp(cum, 0.0, 1.0);
                    cum += finalProbs[b];
                    const gVal = clamp(cum, 0.0, 1.0);
                    activeF[b] *= fVal;
                    activeG[b] *= gVal;
                }
                let openCnt = 0;
                for (let c = 0; c < N_CELLS; c++) if (((opp.mask >>> c) & 1) === 0) openCnt++;
                sumOppOpen += openCnt;
                if (openCnt > maxOppOpen) maxOppOpen = openCnt;
            }
        }

        const gM = new Float32Array(N_BINS);
        for (let b = 0; b < N_BINS; b++) {
            if (finMax >= 0.0) {
                gM[b] = atoms[b] >= finMax - 1e-4 ? activeG[b] : 0.0;
            } else {
                gM[b] = activeG[b];
            }
        }
        gM[N_BINS - 1] = 1.0;

        const pM = new Float32Array(N_BINS);
        let pSum = 0.0;
        for (let b = 0; b < N_BINS; b++) {
            const diff = b === 0 ? gM[0] : gM[b] - gM[b - 1];
            const pv = diff > 0.0 ? diff : 0.0;
            pM[b] = pv;
            pSum += pv;
        }
        const invSum = 1.0 / Math.max(1e-8, pSum);
        let muM = 0.0;
        for (let b = 0; b < N_BINS; b++) {
            pM[b] *= invSum;
            muM += pM[b] * atoms[b];
        }
        let varM = 0.0;
        for (let b = 0; b < N_BINS; b++) {
            const d = atoms[b] - muM;
            varM += pM[b] * d * d;
        }
        let stdM = Math.sqrt(Math.max(0.0, varM) + 1e-4);

        const qVals = new Float32Array(QUANTILE_PROBS.length);
        for (let qi = 0; qi < QUANTILE_PROBS.length; qi++) {
            const qp = QUANTILE_PROBS[qi];
            let b = 0;
            while (b < N_BINS - 1 && gM[b] < qp) b++;
            qVals[qi] = b * BIN_STEP;
        }

        if (!hasActive && finMax >= 0.0) {
            muM = finMax;
            stdM = 0.0;
            qVals.fill(finMax);
        }

        return {
            activeF,
            activeG,
            finMax,
            finMaxCnt,
            muM,
            stdM,
            qVals,
            meanOppOpen: sumOppOpen / Math.max(1, nOpps),
            maxOppOpen,
            nOpps,
        };
    }

    runHead(prefix, resIn) {
        const t = this.t;
        const R = this.cfg.res_dim;
        const inDim = this.cfg.embed_dim + TARGET_FEAT_DIM;

        let h = linear(resIn, t[prefix + 'fc1.weight'], t[prefix + 'fc1.bias'], R, inDim);
        layerNormInPlace(h, t[prefix + 'ln1.weight'], t[prefix + 'ln1.bias']);
        siluInPlace(h);

        h = linear(h, t[prefix + 'fc2.weight'], t[prefix + 'fc2.bias'], R, R);
        layerNormInPlace(h, t[prefix + 'ln2.weight'], t[prefix + 'ln2.bias']);
        siluInPlace(h);

        let d = t[prefix + 'out.bias'][0];
        const w = t[prefix + 'out.weight'];
        for (let i = 0; i < R; i++) d += w[i] * h[i];
        return clamp(d, -6.0, 6.0);
    }

    evaluateLeafFromSheet(sheetEnc, newMask, newScore, oppCtx, useResidual = true) {
        const atoms = this.tables.atoms;
        const probs = sheetEnc.probs;
        const { activeF, activeG, finMax, finMaxCnt } = oppCtx;
        const isTerm = newMask === FULL_MASK;

        let distEv = 0.0;
        for (let b = 0; b < N_BINS; b++) distEv += probs[b] * atoms[b];
        const alignShift = isTerm ? 0.0 : clamp(sheetEnc.ev - distEv, -25.0, 25.0);
        const effScore = newScore + alignShift;

        let pDist = 0.0;
        for (let b = 0; b < N_BINS; b++) {
            const p = probs[b];
            if (p === 0.0) continue;
            pDist += p * evalEquityAtScore(effScore + atoms[b], activeF, activeG, finMax, finMaxCnt);
        }
        pDist = clamp(pDist, 0.0, 1.0);

        if (!useResidual || this.stage < 2 || isTerm) return pDist;

        const myExp = newScore + sheetEnc.ev;
        const profU = new Float32Array(PROFILE_OFFSETS.length);
        for (let i = 0; i < PROFILE_OFFSETS.length; i++) {
            profU[i] = evalEquityAtScore(myExp + PROFILE_OFFSETS[i], activeF, activeG, finMax, finMaxCnt);
        }
        const slope30 = profU[7] - profU[3];
        const curv60 = profU[8] + profU[2] - 2.0 * profU[5];
        const curv100 = profU[9] + profU[1] - 2.0 * profU[5];

        let myVar = 0.0;
        for (let b = 0; b < N_BINS; b++) {
            const d = atoms[b] - distEv;
            myVar += probs[b] * d * d;
        }
        const myStd = Math.sqrt(Math.max(0.0, myVar) + 1e-4);

        let myOpen = 0;
        for (let c = 0; c < N_CELLS; c++) if (((newMask >>> c) & 1) === 0) myOpen++;

        const pClamped = clamp(pDist, 1e-5, 1.0 - 1e-5);
        const logitPrior = Math.log(pClamped / (1.0 - pClamped));

        const E = this.cfg.embed_dim;
        const resIn = new Float32Array(E + TARGET_FEAT_DIM);
        resIn.set(sheetEnc.embed, 0);
        let idx = E;
        resIn[idx++] = clamp(logitPrior, -8.0, 8.0) / 4.0;
        resIn[idx++] = pDist;
        for (let i = 0; i < PROFILE_OFFSETS.length; i++) resIn[idx++] = profU[i];
        resIn[idx++] = slope30;
        resIn[idx++] = curv60;
        resIn[idx++] = curv100;
        for (let qi = 0; qi < QUANTILE_PROBS.length; qi++) {
            resIn[idx++] = clamp((myExp - oppCtx.qVals[qi]) / 100.0, -4.0, 4.0);
        }
        resIn[idx++] = clamp((myExp - oppCtx.muM) / 100.0, -4.0, 4.0);
        resIn[idx++] = myStd / 100.0;
        resIn[idx++] = oppCtx.stdM / 100.0;
        resIn[idx++] = myOpen / 20.0;
        resIn[idx++] = oppCtx.maxOppOpen / 20.0;
        resIn[idx++] = (myOpen - oppCtx.meanOppOpen) / 20.0;
        resIn[idx++] = (oppCtx.nOpps - 1.0) / 3.0;

        const d1 = this.runHead('head1.', resIn);
        const d2 = this.runHead('head2.', resIn);
        return 1.0 / (1.0 + Math.exp(-(logitPrior + 0.5 * (d1 + d2))));
    }
}

// --- Fallback heuristic evaluator (when turid_weights.bin is not yet exported) ---

const CELL_AVG_PAR = [
    4.2, 8.4, 12.6, 16.8, 21.0, 25.2,
    11.5, 20.0, 24.0,
    16.5, 21.0, 23.0,
    14.5, 19.0, 17.5,
    25.5, 26.0, 27.5,
    31.0, 58.0,
];

function heuristicExpectedRemaining(mask, upper, extra) {
    if (mask === FULL_MASK) return { mean: 0, std: 1e-3 };
    let mean = 0;
    let varSum = 0;
    let maxRemUpper = 0;
    let openCnt = 0;
    for (let c = 0; c < N_CELLS; c++) {
        if (((mask >>> c) & 1) === 0) {
            mean += CELL_AVG_PAR[c];
            varSum += c === 19 ? 1600 : 36;
            openCnt++;
            if (c < 6) maxRemUpper += 6 * (c + 1);
        }
    }
    if (upper < BONUS_TARGET && upper + maxRemUpper >= BONUS_TARGET) {
        const deficit = BONUS_TARGET - upper;
        const parUpperRem = (maxRemUpper * 4) / 6;
        const pBonus = 1.0 / (1.0 + Math.exp((deficit - parUpperRem) / 10.0));
        mean += BONUS_POINTS * pBonus;
        varSum += BONUS_POINTS * BONUS_POINTS * pBonus * (1.0 - pBonus);
    }
    mean += Math.min(extra, openCnt * 2) * 5.5;
    return { mean, std: Math.sqrt(varSum + 16) };
}

function normalCdf(z) {
    const sign = z < 0 ? -1 : 1;
    const x = Math.abs(z) / Math.SQRT2;
    const t = 1.0 / (1.0 + 0.3275911 * x);
    const poly = t * (0.254829592 + t * (-0.284496736 + t * (1.421413741 + t * (-1.453152027 + t * 1.061405429))));
    const erf = sign * (1.0 - poly * Math.exp(-x * x));
    return 0.5 * (1.0 + erf);
}

// --- Exact 1-Turn Expectimax Solver -----------------------------------------

function solveTurnDP(leafVals, mask, rMax) {
    const T = getMaxiTables();
    const { nRolls, nHolds, nOutcomes, rowPtr, colIdx, probVal, rollToHolds, rollCellToOutcome } = T;

    const openCells = [];
    for (let c = 0; c < N_CELLS; c++) if (((mask >>> c) & 1) === 0) openCells.push(c);

    const vRoll = new Array(rMax);
    const scoreVal = new Array(rMax);
    const bestCell = new Array(rMax);
    const bestHoldVal = new Array(rMax);
    const bestHoldId = new Array(rMax);
    const evHoldBuf = new Float32Array(nHolds);

    for (let k = 0; k < rMax; k++) {
        const sValK = new Float32Array(nRolls);
        const bCellK = new Int32Array(nRolls);
        const kOff = k * nOutcomes;

        for (let r = 0; r < nRolls; r++) {
            const rcOff = r * N_CELLS;
            let bestV = -1e9;
            let bestC = openCells[0];
            for (let idx = 0; idx < openCells.length; idx++) {
                const c = openCells[idx];
                const m = rollCellToOutcome[rcOff + c];
                const v = leafVals[kOff + m];
                if (v > bestV) {
                    bestV = v;
                    bestC = c;
                }
            }
            sValK[r] = bestV;
            bCellK[r] = bestC;
        }
        scoreVal[k] = sValK;
        bestCell[k] = bCellK;

        if (k === 0) {
            vRoll[0] = sValK;
            bestHoldVal[0] = null;
            bestHoldId[0] = null;
        } else {
            const prevV = vRoll[k - 1];
            for (let h = 0; h < nHolds; h++) {
                let acc = 0;
                const start = rowPtr[h];
                const end = rowPtr[h + 1];
                for (let e = start; e < end; e++) acc += probVal[e] * prevV[colIdx[e]];
                evHoldBuf[h] = acc;
            }
            const vK = new Float32Array(nRolls);
            const bhValK = new Float32Array(nRolls);
            const bhIdK = new Int32Array(nRolls);
            for (let r = 0; r < nRolls; r++) {
                const holds = rollToHolds[r];
                let bestHV = -1e9;
                let bestH = holds[0];
                for (let j = 0; j < holds.length; j++) {
                    const h = holds[j];
                    const hv = evHoldBuf[h];
                    if (hv > bestHV) {
                        bestHV = hv;
                        bestH = h;
                    }
                }
                bhValK[r] = bestHV;
                bhIdK[r] = bestH;
                vK[r] = sValK[r] >= bestHV ? sValK[r] : bestHV;
            }
            vRoll[k] = vK;
            bestHoldVal[k] = bhValK;
            bestHoldId[k] = bhIdK;
        }
    }

    return { vRoll, scoreVal, bestCell, bestHoldVal, bestHoldId };
}

function holdIdToDiceMask(dice, holdId) {
    const hc = getMaxiTables().holdCounts[holdId];
    const need = [hc[0], hc[1], hc[2], hc[3], hc[4], hc[5]];
    const held = new Array(dice.length).fill(false);
    for (let i = 0; i < dice.length; i++) {
        const f = dice[i] - 1;
        if (need[f] > 0) {
            held[i] = true;
            need[f]--;
        }
    }
    return held;
}

// --- Public Bot API (auto-reloads turid_weights.bin when updated) -----------

class TuridBot {
    constructor(weightsPath = DEFAULT_WEIGHTS_PATH) {
        this.weightsPath = weightsPath;
        this.model = null;
        this.loadedMtime = 0;
        this.reloadIfNeeded();
    }

    reloadIfNeeded() {
        if (!this.weightsPath) return;
        try {
            const stat = fs.statSync(this.weightsPath);
            if (stat.mtimeMs !== this.loadedMtime) {
                this.model = NeuralTuridModel.loadFromFile(this.weightsPath);
                this.loadedMtime = stat.mtimeMs;
            }
        } catch {
            // Weights file not exported yet; stay on heuristic exact-DP fallback
        }
    }

    get mode() {
        this.reloadIfNeeded();
        if (!this.model) return 'turid-heuristic-dp';
        return this.model.stage >= 2 ? 'turid-stage2-target-dp' : 'turid-stage1-dist';
    }

    planTurn(room, seatIndex) {
        this.reloadIfNeeded();
        const T = getMaxiTables();
        const me = room.players[seatIndex];
        const myMask = me.mask;
        const myUpper = me.upper;
        const myTotal = me.score + me.bonus;
        const rMax = Math.min(20, Math.max(1, room.rolls + (room.rolled ? 1 : 0)));
        const opponents = room.players.filter((_, i) => i !== seatIndex);

        const nOut = T.nOutcomes;
        const leafVals = new Float32Array(rMax * nOut);
        leafVals.fill(-1e9);

        if (this.model && opponents.length > 0) {
            const oppCtx = this.model.encodeOpponents(opponents);
            const sheetEncCache = new Array(rMax * T.nSheetTrans);
            for (let st = 0; st < T.nSheetTrans; st++) {
                const c = T.sheetTransCell[st];
                if ((myMask >>> c) & 1) continue;
                const newMask = myMask | (1 << c);
                const newUpper = Math.min(BONUS_TARGET, myUpper + T.sheetTransUpperAdd[st]);
                if (newMask === FULL_MASK) {
                    const enc = this.model.encodeSheet(newMask, newUpper, 0);
                    for (let k = 0; k < rMax; k++) sheetEncCache[k * T.nSheetTrans + st] = enc;
                } else {
                    for (let k = 0; k < rMax; k++) {
                        sheetEncCache[k * T.nSheetTrans + st] = this.model.encodeSheet(newMask, newUpper, k);
                    }
                }
            }
            for (let m = 0; m < nOut; m++) {
                const c = T.outcomeCell[m];
                if ((myMask >>> c) & 1) continue;
                const pts = T.outcomeScore[m];
                const bonusNow = c < 6 && myUpper < BONUS_TARGET && myUpper + pts >= BONUS_TARGET ? BONUS_POINTS : 0;
                const newScore = myTotal + pts + bonusNow;
                const newMask = myMask | (1 << c);
                const st = T.outcomeToSheetTrans[m];
                for (let k = 0; k < rMax; k++) {
                    const enc = sheetEncCache[k * T.nSheetTrans + st];
                    leafVals[k * nOut + m] = this.model.evaluateLeafFromSheet(enc, newMask, newScore, oppCtx, true);
                }
            }
        } else if (this.model) {
            // 1-player solo EV mode using TURID's clean ev_head
            const evCache = new Float32Array(rMax * T.nSheetTrans);
            for (let st = 0; st < T.nSheetTrans; st++) {
                const c = T.sheetTransCell[st];
                if ((myMask >>> c) & 1) continue;
                const newMask = myMask | (1 << c);
                const newUpper = Math.min(BONUS_TARGET, myUpper + T.sheetTransUpperAdd[st]);
                for (let k = 0; k < rMax; k++) {
                    const extra = newMask === FULL_MASK ? 0 : k;
                    evCache[k * T.nSheetTrans + st] = this.model.encodeSheet(newMask, newUpper, extra).ev;
                }
            }
            for (let m = 0; m < nOut; m++) {
                const c = T.outcomeCell[m];
                if ((myMask >>> c) & 1) continue;
                const pts = T.outcomeScore[m];
                const bonusNow = c < 6 && myUpper < BONUS_TARGET && myUpper + pts >= BONUS_TARGET ? BONUS_POINTS : 0;
                const gain = pts + bonusNow;
                const st = T.outcomeToSheetTrans[m];
                for (let k = 0; k < rMax; k++) {
                    leafVals[k * nOut + m] = gain + evCache[k * T.nSheetTrans + st];
                }
            }
        } else {
            // Heuristic exact-DP fallback
            const oppStats = opponents.map(o => {
                const h = heuristicExpectedRemaining(o.mask, o.upper, o.extra);
                return { mean: o.score + o.bonus + h.mean, std: h.std };
            });
            for (let m = 0; m < nOut; m++) {
                const c = T.outcomeCell[m];
                if ((myMask >>> c) & 1) continue;
                const pts = T.outcomeScore[m];
                const bonusNow = c < 6 && myUpper < BONUS_TARGET && myUpper + pts >= BONUS_TARGET ? BONUS_POINTS : 0;
                const newScore = myTotal + pts + bonusNow;
                const newMask = myMask | (1 << c);
                const newUpper = Math.min(BONUS_TARGET, myUpper + (c < 6 ? pts : 0));
                for (let k = 0; k < rMax; k++) {
                    const extra = newMask === FULL_MASK ? 0 : k;
                    const mine = heuristicExpectedRemaining(newMask, newUpper, extra);
                    if (oppStats.length === 0) {
                        leafVals[k * nOut + m] = newScore + mine.mean;
                    } else {
                        let pWin = 1.0;
                        const myMean = newScore + mine.mean;
                        for (const opp of oppStats) {
                            const denom = Math.sqrt(mine.std * mine.std + opp.std * opp.std + 1e-4);
                            pWin *= normalCdf((myMean - opp.mean) / denom);
                        }
                        leafVals[k * nOut + m] = pWin;
                    }
                }
            }
        }

        const dp = solveTurnDP(leafVals, myMask, rMax);
        const mode = this.mode;
        return {
            mode,
            decide(dice, rollsLeft) {
                const k = clamp(rollsLeft, 0, rMax - 1);
                const r = T.rules.rollId(dice);
                const sVal = dp.scoreVal[k][r];
                const hVal = k > 0 ? dp.bestHoldVal[k][r] : -1e9;
                if (k === 0 || sVal >= hVal) {
                    return { type: 'score', cell: dp.bestCell[k][r], value: sVal, mode };
                }
                const holdId = dp.bestHoldId[k][r];
                return { type: 'hold', held: holdIdToDiceMask(dice, holdId), holdId, value: hVal, mode };
            },
        };
    }
}

module.exports = { TuridBot, NeuralTuridModel, getMaxiTables };
