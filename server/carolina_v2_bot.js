'use strict';

/* Zero-dependency Node.js inference engine for CaROLINa v2:
   EV-Opening -> Mean-Aligned 4-Head Cross-Attention Residual Max-Win Solver.

   Mirrors `trainer/carolina_v2/model.py` bit-for-bit:
   - Plays exact ~492.5-EV (`TuridSheetEncoder.ev_head`) during opening turns
     where `openCells > switch_open[K]`
   - Switches cleanly to Mean-Aligned `P_dist` + 4-head Query Cross-Attention
     Opponent Tower + Residual Win Head for the mid/late Max-Win phase
   - Exact integer finished-opponent step handling & exact terminal `delta = 0` */

const fs = require('node:fs');
const path = require('node:path');
const { getMaxiTables } = require('./turid_bot.js');

const N_CELLS = 20;
const BONUS_TARGET = 84;
const BONUS_POINTS = 100;
const FULL_MASK = (1 << N_CELLS) - 1;
const BIN_STEP = 5;
const MAX_SCORE = 650;
const N_BINS = MAX_SCORE / BIN_STEP + 1; // 131
const SHEET_FEAT_DIM = 37;
const FILM_CTX_DIM = 17;
const ATTN_HEADS = 4;
const ATTN_DIM = 64;
const SCALAR_CTX_DIM = 14;
const LOG1P_15 = Math.log1p(15.0);
const PROFILE_OFFSETS = [-150, -100, -60, -30, -15, 0, 15, 30, 60, 100, 150];
const HARD_CELLS = [11, 14, 16, 17, 19];
const BAILOUT_CELLS = [0, 1, 6, 18];
const DEFAULT_WEIGHTS_PATH = path.join(__dirname, 'carolina_v2_weights.bin');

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

function buildSheetFeatures(mask, upper, extra) {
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

class NeuralCarolinaV2Model {
    constructor(manifest, tensors) {
        this.manifest = manifest;
        this.cfg = manifest.config;
        this.t = tensors;
        this.tables = getMaxiTables();
        this.switchOpen = {};
        const rawSw = this.cfg.switch_open || { '2': 11, '3': 13, '4': 15, '5': 16 };
        for (const [k, v] of Object.entries(rawSw)) this.switchOpen[Number(k)] = Number(v);
    }

    static loadFromFile(filePath) {
        const buf = fs.readFileSync(filePath);
        const headerLen = buf.readUInt32LE(0);
        const manifest = JSON.parse(buf.subarray(4, 4 + headerLen).toString('utf8'));
        if (manifest.format !== 'carolina-v2-net-v1') {
            throw new Error(`Unsupported CaROLINa v2 format: ${manifest.format}`);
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
        return new NeuralCarolinaV2Model(manifest, tensors);
    }

    shouldPlayEV(openCells, kPlayers) {
        if (kPlayers <= 1) return true;
        const k = clamp(kPlayers, 2, 5);
        const th = this.switchOpen[k] !== undefined ? this.switchOpen[k] : 12;
        return openCells > th;
    }

    encodeSheet(mask, upper, extra, needDist = true) {
        const t = this.t;
        const H = this.cfg.hidden_dim;
        const E = this.cfg.embed_dim;
        const DH = this.cfg.dist_hidden;
        const nBlocks = this.cfg.n_blocks;

        const feats = buildSheetFeatures(mask, upper, extra);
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
            for (let i = 0; i < H; i++) z[i] = z[i] * (1.0 + 0.5 * Math.tanh(gb[i])) + gb[H + i];
            const z2 = linear(z, t[p + 'fc2.weight'], t[p + 'fc2.bias'], H, H);
            layerNormInPlace(z2, t[p + 'ln2.weight'], t[p + 'ln2.bias']);
            for (let i = 0; i < H; i++) h[i] = h[i] + z2[i];
            siluInPlace(h);
        }

        const embed = linear(h, t['encoder.embed_head.weight'], t['encoder.embed_head.bias'], E, H);
        siluInPlace(embed);

        let ev = 0.0;
        let probs = null;
        if (mask === FULL_MASK) {
            if (needDist) {
                probs = new Float32Array(N_BINS);
                probs[0] = 1.0;
            }
            ev = 0.0;
        } else {
            const ew = t['encoder.ev_head.weight'];
            ev = t['encoder.ev_head.bias'][0];
            for (let i = 0; i < E; i++) ev += ew[i] * embed[i];
            if (needDist) {
                const dh = linear(h, t['encoder.dist_fc1.weight'], t['encoder.dist_fc1.bias'], DH, H);
                layerNormInPlace(dh, t['encoder.dist_ln1.weight'], t['encoder.dist_ln1.bias']);
                siluInPlace(dh);
                const logits = linear(dh, t['encoder.dist_out.weight'], t['encoder.dist_out.bias'], N_BINS, DH);
                probs = softmax(logits);
            }
        }
        return { embed, probs, ev };
    }

    encodeOpponents(opponents) {
        const t = this.t;
        const E = this.cfg.embed_dim;
        const O = this.cfg.opp_dim;
        const atoms = this.tables.atoms;
        const nOpps = opponents.length;

        const activeF = new Float32Array(N_BINS).fill(1.0);
        const activeG = new Float32Array(N_BINS).fill(1.0);
        let finMax = -1.0;
        let finMaxCnt = 0.0;
        let hasActive = false;
        let maxOppExp = -1e9;
        let sumOppOpen = 0;
        let maxOppOpen = 0;

        const oppKs = new Array(nOpps);
        const oppVs = new Array(nOpps);

        for (let j = 0; j < nOpps; j++) {
            const opp = opponents[j];
            const oppTotal = opp.score + opp.bonus;
            const oppUpper = Math.min(opp.upper, BONUS_TARGET);
            const isFin = opp.mask === FULL_MASK;
            const { embed, probs, ev } = this.encodeSheet(opp.mask, oppUpper, opp.extra, true);

            let distEv = 0.0;
            for (let b = 0; b < N_BINS; b++) distEv += probs[b] * atoms[b];
            let oppVar = 0.0;
            for (let b = 0; b < N_BINS; b++) {
                const d = atoms[b] - distEv;
                oppVar += probs[b] * d * d;
            }
            const oppStd = isFin ? 0.0 : Math.sqrt(Math.max(0.0, oppVar) + 1e-4);
            const oppExp = oppTotal + ev;
            if (oppExp > maxOppExp) maxOppExp = oppExp;

            let openCnt = 0;
            for (let c = 0; c < N_CELLS; c++) if (((opp.mask >>> c) & 1) === 0) openCnt++;
            sumOppOpen += openCnt;
            if (openCnt > maxOppOpen) maxOppOpen = openCnt;

            if (isFin) {
                if (oppTotal > finMax) {
                    finMax = oppTotal;
                    finMaxCnt = 1.0;
                } else if (oppTotal === finMax) {
                    finMaxCnt += 1.0;
                }
            } else {
                hasActive = true;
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
            }

            const oppIn = new Float32Array(E + 4);
            oppIn.set(embed, 0);
            oppIn[E] = oppTotal / 500.0;
            oppIn[E + 1] = oppExp / 500.0;
            oppIn[E + 2] = openCnt / 20.0;
            oppIn[E + 3] = oppStd / 100.0;

            let oh = linear(oppIn, t['opp_fc1.weight'], t['opp_fc1.bias'], O, E + 4);
            layerNormInPlace(oh, t['opp_ln1.weight'], t['opp_ln1.bias']);
            siluInPlace(oh);
            oh = linear(oh, t['opp_fc2.weight'], t['opp_fc2.bias'], O, O);
            layerNormInPlace(oh, t['opp_ln2.weight'], t['opp_ln2.bias']);
            siluInPlace(oh);

            oppKs[j] = linear(oh, t['k_proj.weight'], t['k_proj.bias'], ATTN_DIM, O);
            oppVs[j] = linear(oh, t['v_proj.weight'], t['v_proj.bias'], O, O);
        }

        const gM = new Float32Array(N_BINS);
        for (let b = 0; b < N_BINS; b++) {
            gM[b] = finMax >= 0.0 ? (atoms[b] >= finMax - 1e-4 ? activeG[b] : 0.0) : activeG[b];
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
        if (!hasActive && finMax >= 0.0) {
            muM = finMax;
            stdM = 0.0;
        }

        return {
            activeF,
            activeG,
            finMax,
            finMaxCnt,
            muM,
            stdM,
            maxOppExp,
            meanOppOpen: sumOppOpen / Math.max(1, nOpps),
            maxOppOpen,
            nOpps,
            oppKs,
            oppVs,
        };
    }

    evaluateLeafFromSheet(sheetEnc, newMask, newScore, oppCtx, useResidual = true) {
        const atoms = this.tables.atoms;
        const probs = sheetEnc.probs;
        const isTerm = newMask === FULL_MASK;
        const { activeF, activeG, finMax, finMaxCnt } = oppCtx;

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
        if (!useResidual || isTerm) return pDist;

        const t = this.t;
        const E = this.cfg.embed_dim;
        const O = this.cfg.opp_dim;
        const R = this.cfg.res_dim;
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

        // 4-head Query Cross-Attention over opponents
        const qIn = new Float32Array(E + 4);
        qIn.set(sheetEnc.embed, 0);
        qIn[E] = newScore / 500.0;
        qIn[E + 1] = myExp / 500.0;
        qIn[E + 2] = myOpen / 20.0;
        qIn[E + 3] = myStd / 100.0;
        const q = linear(qIn, t['q_proj.weight'], t['q_proj.bias'], ATTN_DIM, E + 4);

        const K = oppCtx.nOpps;
        const headK = ATTN_DIM / ATTN_HEADS;
        const headV = O / ATTN_HEADS;
        const invSqrtDk = 1.0 / Math.sqrt(headK);
        const oppCtxVec = new Float32Array(O);

        for (let h = 0; h < ATTN_HEADS; h++) {
            const kOff = h * headK;
            const vOff = h * headV;
            const scores = new Float32Array(K);
            let maxS = -Infinity;
            for (let j = 0; j < K; j++) {
                const kj = oppCtx.oppKs[j];
                let dot = 0.0;
                for (let d = 0; d < headK; d++) dot += q[kOff + d] * kj[kOff + d];
                const sc = dot * invSqrtDk;
                scores[j] = sc;
                if (sc > maxS) maxS = sc;
            }
            let sumExp = 0.0;
            for (let j = 0; j < K; j++) {
                scores[j] = Math.exp(scores[j] - maxS);
                sumExp += scores[j];
            }
            const invSum = 1.0 / sumExp;
            for (let j = 0; j < K; j++) {
                const w = scores[j] * invSum;
                const vj = oppCtx.oppVs[j];
                for (let d = 0; d < headV; d++) oppCtxVec[vOff + d] += w * vj[vOff + d];
            }
        }

        const pClamped = clamp(pDist, 1e-5, 1.0 - 1e-5);
        const logitPrior = Math.log(pClamped / (1.0 - pClamped));

        const inDim = E + O + SCALAR_CTX_DIM;
        const resIn = new Float32Array(inDim);
        resIn.set(sheetEnc.embed, 0);
        resIn.set(oppCtxVec, E);
        let idx = E + O;
        resIn[idx++] = clamp(logitPrior, -8.0, 8.0) / 4.0;
        resIn[idx++] = pDist;
        resIn[idx++] = slope30;
        resIn[idx++] = curv60;
        resIn[idx++] = curv100;
        resIn[idx++] = clamp((myExp - oppCtx.muM) / 100.0, -4.0, 4.0);
        resIn[idx++] = clamp((myExp - oppCtx.maxOppExp) / 100.0, -4.0, 4.0);
        resIn[idx++] = myStd / 100.0;
        resIn[idx++] = oppCtx.stdM / 100.0;
        resIn[idx++] = myOpen / 20.0;
        resIn[idx++] = oppCtx.maxOppOpen / 20.0;
        resIn[idx++] = (myOpen - oppCtx.meanOppOpen) / 20.0;
        resIn[idx++] = (K - 1.0) / 3.0;
        resIn[idx++] = profU[5];

        let rh = linear(resIn, t['res_fc1.weight'], t['res_fc1.bias'], R, inDim);
        layerNormInPlace(rh, t['res_ln1.weight'], t['res_ln1.bias']);
        siluInPlace(rh);
        rh = linear(rh, t['res_fc2.weight'], t['res_fc2.bias'], R, R);
        layerNormInPlace(rh, t['res_ln2.weight'], t['res_ln2.bias']);
        siluInPlace(rh);

        let delta = t['res_out.bias'][0];
        const rw = t['res_out.weight'];
        for (let i = 0; i < R; i++) delta += rw[i] * rh[i];
        delta = clamp(delta, -6.0, 6.0);
        return 1.0 / (1.0 + Math.exp(-(logitPrior + delta)));
    }
}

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
                const v = leafVals[kOff + rollCellToOutcome[rcOff + c]];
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

class CarolinaV2Bot {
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
                this.model = NeuralCarolinaV2Model.loadFromFile(this.weightsPath);
                this.loadedMtime = stat.mtimeMs;
            }
        } catch {
            // Weights file not exported yet
        }
    }

    get mode() {
        this.reloadIfNeeded();
        return this.model ? 'carolina-v2-ev-to-maxwin' : 'carolina-v2-unloaded';
    }

    planTurn(room, seatIndex) {
        this.reloadIfNeeded();
        if (!this.model) {
            const { MaxiWinBot } = require('./bot.js');
            return new MaxiWinBot().planTurn(room, seatIndex);
        }
        const T = getMaxiTables();
        const me = room.players[seatIndex];
        const myMask = me.mask;
        const myUpper = me.upper;
        const myTotal = me.score + me.bonus;
        const rMax = Math.min(20, Math.max(1, room.rolls + (room.rolled ? 1 : 0)));
        const opponents = room.players.filter((_, i) => i !== seatIndex);

        let openCells = 0;
        for (let c = 0; c < N_CELLS; c++) if (((myMask >>> c) & 1) === 0) openCells++;

        const nOut = T.nOutcomes;
        const leafVals = new Float32Array(rMax * nOut);
        leafVals.fill(-1e9);

        const useEVPhase = opponents.length === 0 || this.model.shouldPlayEV(openCells, room.players.length);
        if (useEVPhase) {
            const evCache = new Float32Array(rMax * T.nSheetTrans);
            for (let st = 0; st < T.nSheetTrans; st++) {
                const c = T.sheetTransCell[st];
                if ((myMask >>> c) & 1) continue;
                const newMask = myMask | (1 << c);
                const newUpper = Math.min(BONUS_TARGET, myUpper + T.sheetTransUpperAdd[st]);
                for (let k = 0; k < rMax; k++) {
                    const extra = newMask === FULL_MASK ? 0 : k;
                    evCache[k * T.nSheetTrans + st] = this.model.encodeSheet(newMask, newUpper, extra, false).ev;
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
            const oppCtx = this.model.encodeOpponents(opponents);
            const sheetEncCache = new Array(rMax * T.nSheetTrans);
            for (let st = 0; st < T.nSheetTrans; st++) {
                const c = T.sheetTransCell[st];
                if ((myMask >>> c) & 1) continue;
                const newMask = myMask | (1 << c);
                const newUpper = Math.min(BONUS_TARGET, myUpper + T.sheetTransUpperAdd[st]);
                if (newMask === FULL_MASK) {
                    const enc = this.model.encodeSheet(newMask, newUpper, 0, true);
                    for (let k = 0; k < rMax; k++) sheetEncCache[k * T.nSheetTrans + st] = enc;
                } else {
                    for (let k = 0; k < rMax; k++) {
                        sheetEncCache[k * T.nSheetTrans + st] = this.model.encodeSheet(newMask, newUpper, k, true);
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
        }

        const dp = solveTurnDP(leafVals, myMask, rMax);
        const phase = useEVPhase ? 'ev-opening' : 'maxwin-endgame';
        return {
            mode: this.mode,
            phase,
            decide(dice, rollsLeft) {
                const k = clamp(rollsLeft, 0, rMax - 1);
                const r = T.rules.rollId(dice);
                const sVal = dp.scoreVal[k][r];
                const hVal = k > 0 ? dp.bestHoldVal[k][r] : -1e9;
                if (k === 0 || sVal >= hVal) {
                    return { type: 'score', cell: dp.bestCell[k][r], value: sVal, mode: phase };
                }
                const holdId = dp.bestHoldId[k][r];
                return { type: 'hold', held: holdIdToDiceMask(dice, holdId), holdId, value: hVal, mode: phase };
            },
        };
    }
}

module.exports = { CarolinaV2Bot, NeuralCarolinaV2Model };
