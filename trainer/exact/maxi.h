/* Maxi Yatzy for the native training tools: rules, dice lattice, state numbering.

   Mirrors shared/rules.js and server/maxi_exact.js (same roll ids, same table
   layout). train_shape.py checks one against the other: playouts written by
   make_playouts.c must average to the table built by tools/build_maxi_table.js. */
#pragma once
#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum { CELLS = 20, FULL = (1 << 20) - 1, NODES = 924, ROLL0 = 462, ROLLS = 462, TARGET = 84, BONUS = 100, MAX_LEVELS = 44 };

/* Nodes 0..461 are kept dice (0..5 of them, by size), 462.. are full rolls. */
static int8_t node_count[NODES][6];
static int16_t node_up[NODES][6], node_down[NODES][6], node_of_key[117649];
static uint8_t node_downs[NODES];
static int16_t points[ROLLS][CELLS];

static int16_t n_class[64], class_of[64][TARGET + 1], class_upper[64][TARGET + 2];
static int64_t inner_offset[15][65], block_offset[(1 << 14) + 1];

static inline int popcount(unsigned x) { return __builtin_popcount(x); }

static int multisets(int faces, int dice) {
    long r = 1;
    for (int i = 1; i < faces; i++) r = r * (dice + i) / i;
    return (int)r;
}

static void unrank(int rank, int dice, int8_t *c) {
    for (int f = 0; f < 5; f++) {
        int v = 0;
        for (int block; rank >= (block = multisets(5 - f, dice - v)); v++) rank -= block;
        c[f] = (int8_t)v;
        dice -= v;
    }
    c[5] = (int8_t)dice;
}

static int key_of(const int8_t *c) {
    int k = 0;
    for (int f = 0; f < 6; f++) k = k * 7 + c[f];
    return k;
}

static int two_groups(const int8_t *c, int a, int b, int exact) {
    int best = 0;
    for (int x = 0; x < 6; x++)
        for (int y = 0; y < 6; y++) {
            const int ok = x != y && (exact ? c[x] == a && c[y] == b : c[x] >= a && c[y] >= b);
            const int s = a * (x + 1) + b * (y + 1);
            if (ok && s > best) best = s;
        }
    return best;
}

static int score(int cell, const int8_t *c) {
    int s = 0;
    if (cell < 6) return c[cell] * (cell + 1);
    if (cell <= 8) {
        int need = cell - 5;
        for (int f = 5; f >= 0 && need; f--) if (c[f] >= 2) { s += 2 * (f + 1); need--; }
        return need ? 0 : s;
    }
    if (cell <= 11) {
        for (int f = 5; f >= 0; f--) if (c[f] >= cell - 6) return (cell - 6) * (f + 1);
        return 0;
    }
    if (cell <= 14) {
        for (int f = cell == 13; f < (cell == 12 ? 5 : 6); f++) { if (!c[f]) return 0; s += f + 1; }
        return s;
    }
    if (cell <= 17) return two_groups(c, cell == 16 ? 3 : 2, cell == 17 ? 4 : 3, cell != 15);
    for (int f = 0; f < 6; f++) { s += c[f] * (f + 1); if (cell == 19 && c[f] == 6) return 100; }
    return cell == 18 ? s : 0;
}

static void init_maxi(void) {
    int id = 0;
    memset(node_of_key, -1, sizeof node_of_key);
    for (int dice = 0; dice <= 6; dice++)
        for (int r = 0; r < multisets(6, dice); r++, id++) {
            unrank(r, dice, node_count[id]);
            node_of_key[key_of(node_count[id])] = (int16_t)id;
        }
    for (int i = 0; i < NODES; i++) {
        int8_t c[6];
        memcpy(c, node_count[i], 6);
        for (int f = 0; f < 6; f++) {
            if (i < ROLL0) { c[f]++; node_up[i][f] = node_of_key[key_of(c)]; c[f]--; }
            if (c[f] > 0) { c[f]--; node_down[i][node_downs[i]++] = node_of_key[key_of(c)]; c[f]++; }
        }
    }
    for (int r = 0; r < ROLLS; r++) for (int c = 0; c < CELLS; c++) points[r][c] = (int16_t)score(c, node_count[ROLL0 + r]);

    /* Reachable upper sums; those that can no longer earn the bonus share a class. */
    for (int um = 0; um < 64; um++) {
        uint8_t reach[TARGET + 1] = {1};
        int left = 0, dead = -1;
        for (int f = 0; f < 6; f++) {
            if (!(um >> f & 1)) { left += 6 * (f + 1); continue; }
            uint8_t next[TARGET + 1] = {0};
            for (int u = 0; u <= TARGET; u++) if (reach[u]) for (int q = 0; q <= 6; q++) next[u + q * (f + 1) > TARGET ? TARGET : u + q * (f + 1)] = 1;
            memcpy(reach, next, sizeof reach);
        }
        for (int u = 0; u <= TARGET; u++) {
            class_of[um][u] = -1;
            if (!reach[u]) continue;
            if (u + left < TARGET && dead >= 0) { class_of[um][u] = (int16_t)dead; continue; }
            if (u + left < TARGET) dead = n_class[um];
            class_upper[um][n_class[um]] = (int16_t)u;
            class_of[um][u] = n_class[um]++;
        }
    }
    for (int nl = 0; nl <= 14; nl++)
        for (int um = 0; um < 64; um++) inner_offset[nl][um + 1] = inner_offset[nl][um] + (int64_t)n_class[um] * (2 * (nl + popcount(um)) + 1);
    for (int L = 0; L < 1 << 14; L++) block_offset[L + 1] = block_offset[L] + inner_offset[popcount(L)][64];
}

/* Table position of a sheet with no banked rolls; 2 * filled + 1 values follow. */
static inline int64_t row_index(int mask, int upper) {
    const int um = mask & 63, L = mask >> 6, nl = popcount(L);
    return block_offset[L] + inner_offset[nl][um] + (int64_t)class_of[um][upper > TARGET ? TARGET : upper] * (2 * popcount(mask) + 1);
}

static void *read_file(const char *path, int64_t bytes) {
    FILE *f = fopen(path, "rb");
    char *p = malloc(bytes);
    int64_t at = 0;
    if (f && p) for (size_t n; at < bytes && (n = fread(p + at, 1, bytes - at < 1 << 28 ? bytes - at : 1 << 28, f)) > 0;) at += n;
    if (at != bytes) { fprintf(stderr, "cannot read %s\n", path); exit(1); }
    fclose(f);
    return p;
}

static void run_threads(int n, void *(*work)(void *)) {
    pthread_t *t = malloc(n * sizeof *t);
    for (int i = 0; i < n; i++) pthread_create(&t[i], 0, work, 0);
    for (int i = 0; i < n; i++) pthread_join(t[i], 0);
    free(t);
}

/* One turn under the Max-EV strategy. `stop` / `cell` / `go` answer, for each
   number of rolls left: best value of scoring now, where, and value of rolling on. */
typedef struct {
    double w[MAX_LEVELS][NODES], stop[MAX_LEVELS][ROLLS], go[MAX_LEVELS][ROLLS];
    uint8_t cell[MAX_LEVELS][ROLLS];
} Turn;

static void solve_turn(Turn *t, const float *ev, int mask, int upper, int k_max) {
    double best[NODES];
    int64_t at[CELLS][7];
    int open[CELLS], n = 0;
    for (int c = 0; c < CELLS; c++) {
        if (mask >> c & 1) continue;
        open[n++] = c;
        for (int q = 0; q < (c < 6 ? 7 : 1); q++) at[c][q] = row_index(mask | 1 << c, c < 6 ? upper + q * (c + 1) : upper);
    }
    for (int k = 0; k <= k_max; k++) {
        double *w = t->w[k];
        for (int i = 0; k && i < NODES; i++) {
            best[i] = i < ROLL0 ? t->w[k - 1][i] : -1e9;
            for (int d = 0; d < node_downs[i]; d++) if (best[node_down[i][d]] > best[i]) best[i] = best[node_down[i][d]];
        }
        for (int r = 0; r < ROLLS; r++) {
            t->stop[k][r] = -1e9;
            for (int i = 0; i < n; i++) {
                const int c = open[i], p = points[r][c];
                const int bonus = c < 6 && upper < TARGET && upper + p >= TARGET ? BONUS : 0;
                const double v = p + bonus + ev[at[c][c < 6 ? node_count[ROLL0 + r][c] : 0] + k];
                if (v > t->stop[k][r]) { t->stop[k][r] = v; t->cell[k][r] = (uint8_t)c; }
            }
            t->go[k][r] = k ? best[ROLL0 + r] : -1e9;
            w[ROLL0 + r] = t->go[k][r] > t->stop[k][r] ? t->go[k][r] : t->stop[k][r];
        }
        for (int i = ROLL0 - 1; i >= 0; i--) {
            double s = 0;
            for (int f = 0; f < 6; f++) s += w[node_up[i][f]];
            w[i] = s / 6;
        }
    }
}

/* Dice kept when rolling on from roll `r` with `k` rolls left: a sub-multiset of
   the roll whose value is the one solve_turn() found to be best. */
static int best_keep(const Turn *t, int r, int k) {
    int16_t stack[NODES];
    uint8_t seen[NODES] = {0};
    int top = 0;
    stack[top++] = (int16_t)(ROLL0 + r);
    while (top) {
        const int i = stack[--top];
        if (i < ROLL0 && t->w[k - 1][i] == t->go[k][r]) return i;
        for (int d = 0; d < node_downs[i]; d++) {
            const int j = node_down[i][d];
            if (!seen[j]) { seen[j] = 1; stack[top++] = (int16_t)j; }
        }
    }
    abort();
}
