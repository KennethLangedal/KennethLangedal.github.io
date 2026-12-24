/* Training data for the shape network: sheets, and what they went on to score.

     python -m ziglang cc -O3 -march=native -o make_playouts make_playouts.c
     ./make_playouts <maxi-ev-v1.f32> <threads> <games> <seed> <out.bin>

   Games are finished by the exact Max-EV strategy. Three in four start with some
   random scoring decisions, so sheets that strong play would never reach (but a
   human might) are covered too; only sheets after the last random move are kept,
   which keeps the labels unbiased. */
#include "maxi.h"

typedef struct { uint32_t mask; uint8_t upper, banked; uint16_t remaining; } Record;

static const float *ev;
static int64_t games, next_game, written;
static uint64_t seed;
static FILE *out;
static pthread_mutex_t lock = PTHREAD_MUTEX_INITIALIZER;

static uint64_t rnd(uint64_t *s) {  /* splitmix64 */
    uint64_t z = *s += 0x9E3779B97F4A7C15ull;
    z = (z ^ z >> 30) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ z >> 27) * 0x94D049BB133111EBull;
    return z ^ z >> 31;
}
static int below(uint64_t *s, int n) { return (int)(((rnd(s) >> 32) * n) >> 32); }

static int roll_from(int node, uint64_t *s) {
    while (node < ROLL0) node = node_up[node][below(s, 6)];
    return node - ROLL0;
}

static void *work(void *unused) {
    enum { BUFFER = 1 << 16 };
    Turn *t = malloc(sizeof *t);
    Record *buf = malloc((BUFFER + CELLS) * sizeof *buf);
    int n = 0;
    (void)unused;
    for (int64_t g; (g = __atomic_fetch_add(&next_game, 1, __ATOMIC_RELAXED)) < games;) {
        uint64_t s = seed * 1000000007ull + (uint64_t)g * 0xD1B54A32D192ED03ull;
        const int random_turns = below(&s, 4) ? 1 + below(&s, 18) : 0;
        const int random_percent = (int[]){8, 20, 45, 100}[below(&s, 4)];
        int mask = 0, upper = 0, banked = 0, total = 0, total_at[CELLS];
        const int first = n;
        for (int turn = 0; turn < CELLS; turn++) {
            if (turn >= random_turns) {
                total_at[n - first] = total;
                buf[n++] = (Record){(uint32_t)mask, (uint8_t)upper, (uint8_t)banked, 0};
            }
            int k = 2 + banked, r = roll_from(0, &s), cell = -1;
            if (turn < random_turns && (turn == random_turns - 1 || below(&s, 100) < random_percent)) {
                k = below(&s, k + 1);
                for (int tries = 0; tries < 200 && cell < 0; tries++) {
                    const int c = below(&s, CELLS);
                    if (!(mask >> c & 1) && (points[r][c] || !below(&s, 3))) cell = c;
                }
                for (int c = 0; cell < 0; c++) if (!(mask >> c & 1)) cell = c;
            } else {
                solve_turn(t, ev, mask, upper, k);
                for (; t->go[k][r] > t->stop[k][r]; k--) r = roll_from(best_keep(t, r, k), &s);
                cell = t->cell[k][r];
            }
            const int p = points[r][cell];
            total += p;
            if (cell < 6) {
                if (upper < TARGET && upper + p >= TARGET) total += BONUS;
                upper = upper + p > TARGET ? TARGET : upper + p;
            }
            mask |= 1 << cell;
            banked = k;
        }
        for (int i = first; i < n; i++) buf[i].remaining = (uint16_t)(total - total_at[i - first]);
        if (n >= BUFFER || g >= games - 256) {
            pthread_mutex_lock(&lock);
            written += fwrite(buf, sizeof *buf, n, out);
            pthread_mutex_unlock(&lock);
            n = 0;
        }
    }
    pthread_mutex_lock(&lock);
    written += fwrite(buf, sizeof *buf, n, out);
    pthread_mutex_unlock(&lock);
    return 0;
}

int main(int argc, char **argv) {
    if (argc != 6) { fprintf(stderr, "usage: make_playouts <table> <threads> <games> <seed> <out>\n"); return 1; }
    init_maxi();
    ev = read_file(argv[1], block_offset[1 << 14] * 4);
    games = atoll(argv[3]);
    seed = strtoull(argv[4], 0, 10);
    if (!(out = fopen(argv[5], "wb"))) { perror(argv[5]); return 1; }
    run_threads(atoi(argv[2]), work);
    fclose(out);
    printf("%lld sheets\n", (long long)written);
    return 0;
}
