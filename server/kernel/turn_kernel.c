/* SIMD kernel: solves four Maxi Yatzy turns at once, for any utility.

   The four turns share a set of open categories and differ only in what each
   (outcome, banked rolls) is worth. server/turn_kernel.js fills in the dice
   lattice and those values; this is the same recursion as `Turn` in
   server/maxi_exact.js, which the tests compare it against.

   Rebuild (any recent clang; `pip install ziglang` provides one):
     python -m ziglang cc -target wasm32-freestanding -O3 -msimd128 -nostdlib \
       -Wl,--no-entry -Wl,--strip-all -o server/kernel/turn_kernel.wasm server/kernel/turn_kernel.c */

#include <stdint.h>
#include <wasm_simd128.h>

#define NODES 924   /* 462 keeps, then 462 rolls */
#define ROLL0 462
#define LEVELS 44   /* banked rolls never exceed 38, plus the three of the turn */
#define OUTCOMES 256
#define EXPORT(name) __attribute__((export_name(#name))) name

static int16_t up[ROLL0 * 6], down[NODES * 6], down_start[NODES + 1];
static uint8_t roll_outcome[ROLL0 * 20], open_cells[20];
static v128_t leaf[LEVELS * OUTCOMES], start[LEVELS], w[NODES], best[NODES];

int16_t *EXPORT(up_ptr)(void) { return up; }
int16_t *EXPORT(down_ptr)(void) { return down; }
int16_t *EXPORT(down_start_ptr)(void) { return down_start; }
uint8_t *EXPORT(roll_outcome_ptr)(void) { return roll_outcome; }
uint8_t *EXPORT(open_cells_ptr)(void) { return open_cells; }
v128_t *EXPORT(leaf_ptr)(void) { return leaf; }
v128_t *EXPORT(start_ptr)(void) { return start; }

/* start[k] = value of a turn that has k rolls left after its first one. */
void EXPORT(solve)(int k_max, int n_open) {
    /* Divide rather than multiply by 1/6: the constant is not exact in single
       precision, and its error would build up over a whole game. */
    const v128_t six = wasm_f32x4_splat(6.0f);

    for (int k = 0; k <= k_max; k++) {
        const v128_t *lf = leaf + k * OUTCOMES;
        if (k)
            for (int i = 0; i < NODES; i++) {
                int s = down_start[i];
                const int e = down_start[i + 1];
                v128_t v = i < ROLL0 ? w[i] : best[down[s++]];
                for (; s < e; s++) v = wasm_f32x4_pmax(v, best[down[s]]);
                best[i] = v;
            }
        for (int r = 0; r < ROLL0; r++) {
            const uint8_t *oc = roll_outcome + r * 20;
            v128_t v = lf[oc[open_cells[0]]];
            for (int i = 1; i < n_open; i++) v = wasm_f32x4_pmax(v, lf[oc[open_cells[i]]]);
            w[ROLL0 + r] = k ? wasm_f32x4_pmax(v, best[ROLL0 + r]) : v;
        }
        for (int i = ROLL0 - 1; i >= 0; i--) {
            const int16_t *u = up + i * 6;
            const v128_t sum = wasm_f32x4_add(
                wasm_f32x4_add(wasm_f32x4_add(w[u[0]], w[u[1]]), wasm_f32x4_add(w[u[2]], w[u[3]])),
                wasm_f32x4_add(w[u[4]], w[u[5]]));
            w[i] = wasm_f32x4_div(sum, six);
        }
        start[k] = w[0];
    }
}
