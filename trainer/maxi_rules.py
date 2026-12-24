"""Exact 6-dice Maxi Yatzy rules, canonical multiset indexing, and transition tables.

Matches `shared/rules.js` (`VARIANTS.maxi`) bit-for-bit:
- 6 dice, 6 faces -> 462 canonical sorted rolls (`mset_unrank(r, 6, 6)`)
- 462 canonical proper holds (0..5 dice kept)
- 20 scoring categories, Upper Bonus +100 at >= 84, banked rolls (`rollsPerTurn = 3`)
- Precomputed exact `T_HOLD_TO_ROLL[462, 462]` multinomial transition matrix
- Compact unique `(cell, score)` outcome index (~185 outcomes) for batched 1-turn DP
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from functools import lru_cache
from typing import Dict, List, Tuple

import numpy as np

N_DICE = 6
N_FACES = 6
N_CELLS = 20
ROLLS_PER_TURN = 3
BONUS_TARGET = 84
BONUS_POINTS = 100
UPPER_MASK = (1 << 6) - 1
FULL_MASK = (1 << N_CELLS) - 1

CELL_LABELS = [
    "Ones", "Twos", "Threes", "Fours", "Fives", "Sixes",
    "One Pair", "Two Pairs", "Three Pairs",
    "Three of a Kind", "Four of a Kind", "Five of a Kind",
    "Small Straight", "Large Straight", "Full Straight",
    "Full House", "Castle", "Tower",
    "Chance", "Maxi Yatzy",
]


def mset_count(faces: int, k: int) -> int:
    if k < 0:
        return 0
    if faces <= 0:
        return 1 if k == 0 else 0
    return math.comb(k + faces - 1, faces - 1)


def mset_unrank(rank: int, faces: int, k: int) -> Tuple[int, ...]:
    """Exact mirror of `msetUnrank()` in `shared/rules.js`."""
    counts = [0] * faces
    for f in range(faces - 1):
        v = 0
        while True:
            block = mset_count(faces - 1 - f, k - v)
            if rank < block:
                break
            rank -= block
            v += 1
        counts[f] = v
        k -= v
    counts[faces - 1] = k
    return tuple(counts)


def score_maxi_cell(cell_idx: int, counts: Tuple[int, ...]) -> int:
    """Exact mirror of `scoreCell()` for `VARIANTS.maxi` in `shared/rules.js`."""
    # 0..5: Ones..Sixes
    if cell_idx < 6:
        return counts[cell_idx] * (cell_idx + 1)

    # 6..8: One Pair, Two Pairs, Three Pairs
    if cell_idx in (6, 7, 8):
        need = cell_idx - 5
        taken = 0
        matched = 0
        for f in range(N_FACES - 1, -1, -1):
            if counts[f] >= 2:
                matched += 2 * (f + 1)
                taken += 1
                if taken == need:
                    return matched
        return 0

    # 9..11: Three / Four / Five of a Kind
    if cell_idx in (9, 10, 11):
        need = cell_idx - 6
        matched = 0
        for f in range(N_FACES):
            if counts[f] >= need:
                matched = need * (f + 1)
        return matched

    # 12: Small Straight (1-2-3-4-5 -> 15)
    if cell_idx == 12:
        return 15 if all(counts[f] >= 1 for f in range(0, 5)) else 0

    # 13: Large Straight (2-3-4-5-6 -> 20)
    if cell_idx == 13:
        return 20 if all(counts[f] >= 1 for f in range(1, 6)) else 0

    # 14: Full Straight (1-2-3-4-5-6 -> 21)
    if cell_idx == 14:
        return 21 if all(counts[f] >= 1 for f in range(0, 6)) else 0

    # 15: Full House (2 + 3, not exact in Maxi: >=2 and >=3 on distinct faces)
    if cell_idx == 15:
        best = 0
        for x in range(N_FACES):
            if counts[x] < 2:
                continue
            for y in range(N_FACES):
                if x == y or counts[y] < 3:
                    continue
                s = 2 * (x + 1) + 3 * (y + 1)
                if s > best:
                    best = s
        return best

    # 16: Castle (exact 3 + 3 on distinct faces)
    if cell_idx == 16:
        best = 0
        for x in range(N_FACES):
            if counts[x] != 3:
                continue
            for y in range(N_FACES):
                if x == y or counts[y] != 3:
                    continue
                s = 3 * (x + 1) + 3 * (y + 1)
                if s > best:
                    best = s
        return best

    # 17: Tower (exact 2 + 4 on distinct faces)
    if cell_idx == 17:
        best = 0
        for x in range(N_FACES):
            if counts[x] != 2:
                continue
            for y in range(N_FACES):
                if x == y or counts[y] != 4:
                    continue
                s = 2 * (x + 1) + 4 * (y + 1)
                if s > best:
                    best = s
        return best

    # 18: Chance (sum of all dice)
    if cell_idx == 18:
        return sum(counts[f] * (f + 1) for f in range(N_FACES))

    # 19: Maxi Yatzy (all 6 alike -> 100)
    if cell_idx == 19:
        return 100 if any(c == N_DICE for c in counts) else 0

    raise ValueError(f"Unknown cell index: {cell_idx}")


@dataclass(frozen=True)
class MaxiTables:
    n_rolls: int
    n_holds: int
    n_outcomes: int
    max_holds_per_roll: int

    roll_counts: np.ndarray          # [462, 6] int8
    hold_counts: np.ndarray          # [462, 6] int8 (k = 0..5 kept dice)
    score: np.ndarray                # [462, 20] int16

    # Transition matrix: T[h, r] = P(next_roll = r | hold = h)
    # Row 0 (hold = (0,0,0,0,0,0)) is the initial 6-dice roll distribution P0.
    t_hold_to_roll: np.ndarray       # [462, 462] float32
    p_initial_roll: np.ndarray       # [462] float32

    # For each roll r, indices of all valid proper holds h <= r (padded with repeat of first)
    roll_to_holds: np.ndarray        # [462, max_holds_per_roll] int32
    roll_hold_count: np.ndarray      # [462] int32

    # Compact unique (cell, score) outcomes across all 20 cells (~191 total)
    outcome_cell: np.ndarray         # [M] int32
    outcome_score: np.ndarray        # [M] int32
    outcome_is_upper: np.ndarray     # [M] bool
    roll_cell_to_outcome: np.ndarray # [462, 20] int32

    # Deduplicated sheet transitions (<= 56 total: 42 upper (cell,score) + 14 lower cells)
    # Lower cells do not modify `upper`, so all scores in a lower cell share the same
    # post-turn `(new_mask, new_upper, new_extra)` for `SheetEncoder`!
    n_sheet_trans: int
    sheet_trans_cell: np.ndarray     # [56] int32
    sheet_trans_upper_add: np.ndarray  # [56] int32 (0 for lower cells)
    outcome_to_sheet_trans: np.ndarray # [M] int32

    # Lookup dictionaries
    roll_id_by_counts: Dict[Tuple[int, ...], int]
    hold_id_by_counts: Dict[Tuple[int, ...], int]


@lru_cache(maxsize=1)
def build_maxi_tables() -> MaxiTables:
    n_rolls = mset_count(N_FACES, N_DICE)  # 462
    roll_counts_list: List[Tuple[int, ...]] = [
        mset_unrank(r, N_FACES, N_DICE) for r in range(n_rolls)
    ]
    roll_id_by_counts = {c: i for i, c in enumerate(roll_counts_list)}

    # All canonical proper holds (0..5 kept dice): sum_{k=0}^5 C(k+5, 5) = 462
    hold_counts_list: List[Tuple[int, ...]] = []
    for k in range(N_DICE):  # 0..5
        cnt_k = mset_count(N_FACES, k)
        for rank in range(cnt_k):
            hold_counts_list.append(mset_unrank(rank, N_FACES, k))
    n_holds = len(hold_counts_list)  # 462
    hold_id_by_counts = {c: i for i, c in enumerate(hold_counts_list)}

    # Score table [462, 20]
    score = np.zeros((n_rolls, N_CELLS), dtype=np.int16)
    for r, c in enumerate(roll_counts_list):
        for cell in range(N_CELLS):
            score[r, cell] = score_maxi_cell(cell, c)

    # Exact multinomial transition matrix T_HOLD_TO_ROLL[462, 462]
    fact = [math.factorial(i) for i in range(N_DICE + 1)]
    t_mat = np.zeros((n_holds, n_rolls), dtype=np.float64)
    for h_idx, h in enumerate(hold_counts_list):
        kept = sum(h)
        reroll = N_DICE - kept
        denom = float(N_FACES ** reroll)
        n_fact = fact[reroll]
        # Enumerate all multisets of size `reroll`
        for d_rank in range(mset_count(N_FACES, reroll)):
            delta = mset_unrank(d_rank, N_FACES, reroll)
            ways = n_fact
            for cnt in delta:
                ways //= fact[cnt]
            target = tuple(h[f] + delta[f] for f in range(N_FACES))
            r_idx = roll_id_by_counts[target]
            t_mat[h_idx, r_idx] = ways / denom

    # Verify exact probability normalization
    row_sums = t_mat.sum(axis=1)
    assert np.allclose(row_sums, 1.0, atol=1e-12), f"Transition rows do not sum to 1: {row_sums.min()}..{row_sums.max()}"

    # Valid proper subset holds for each roll
    roll_holds_lists: List[List[int]] = []
    for r_idx, rc in enumerate(roll_counts_list):
        valid: List[int] = []
        # Recursive generation of all sub-multisets h <= rc with sum(h) < N_DICE
        def gen(face: int, cur: List[int], kept: int) -> None:
            if face == N_FACES:
                if kept < N_DICE:
                    valid.append(hold_id_by_counts[tuple(cur)])
                return
            for v in range(rc[face] + 1):
                cur.append(v)
                gen(face + 1, cur, kept + v)
                cur.pop()
        gen(0, [], 0)
        roll_holds_lists.append(valid)

    max_holds = max(len(v) for v in roll_holds_lists)
    roll_to_holds = np.zeros((n_rolls, max_holds), dtype=np.int32)
    roll_hold_count = np.zeros(n_rolls, dtype=np.int32)
    for r_idx, valid in enumerate(roll_holds_lists):
        roll_hold_count[r_idx] = len(valid)
        roll_to_holds[r_idx, :len(valid)] = valid
        if len(valid) < max_holds:
            roll_to_holds[r_idx, len(valid):] = valid[0]

    # Unique (cell, score) outcomes
    outcome_list: List[Tuple[int, int]] = []
    outcome_map: Dict[Tuple[int, int], int] = {}
    roll_cell_to_outcome = np.zeros((n_rolls, N_CELLS), dtype=np.int32)
    for cell in range(N_CELLS):
        unique_scores = sorted(set(int(x) for x in score[:, cell]))
        for s in unique_scores:
            idx = len(outcome_list)
            outcome_list.append((cell, s))
            outcome_map[(cell, s)] = idx
    for r_idx in range(n_rolls):
        for cell in range(N_CELLS):
            roll_cell_to_outcome[r_idx, cell] = outcome_map[(cell, int(score[r_idx, cell]))]

    outcome_cell = np.array([c for c, _ in outcome_list], dtype=np.int32)
    outcome_score = np.array([s for _, s in outcome_list], dtype=np.int32)
    outcome_is_upper = outcome_cell < 6

    # Deduplicated sheet transitions: unique (cell, upper_add) pairs (42 upper + 14 lower = 56)
    sheet_trans_list: List[Tuple[int, int]] = []
    sheet_trans_map: Dict[Tuple[int, int], int] = {}
    outcome_to_sheet_trans = np.zeros(len(outcome_list), dtype=np.int32)
    for m_idx, (c, s) in enumerate(outcome_list):
        key = (c, s if c < 6 else 0)
        if key not in sheet_trans_map:
            sheet_trans_map[key] = len(sheet_trans_list)
            sheet_trans_list.append(key)
        outcome_to_sheet_trans[m_idx] = sheet_trans_map[key]

    sheet_trans_cell = np.array([c for c, _ in sheet_trans_list], dtype=np.int32)
    sheet_trans_upper_add = np.array([u for _, u in sheet_trans_list], dtype=np.int32)

    t_f32 = t_mat.astype(np.float32)
    return MaxiTables(
        n_rolls=n_rolls,
        n_holds=n_holds,
        n_outcomes=len(outcome_list),
        max_holds_per_roll=max_holds,
        roll_counts=np.array(roll_counts_list, dtype=np.int8),
        hold_counts=np.array(hold_counts_list, dtype=np.int8),
        score=score,
        t_hold_to_roll=t_f32,
        p_initial_roll=t_f32[0].copy(),
        roll_to_holds=roll_to_holds,
        roll_hold_count=roll_hold_count,
        outcome_cell=outcome_cell,
        outcome_score=outcome_score,
        outcome_is_upper=outcome_is_upper,
        roll_cell_to_outcome=roll_cell_to_outcome,
        n_sheet_trans=len(sheet_trans_list),
        sheet_trans_cell=sheet_trans_cell,
        sheet_trans_upper_add=sheet_trans_upper_add,
        outcome_to_sheet_trans=outcome_to_sheet_trans,
        roll_id_by_counts=roll_id_by_counts,
        hold_id_by_counts=hold_id_by_counts,
    )


def dice_to_roll_id(dice: List[int], tables: MaxiTables | None = None) -> int:
    if tables is None:
        tables = build_maxi_tables()
    counts = [0] * N_FACES
    for d in dice:
        counts[d - 1] += 1
    return tables.roll_id_by_counts[tuple(counts)]


def hold_id_to_dice_mask(dice: List[int], hold_id: int, tables: MaxiTables | None = None) -> List[bool]:
    """Convert a canonical hold multiset id into per-die boolean keep flags for concrete `dice`."""
    if tables is None:
        tables = build_maxi_tables()
    need = list(int(x) for x in tables.hold_counts[hold_id])
    held = [False] * len(dice)
    for i, d in enumerate(dice):
        f = d - 1
        if need[f] > 0:
            held[i] = True
            need[f] -= 1
    return held


if __name__ == "__main__":
    t = build_maxi_tables()
    print(
        f"MaxiTables built: rolls={t.n_rolls}, holds={t.n_holds}, "
        f"outcomes={t.n_outcomes}, max_holds_per_roll={t.max_holds_per_roll}"
    )
