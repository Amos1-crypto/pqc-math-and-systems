import random


def gf2_gauss_solve(matrix_rows: list[int], rhs: list[int], n_bits: int) -> int | None:
    """Solve A * k = b over GF(2) using bitmask Gaussian elimination."""
    rows = [ (matrix_rows[i] << 1) | rhs[i] for i in range(len(matrix_rows)) ]
    pivot_row = 0
    pivots: dict[int, int] = {}

    for col in range(n_bits - 1, -1, -1):
        sel = next((r for r in range(pivot_row, len(rows)) if (rows[r] >> (col + 1)) & 1), None)
        if sel is None:
            continue
        rows[pivot_row], rows[sel] = rows[sel], rows[pivot_row]
        for r in range(len(rows)):
            if r != pivot_row and ((rows[r] >> (col + 1)) & 1):
                rows[r] ^= rows[pivot_row]
        pivots[col] = pivot_row
        pivot_row += 1

    key = 0
    for col, r in pivots.items():
        if rows[r] & 1:
            key |= (1 << col)
    return key


def linear_layer(state: int, n_bits: int = 8) -> int:
    """Purely GF(2)-linear mixing layer (analogous to Clifford gates)."""
    rot1 = ((state << 1) | (state >> (n_bits - 1))) & ((1 << n_bits) - 1)
    rot3 = ((state << 3) | (state >> (n_bits - 3))) & ((1 << n_bits) - 1)
    return state ^ rot1 ^ rot3


# 4-bit non-linear S-box (analogous to adding a non-Clifford T gate)
SBOX_4 = [0xE, 0x4, 0xD, 0x1, 0x2, 0xF, 0xB, 0x8, 0x3, 0xA, 0x6, 0xC, 0x5, 0x9, 0x0, 0x7]


def apply_sbox_8bit(state: int) -> int:
    hi = SBOX_4[(state >> 4) & 0xF]
    lo = SBOX_4[state & 0xF]
    return (hi << 4) | lo


if __name__ == "__main__":
    secret_key = 0b10110110  # 8-bit secret key

    # 1. Purely linear cipher: C = Linear(P) ^ K
    # Attacker only needs a single known plaintext/ciphertext pair (or linear system)
    p_sample = 0b01011001
    c_linear = linear_layer(p_sample) ^ secret_key
    recovered_key = c_linear ^ linear_layer(p_sample)
    print(f"Secret key:           {secret_key:08b}")
    print(f"Linear cipher broken: {recovered_key:08b} (exact match: {recovered_key == secret_key})")

    # 2. Add a non-linear S-box round: C = SBox(Linear(P) ^ K1) ^ K2
    # Pure GF(2) linear equations no longer hold directly across the S-box boundary!
    c_nonlinear = apply_sbox_8bit(linear_layer(p_sample) ^ secret_key)
    print(f"Non-linear ciphertext:{c_nonlinear:08b} -> GF(2) linearity broken!")
