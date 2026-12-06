"""Explicit matrix-based Hungarian (Kuhn-Munkres) solver with König line covering.

Strictly avoids black-box assignment solvers (e.g., scipy.optimize.linear_sum_assignment)
so every reduction, minimum line cover, and matrix adjustment step is auditable.
"""

from __future__ import annotations

from collections import deque
import numpy as np

from .models import HungarianIterationTrace, HungarianTrace


def _maximum_bipartite_matching(zero_mask: np.ndarray) -> tuple[list[int], list[int]]:
    """Find a maximum matching on zero positions, prioritizing rows/cols with fewest zeros."""
    n = zero_mask.shape[0]
    row_zeros = [int(np.sum(zero_mask[r])) for r in range(n)]
    col_zeros = [int(np.sum(zero_mask[:, c])) for c in range(n)]

    row_order = sorted(range(n), key=lambda r: (row_zeros[r], r))
    adj: list[list[int]] = [
        sorted((c for c in range(n) if zero_mask[r, c]), key=lambda c: (col_zeros[c], c))
        for r in range(n)
    ]

    row_match = [-1] * n
    col_match = [-1] * n

    # Greedy initialization following fewest-zero priority.
    for r in row_order:
        for c in adj[r]:
            if col_match[c] == -1:
                row_match[r] = c
                col_match[c] = r
                break

    def _augment(r: int, visited_cols: list[bool]) -> bool:
        for c in adj[r]:
            if not visited_cols[c]:
                visited_cols[c] = True
                prev_r = col_match[c]
                if prev_r == -1 or _augment(prev_r, visited_cols):
                    row_match[r] = c
                    col_match[c] = r
                    return True
        return False

    # Augment remaining unmatched rows to guarantee strictly maximum matching.
    for r in row_order:
        if row_match[r] == -1:
            _augment(r, [False] * n)

    return row_match, col_match


def minimum_line_cover(
    zero_mask: np.ndarray,
) -> tuple[list[int], list[int], int, list[int]]:
    """Compute exact minimum line cover via König's theorem.

    Returns:
        covered_rows: indices of covered rows
        covered_cols: indices of covered columns
        num_lines: minimum number of lines L covering all zeros
        row_match: matching array where row_match[r] = c (or -1 if unmatched)
    """
    n = zero_mask.shape[0]
    row_match, col_match = _maximum_bipartite_matching(zero_mask)
    matched_count = sum(1 for c in row_match if c != -1)

    if matched_count == n:
        return list(range(n)), [], n, row_match

    marked_rows: set[int] = {r for r in range(n) if row_match[r] == -1}
    marked_cols: set[int] = set()
    queue: deque[int] = deque(marked_rows)

    while queue:
        r = queue.popleft()
        for c in range(n):
            if zero_mask[r, c] and c not in marked_cols and row_match[r] != c:
                marked_cols.add(c)
                matched_r = col_match[c]
                if matched_r != -1 and matched_r not in marked_rows:
                    marked_rows.add(matched_r)
                    queue.append(matched_r)

    covered_rows = [r for r in range(n) if r not in marked_rows]
    covered_cols = sorted(marked_cols)
    num_lines = len(covered_rows) + len(covered_cols)
    return covered_rows, covered_cols, num_lines, row_match


def explicit_hungarian_solver(
    cost_matrix: np.ndarray,
    tol: float = 1e-9,
) -> tuple[list[tuple[int, int]], HungarianTrace]:
    """Solve an X x X assignment problem explicitly and return assignments + audit trace."""
    pt = np.asarray(cost_matrix, dtype=float)
    if pt.ndim != 2 or pt.shape[0] != pt.shape[1] or pt.shape[0] == 0:
        raise ValueError(
            f"Matriks biaya harus berupa matriks persegi non-kosong X x X, ditemukan shape={pt.shape}."
        )

    x_size = pt.shape[0]
    eps = max(tol, 1e-11 * max(1.0, float(np.max(np.abs(pt)))))
    m = pt.copy()

    # Step 1: Row Reduction
    row_minima = np.min(m, axis=1)
    m = m - row_minima[:, None]
    m[np.abs(m) <= eps] = 0.0
    row_reduced = m.copy()

    # Step 2: Column Reduction
    col_minima = np.min(m, axis=0)
    m = m - col_minima[None, :]
    m[np.abs(m) <= eps] = 0.0
    col_reduced = m.copy()

    # Step 3 & 4: Minimum Line Covering and Matrix Adjustment Loop
    iterations: list[HungarianIterationTrace] = []
    max_iters = x_size * x_size * 4 + 100
    final_row_match: list[int] = []

    for it in range(1, max_iters + 1):
        zero_mask = np.abs(m) <= eps
        covered_rows, covered_cols, num_lines, row_match = minimum_line_cover(zero_mask)

        if num_lines == x_size:
            iterations.append(
                HungarianIterationTrace(
                    iteration=it,
                    matrix_before_adjust=m.copy(),
                    covered_rows=covered_rows,
                    covered_cols=covered_cols,
                    num_lines=num_lines,
                    is_optimal=True,
                    k_min_uncovered=None,
                    matrix_after_adjust=None,
                )
            )
            final_row_match = row_match
            break

        row_cov_mask = np.zeros(x_size, dtype=bool)
        if covered_rows:
            row_cov_mask[covered_rows] = True
        col_cov_mask = np.zeros(x_size, dtype=bool)
        if covered_cols:
            col_cov_mask[covered_cols] = True

        uncovered_mask = (~row_cov_mask[:, None]) & (~col_cov_mask[None, :])
        doubly_cov_mask = row_cov_mask[:, None] & col_cov_mask[None, :]

        if not np.any(uncovered_mask):
            raise RuntimeError("Tidak ditemukan elemen tak tertutup saat L < X.")

        k_min = float(np.min(m[uncovered_mask]))
        before_adjust = m.copy()
        m[uncovered_mask] -= k_min
        m[doubly_cov_mask] += k_min
        m[np.abs(m) <= eps] = 0.0

        iterations.append(
            HungarianIterationTrace(
                iteration=it,
                matrix_before_adjust=before_adjust,
                covered_rows=covered_rows,
                covered_cols=covered_cols,
                num_lines=num_lines,
                is_optimal=False,
                k_min_uncovered=k_min,
                matrix_after_adjust=m.copy(),
            )
        )
    else:
        raise RuntimeError(
            f"Solver Hungarian tidak konvergen setelah {max_iters} iterasi untuk ukuran {x_size}x{x_size}."
        )

    # Step 5: Independent zero extraction
    assignments = [(r, final_row_match[r]) for r in range(x_size)]
    trace = HungarianTrace(
        initial_pt=pt.copy(),
        row_minima=row_minima,
        row_reduced=row_reduced,
        col_minima=col_minima,
        col_reduced=col_reduced,
        iterations=iterations,
        final_matrix=m.copy(),
        assignments=assignments,
    )
    return assignments, trace


# Alias matching Chapter 3 & 4 report pseudocode naming
Explicit_Hungarian_Solver = explicit_hungarian_solver
