// Nonogram solver for make.fun's "Build the best nonogram solver, 2 December 2026"
// (nonogram-solver-01-run-20261202).
//
// Run: node main.ts, with MAKEFUN_INPUT_DIR holding one <id>/puzzle.txt per
// instance and MAKEFUN_OUTPUT_DIR receiving <id>/solution.txt per instance.
// puzzle.txt: "<width> <height>", then one line of block lengths per row (top
// to bottom), then one per column (left to right); an empty clue is "0".
// solution.txt: one line per row, '#' filled and '.' empty.
//
// Method: exact line solving (every arrangement of a line's blocks weighed, so
// only cells all arrangements agree on are set), iterated to a fixed point;
// then probing (each unknown cell tried filled and empty; a value that
// contradicts is ruled out, cells both trials agree on are set); then
// depth-first search that branches on the first unknown cell of the most
// constrained line, settling each node by line solving alone, incrementally
// (only the branched cell's row and column start dirty). Any grid satisfying
// every clue counts, so the search stops at the first solution found.
//
// Determinism: the search is budgeted by counted work (line solves), never by
// the wall clock, so two runs on one set write byte-identical outputs. The
// program reads no clock, no randomness and no environment beyond the two
// directories, and it never writes outside the output directory.

import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

// Cell states in a grid (Int8Array, row-major): 0 unknown, 1 filled, 2 empty.
const UNKNOWN = 0;
const FILLED = 1;
const EMPTY = 2;

type Status = 'solved' | 'stuck' | 'contradiction';

interface Puzzle {
  width: number;
  height: number;
  rows: number[][];
  cols: number[][];
}

/** Parse puzzle.txt into widths, heights and row/column block lengths. */
function parsePuzzle(text: string): Puzzle {
  const lines = text.trim().split('\n');
  const [width, height] = lines[0]!.split(' ').map(Number);
  const clue = (l: string): number[] =>
    l.trim() === '0' ? [] : l.trim().split(/\s+/).map(Number);
  const rows = lines.slice(1, 1 + height).map(clue);
  const cols = lines.slice(1 + height, 1 + height + width).map(clue);
  return { width, height, rows, cols };
}

/** The block lengths of one line of cells (FILLED runs, in order). */
function lineClue(cells: Int8Array): number[] {
  const out: number[] = [];
  let run = 0;
  for (const c of cells) {
    if (c === FILLED) run++;
    else if (run > 0) {
      out.push(run);
      run = 0;
    }
  }
  if (run > 0) out.push(run);
  return out;
}

const sameClue = (a: number[], b: number[]): boolean =>
  a.length === b.length && a.every((v, i) => v === b[i]);

/**
 * The solver. One instance owns its scratch buffers, sized to its longest
 * line and longest clue, so the hot line solver allocates nothing per call.
 */
class Solver {
  private maxLen: number;
  private fwd: Uint8Array;
  private bwd: Uint8Array;
  private emptyBefore: Int32Array;
  private filledBefore: Int32Array;
  private canEmpty: Uint8Array;
  private fillMark: Int32Array;
  private rowBuf: Int8Array;
  private rowOut: Int8Array;
  private colBuf: Int8Array;
  private colOut: Int8Array;

  constructor(puzzle: Puzzle) {
    this.maxLen = Math.max(puzzle.width, puzzle.height);
    const maxK = Math.max(
      0,
      ...puzzle.rows.map((c) => c.length),
      ...puzzle.cols.map((c) => c.length),
    );
    this.fwd = new Uint8Array((maxK + 1) * (this.maxLen + 1));
    this.bwd = new Uint8Array((maxK + 1) * (this.maxLen + 2));
    this.emptyBefore = new Int32Array(this.maxLen + 1);
    this.filledBefore = new Int32Array(this.maxLen + 1);
    this.canEmpty = new Uint8Array(this.maxLen);
    this.fillMark = new Int32Array(this.maxLen + 1);
    this.rowBuf = new Int8Array(this.maxLen);
    this.rowOut = new Int8Array(this.maxLen);
    this.colBuf = new Int8Array(this.maxLen);
    this.colOut = new Int8Array(this.maxLen);
  }

  /**
   * Solve one line exactly: `line` against `clue`. Writes into `out` every
   * cell all block arrangements consistent with the clue agree on, leaving
   * the rest UNKNOWN. Returns false when no arrangement fits at all.
   *
   * Two dynamic-programming tables: fwd[j][i] says the first j blocks fit in
   * cells [0, i), bwd[j][i] says blocks j.. fit in [i, L). A cell may be
   * empty when some split of the blocks leaves it out, and must be filled
   * when some block placement covers it; a cell neither may be filled nor
   * empty in any arrangement is a contradiction.
   */
  solveLine(line: Int8Array, clue: number[], out: Int8Array): boolean {
    const L = line.length;
    const k = clue.length;
    const W1 = L + 1;
    const W2 = L + 2;
    const fwd = this.fwd;
    const bwd = this.bwd;
    const emptyBefore = this.emptyBefore;
    const filledBefore = this.filledBefore;
    // Prefix counts of EMPTY and FILLED cells, so "no EMPTY in [a, b)" and
    // "no FILLED in [a, b)" are each one subtraction in the loops below.
    for (let i = 0; i < L; i++) {
      emptyBefore[i + 1] = emptyBefore[i] + (line[i] === EMPTY ? 1 : 0);
      filledBefore[i + 1] = filledBefore[i] + (line[i] === FILLED ? 1 : 0);
    }
    // fwd: first j blocks fit in [0, i). Row 0 holds "no FILLED in [0, i)";
    // every other row's cell 0 is 0 (a block cannot fit in zero cells) and is
    // written out explicitly, so no whole-table zeroing is needed.
    for (let i = 0; i <= L; i++) fwd[i] = filledBefore[i] === 0 ? 1 : 0;
    for (let j = 1; j <= k; j++) {
      const len = clue[j - 1]!;
      const base = j * W1;
      const prev = (j - 1) * W1;
      fwd[base] = 0;
      for (let i = 1; i <= L; i++) {
        // Either cell i-1 is empty and the first j blocks fit in [0, i-1),
        // or block j-1 ends at i: it starts at s, holds no EMPTY cell, and
        // is preceded by nothing (j=1) or by an empty cell after the
        // previous blocks.
        let ok = fwd[base + i - 1] === 1 && line[i - 1] !== FILLED;
        const s = i - len;
        if (!ok && s >= 0 && emptyBefore[i]! - emptyBefore[s]! === 0) {
          ok =
            j === 1
              ? fwd[s] === 1
              : s >= 1 && line[s - 1] !== FILLED && fwd[prev + s - 1] === 1;
        }
        fwd[base + i] = ok ? 1 : 0;
      }
    }
    if (fwd[k * W1 + L] !== 1) return false;
    // bwd: blocks j.. fit in [i, L). Row k holds "no FILLED in [i, L)";
    // every other row's cell L is 0 (blocks cannot fit past the end) and is
    // written out explicitly, so no whole-table zeroing is needed.
    for (let i = 0; i <= L; i++) {
      bwd[k * W2 + i] = filledBefore[L]! - filledBefore[i]! === 0 ? 1 : 0;
    }
    for (let j = k - 1; j >= 0; j--) {
      const len = clue[j]!;
      const base = j * W2;
      const next = (j + 1) * W2;
      bwd[base + L] = 0;
      for (let i = L - 1; i >= 0; i--) {
        // Either cell i is empty and blocks j.. fit in [i+1, L), or block j
        // starts at i: it ends at e, holds no EMPTY cell, and is followed
        // by nothing (last block) or by an empty cell before the next ones.
        let ok = line[i] !== FILLED && bwd[base + i + 1] === 1;
        const e = i + len;
        if (!ok && e <= L && emptyBefore[e]! - emptyBefore[i]! === 0) {
          ok =
            j === k - 1
              ? bwd[k * W2 + e] === 1
              : e < L && line[e] !== FILLED && bwd[next + e + 1] === 1;
        }
        bwd[base + i] = ok ? 1 : 0;
      }
    }
    // A cell may be empty when some split of the blocks leaves it out.
    // (A cell already FILLED is never "may be empty": no arrangement may
    // leave an already-filled cell uncovered, so it is skipped here.)
    const canEmpty = this.canEmpty;
    for (let c = 0; c < L; c++) canEmpty[c] = 0;
    for (let c = 0; c < L; c++) {
      if (line[c] === FILLED) continue;
      for (let j = 0; j <= k; j++) {
        if (fwd[j * W1 + c] === 1 && bwd[j * W2 + c + 1] === 1) {
          canEmpty[c] = 1;
          break;
        }
      }
    }
    // A cell must be filled when some block placement covers it. The
    // placements are marked with a difference array, so each cell is
    // visited once below instead of once per placement covering it.
    const fillMark = this.fillMark;
    for (let c = 0; c <= L; c++) fillMark[c] = 0;
    for (let j = 0; j < k; j++) {
      const len = clue[j]!;
      for (let s = 0; s + len <= L; s++) {
        if (emptyBefore[s + len]! - emptyBefore[s]! !== 0) continue;
        const left =
          j === 0
            ? fwd[s] === 1
            : s >= 1 && line[s - 1] !== FILLED && fwd[j * W1 + s - 1] === 1;
        if (!left) continue;
        const e = s + len;
        const right =
          j === k - 1
            ? bwd[k * W2 + e] === 1
            : e < L && line[e] !== FILLED && bwd[(j + 1) * W2 + e + 1] === 1;
        if (!right) continue;
        fillMark[s]!++;
        fillMark[e]!--;
      }
    }
    let run = 0;
    for (let c = 0; c < L; c++) {
      run += fillMark[c]!;
      const f = run > 0;
      const e = canEmpty[c] === 1;
      if (!f && !e) return false;
      out[c] = f && e ? UNKNOWN : f ? FILLED : EMPTY;
    }
    return true;
  }

  /** Whether a fully set grid satisfies every row and column clue. */
  verify(puzzle: Puzzle, grid: Int8Array): boolean {
    const { width: W, height: H, rows, cols } = puzzle;
    for (let y = 0; y < H; y++) {
      if (!sameClue(lineClue(grid.subarray(y * W, (y + 1) * W)), rows[y]!)) {
        return false;
      }
    }
    const col = new Int8Array(H);
    for (let x = 0; x < W; x++) {
      for (let y = 0; y < H; y++) col[y] = grid[y * W + x]!;
      if (!sameClue(lineClue(col), cols[x]!)) return false;
    }
    return true;
  }

  /**
   * Line solving to a fixed point on `grid` (changed in place), starting
   * from the dirty lines given (all of them by default). Work is counted in
   * line solves; it stops at `budget` with status 'stuck'. A grid with no
   * unknown cell left is 'solved' only if every clue still holds.
   */
  lineSolve(
    puzzle: Puzzle,
    grid: Int8Array,
    budget: number,
    dirtyRows: Uint8Array | null = null,
    dirtyCols: Uint8Array | null = null,
  ): { status: Status; work: number } {
    const { width: W, height: H, rows, cols } = puzzle;
    const rowDirty = dirtyRows ?? new Uint8Array(H).fill(1);
    const colDirty = dirtyCols ?? new Uint8Array(W).fill(1);
    const rowBuf = this.rowBuf;
    const rowOut = this.rowOut;
    const colBuf = this.colBuf;
    const colOut = this.colOut;
    let work = 0;
    for (let more = true; more; ) {
      more = false;
      for (let y = 0; y < H; y++) {
        if (!rowDirty[y]) continue;
        rowDirty[y] = 0;
        let unknown = 0;
        for (let x = 0; x < W; x++) {
          rowBuf[x] = grid[y * W + x]!;
          if (rowBuf[x] === UNKNOWN) unknown++;
        }
        if (unknown === 0) continue;
        if (++work > budget) return { status: 'stuck', work };
        const line = rowBuf.subarray(0, W);
        const out = rowOut.subarray(0, W);
        if (!this.solveLine(line, rows[y]!, out)) {
          return { status: 'contradiction', work };
        }
        for (let x = 0; x < W; x++) {
          if (out[x] !== rowBuf[x]) {
            grid[y * W + x] = out[x]!;
            colDirty[x] = 1;
            more = true;
          }
        }
      }
      for (let x = 0; x < W; x++) {
        if (!colDirty[x]) continue;
        colDirty[x] = 0;
        let unknown = 0;
        for (let y = 0; y < H; y++) {
          colBuf[y] = grid[y * W + x]!;
          if (colBuf[y] === UNKNOWN) unknown++;
        }
        if (unknown === 0) continue;
        if (++work > budget) return { status: 'stuck', work };
        const line = colBuf.subarray(0, H);
        const out = colOut.subarray(0, H);
        if (!this.solveLine(line, cols[x]!, out)) {
          return { status: 'contradiction', work };
        }
        for (let y = 0; y < H; y++) {
          if (out[y] !== colBuf[y]) {
            grid[y * W + x] = out[y]!;
            rowDirty[y] = 1;
            more = true;
          }
        }
      }
    }
    for (let i = 0; i < grid.length; i++) {
      if (grid[i] === UNKNOWN) return { status: 'stuck', work };
    }
    return { status: this.verify(puzzle, grid) ? 'solved' : 'contradiction', work };
  }

  /**
   * One trial: `grid` copied with `cell` set to `value`, then line solved
   * starting from that cell's row and column only. The copy and its status.
   */
  private trial(
    puzzle: Puzzle,
    grid: Int8Array,
    cell: number,
    value: number,
    budget: number,
  ): { grid: Int8Array; status: Status; work: number } {
    const g = grid.slice();
    g[cell] = value;
    const dr = new Uint8Array(puzzle.height);
    const dc = new Uint8Array(puzzle.width);
    dr[Math.floor(cell / puzzle.width)] = 1;
    dc[cell % puzzle.width] = 1;
    const r = this.lineSolve(puzzle, g, budget, dr, dc);
    return { grid: g, status: r.status, work: r.work };
  }

  /**
   * Probing on `grid` (changed in place): line solve, then every unknown
   * cell tried filled and empty. A value that contradicts is ruled out (the
   * cell takes the other value, with the other trial's deductions kept); the
   * cells both trials agree on are set; it repeats until a full pass moves
   * nothing. Stronger than line solving alone, and what carries the puzzles
   * line solving cannot finish.
   */
  probe(
    puzzle: Puzzle,
    grid: Int8Array,
    budget: number,
  ): { status: Status; work: number } {
    let work = 0;
    const r = this.lineSolve(puzzle, grid, budget);
    work += r.work;
    if (r.status !== 'stuck' || work > budget) return { status: r.status, work };
    for (let moved = true; moved; ) {
      moved = false;
      for (let cell = 0; cell < grid.length; cell++) {
        if (grid[cell] !== UNKNOWN) continue;
        const a = this.trial(puzzle, grid, cell, FILLED, budget - work);
        work += a.work;
        if (a.status === 'solved') {
          grid.set(a.grid);
          return { status: 'solved', work };
        }
        const b = this.trial(puzzle, grid, cell, EMPTY, budget - work);
        work += b.work;
        if (work > budget) return { status: 'stuck', work };
        if (b.status === 'solved' && a.status === 'contradiction') {
          grid.set(b.grid);
          return { status: 'solved', work };
        }
        if (a.status === 'contradiction' && b.status === 'contradiction') {
          return { status: 'contradiction', work };
        }
        let changed = false;
        if (a.status === 'contradiction') {
          // FILLED contradicts, so the cell is EMPTY: keep trial B's grid.
          grid.set(b.grid);
          changed = true;
        } else if (b.status === 'contradiction') {
          // EMPTY contradicts, so the cell is FILLED: keep trial A's grid.
          grid.set(a.grid);
          changed = true;
        } else {
          // Neither contradicts: cells both trials agree on must hold.
          for (let i = 0; i < grid.length; i++) {
            if (
              grid[i] === UNKNOWN &&
              a.grid[i] !== UNKNOWN &&
              a.grid[i] === b.grid[i]
            ) {
              grid[i] = a.grid[i]!;
              changed = true;
            }
          }
          if (changed) {
            const rr = this.lineSolve(puzzle, grid, budget - work);
            work += rr.work;
            if (rr.status !== 'stuck') return { status: rr.status, work };
          }
        }
        if (changed) moved = true;
      }
    }
    return { status: 'stuck', work };
  }

  /**
   * The unknown cell to branch on: the first unknown cell of the line (row
   * or column) with the fewest unknown cells. Branching where the puzzle is
   * already nearly pinned keeps the search tree small.
   */
  private branchCell(puzzle: Puzzle, grid: Int8Array): number {
    const { width: W, height: H } = puzzle;
    let best = -1;
    let bestCount = Infinity;
    for (let y = 0; y < H; y++) {
      let n = 0;
      let first = -1;
      for (let x = 0; x < W; x++) {
        if (grid[y * W + x] === UNKNOWN) {
          n++;
          if (first < 0) first = y * W + x;
        }
      }
      if (n > 0 && n < bestCount) {
        bestCount = n;
        best = first;
      }
    }
    for (let x = 0; x < W; x++) {
      let n = 0;
      let first = -1;
      for (let y = 0; y < H; y++) {
        if (grid[y * W + x] === UNKNOWN) {
          n++;
          if (first < 0) first = y * W + x;
        }
      }
      if (n > 0 && n < bestCount) {
        bestCount = n;
        best = first;
      }
    }
    return best;
  }

  /**
   * Solve one puzzle: probing at the root, then depth-first search that
   * branches on the first unknown cell of the most constrained line. The
   * search is budgeted by counted work (line solves), never by the clock,
   * so two runs on one set write byte-identical outputs. When a budget runs
   * out, the root grid's partial deductions are returned, so the caller
   * still writes a well-formed answer.
   *
   * Settling is incremental: after branching on one cell, only that cell's
   * row and column start dirty, so a search node costs a handful of line
   * solves instead of a whole-grid sweep. Probing is done once, at the
   * root, where it pays: deeper nodes settle by line solving alone.
   */
  solve(
    puzzle: Puzzle,
    probeBudget: number,
    dfsBudget: number,
  ): { grid: Int8Array; solved: boolean; work: number } {
    const start = new Int8Array(puzzle.width * puzzle.height);
    let work = 0;
    const pr = this.probe(puzzle, start, probeBudget);
    work += pr.work;
    if (pr.status === 'solved') return { grid: start, solved: true, work };
    if (pr.status === 'contradiction') {
      return { grid: start, solved: false, work };
    }
    // Depth-first search from the probed grid.
    const { width: W, height: H } = puzzle;
    let found: Int8Array | null = null;
    let out = false;
    let dfsWork = 0;
    // A cap on search depth, for the call stack's sake: each level is one
    // guessed cell, and the small and medium puzzles solve within a few
    // dozen guesses of the probed grid, so a puzzle needing thousands of
    // nested guesses is not going to finish inside its work budget anyway.
    const MAX_DEPTH = 1000;
    const visit = (grid: Int8Array, cell: number, depth: number): void => {
      if (out || found !== null) return;
      if (depth > MAX_DEPTH) {
        out = true;
        return;
      }
      let r;
      if (cell < 0) {
        // The root: settle the whole grid once.
        r = this.lineSolve(puzzle, grid, dfsBudget - dfsWork);
      } else {
        // A branch changed one cell: only its row and column start dirty.
        const dr = new Uint8Array(H);
        const dc = new Uint8Array(W);
        dr[Math.floor(cell / W)] = 1;
        dc[cell % W] = 1;
        r = this.lineSolve(puzzle, grid, dfsBudget - dfsWork, dr, dc);
      }
      dfsWork += r.work;
      work += r.work;
      if (dfsWork > dfsBudget) {
        out = true;
        return;
      }
      if (r.status === 'contradiction') return;
      if (r.status === 'solved') {
        found = grid;
        return;
      }
      const c = this.branchCell(puzzle, grid);
      if (c < 0) return;
      for (const v of [FILLED, EMPTY]) {
        const g = grid.slice();
        g[c] = v;
        visit(g, c, depth + 1);
        if (out || found !== null) return;
      }
    };
    visit(start, -1, 0);
    return { grid: found ?? start, solved: found !== null, work };
  }
}

/** solution.txt's text for a grid: a line a row, '#' filled, '.' anything else. */
function gridText(puzzle: Puzzle, grid: Int8Array): string {
  const out: string[] = [];
  for (let y = 0; y < puzzle.height; y++) {
    let row = '';
    for (let x = 0; x < puzzle.width; x++) {
      row += grid[y * puzzle.width + x] === FILLED ? '#' : '.';
    }
    out.push(row);
  }
  return out.join('\n') + '\n';
}

/**
 * Work budgets for one puzzle, in line solves, by size tier. Probing is
 * what carries the small and medium puzzles (it settles nearly all their
 * cells), so they get the larger probe share; the large puzzles get a
 * smaller share each, since neither probing nor searching finishes them
 * and the run must stay well inside its one wall budget. The caps are
 * ceilings, not spending: a puzzle that solves early spends almost
 * nothing, and the global budget below is the binding limit.
 */
function budgetsFor(puzzle: Puzzle): { probe: number; dfs: number } {
  const cells = puzzle.width * puzzle.height;
  if (cells <= 900) return { probe: 80_000, dfs: 40_000 };
  if (cells <= 2500) return { probe: 150_000, dfs: 100_000 };
  return { probe: 50_000, dfs: 50_000 };
}

/**
 * The whole run's work budget, in line solves: one wall is budgeted across
 * the set's ten instances, and work, not the clock, is what the budget
 * counts. At the measured rate (about 30,000 line solves a second) this
 * caps the run near 25 seconds on this machine, leaving margin under the
 * 60-second wall even on a slower one.
 */
const GLOBAL_WORK_BUDGET = 800_000;

const INPUT_DIR = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const OUTPUT_DIR = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

let remaining = GLOBAL_WORK_BUDGET;
for (const id of readdirSync(INPUT_DIR).sort()) {
  const puzzle = parsePuzzle(readFileSync(join(INPUT_DIR, id, 'puzzle.txt'), 'utf8'));
  const solver = new Solver(puzzle);
  const caps = budgetsFor(puzzle);
  // Each phase spends at most its cap and at most what the run still has;
  // a puzzle that solves early spends almost nothing, leaving the rest
  // of the budget for the puzzles after it.
  const probeBudget = Math.min(caps.probe, remaining);
  const dfsBudget = Math.min(caps.dfs, Math.max(0, remaining - probeBudget));
  const { grid, work } = solver.solve(puzzle, probeBudget, dfsBudget);
  remaining = Math.max(0, remaining - work);
  // The output directory is created by us; the program never changes modes
  // on it or on anything else it did not create (see the header comment).
  mkdirSync(join(OUTPUT_DIR, id), { recursive: true });
  writeFileSync(join(OUTPUT_DIR, id, 'solution.txt'), gridText(puzzle, grid));
}
