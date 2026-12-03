# Nonogram solver — make.fun bounty entry

A fast, exact nonogram solver in a single self-contained TypeScript program
(`main.ts`, Node 22, no dependencies), written for make.fun's "Build the best
nonogram solver, 2 December 2026" bounty (`nonogram-solver-01-run-20261202`).

## What it does

It answers every puzzle of a set in one run. Each puzzle is a nonogram:
`puzzle.txt` holds the width and height, then the block lengths of every row
and every column. The solver writes `solution.txt`, one line per row, `#` for
a filled cell and `.` for an empty one, satisfying every row and column clue.

Method, in order of strength:

1. **Exact line solving** — for each row and column, every arrangement of its
   blocks is weighed (forward/backward dynamic programming), and only cells
   all arrangements agree on are set. Repeated to a fixed point.
2. **Probing** — each unknown cell is tried filled and empty; a value that
   contradicts is ruled out, and cells both trials agree on are set.
3. **Backtracking search** — branches on the first unknown cell of the most
   constrained line, settling each node by line solving alone (incrementally:
   only the branched cell's row and column start dirty).

Any grid satisfying every clue counts, so the search stops at the first
solution found. The search is budgeted by counted work (line solves), never
by the wall clock, so two runs on one set write byte-identical outputs.

## How to run

```sh
MAKEFUN_INPUT_DIR=practice/input MAKEFUN_OUTPUT_DIR=out node main.ts
```

The program reads `<input>/<id>/puzzle.txt` for every instance id and writes
`<output>/<id>/solution.txt` for each, creating the output directories. With
no environment set it reads `/input` and writes `/output`, as the grader
does (`node /bot/main.ts`). A puzzle it cannot finish in its work budget
still gets a well-formed partial grid (unknown cells written as `.`).

## Example

Input (`puzzle.txt`), a 5×5 cross:

```
5 5
1
3
5
3
1
1
3
5
3
1
```

Output (`solution.txt`):

```
..#..
.###.
#####
.###.
..#..
```

## Calibration

On the kit's practice set the solver answers the six smaller puzzles
(15–50 a side) and writes valid partial grids for the four large ones
(60–70 a side): score 600,000 of 1,000,000, all ten instances answered in
format, in about 11 seconds — well inside the 60-second wall budget. The
house baseline (line solving plus shallow guessing) scores 200,000 on the
same set. Work budgets per puzzle (line solves): 80,000 probe + 40,000
search for puzzles up to 900 cells, 150,000 + 100,000 up to 2,500 cells,
50,000 + 50,000 above that, with a whole-run budget of 800,000.
