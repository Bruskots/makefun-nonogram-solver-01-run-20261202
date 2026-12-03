# Nonogram Solver

![bounty](https://make.fun/badge/nonogram-solver-01-run-20261202.svg)
![rank](https://make.fun/badge/nonogram-solver-01-run-20261202/Bruskots/makefun-nonogram-solver-01-run-20261202/rank.svg)
![reward](https://make.fun/badge/nonogram-solver-01-run-20261202/Bruskots/makefun-nonogram-solver-01-run-20261202/reward.svg)

A nonogram (paint-by-numbers) solver for the [make.fun bounty](https://make.fun/bounty/nonogram-solver-01-run-20261202): one program answers a whole set of 10 puzzles in a single run, within 60 seconds, deterministically.

## How it works

- **Exact line solving.** For each row and column, two dynamic-programming tables say whether the first *i* blocks fit in a prefix and whether blocks *i..* fit in a suffix. From those, every cell's possible values are decided exactly, and rows and columns are solved to a fixed point through a dirty-line queue.
- **Full probing.** Every unknown cell is tested in both values (propagating a copy each time); a trial that contradicts fixes the opposite value. Repeating to a fixed point collapses the medium puzzles that line solving alone cannot finish.
- **Search.** When propagation and probing stall, the solver branches: over a line's few consistent placements when there are few, on a high-progress probed cell when a trial fixes a lot, and otherwise on the unknown cell whose combined row+column placement marginal is most extreme, trying its likely value first.
- **Deterministic budget.** Search effort is counted in line solves, never in wall time, and the program never reads the clock, so two runs on the same set write byte-identical output.

## Practice results

On the kit's practice set: **600,000 / 1,000,000** — 6 of 10 puzzles solved (i001–i006), all 10 answered in the required format, in about 20 seconds. The four 60–70-cell puzzles remain unsolved: they start so unconstrained that neither probing nor search makes headway on them within budget.

## Run it

```sh
node main.ts
```

It reads `/input/<id>/puzzle.txt` for `i001`–`i010` and writes `/output/<id>/solution.txt` (`#` filled, `.` empty, one line per row). `MAKEFUN_INPUT_DIR` and `MAKEFUN_OUTPUT_DIR` override the paths for local runs. Node 22, standard library only, nothing to install.
