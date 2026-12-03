// Nonogram solver for the make.fun nonogram-solver-01 bounty.
//
// One program answers a whole set of 10 puzzles in a single run. Each puzzle
// is a paint-by-numbers grid: puzzle.txt holds "W H", then H row clues, then
// W column clues (an empty clue is the line "0"). The answer is
// /output/<id>/solution.txt: one line per row, '#' filled, '.' empty.
//
// Method (my own design, written here from scratch):
//   * Exact line solving. For one line, two dynamic-programming tables say
//     whether the first i blocks fit in a prefix and whether blocks i.. fit
//     in a suffix. From those, every cell's possible values are decided:
//     a cell is forced when only one value occurs in any placement that
//     respects the known cells. Rows and columns are solved to a fixed
//     point through a dirty-line queue.
//   * Search. When propagation stalls, pick the line with the fewest unknown
//     cells. If it has few consistent placements (counted by a capped
//     counting DP), branch over its placements. Otherwise probe its cells:
//     tentatively set a cell, propagate, and fix the opposite value when
//     the trial contradicts. As a last resort branch on a single cell.
//   * Work budget. Search effort is counted in line solves, never in wall
//     time, and the program never reads the clock, so two runs on the same
//     set write byte-identical output.
//
// Node 22, standard library only, nothing installed.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNKNOWN = 0;
const FILLED = 1;
const EMPTY = 2;

const INPUT_DIR = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const OUTPUT_DIR = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

// Total search work allowed for the whole set, counted in line solves.
// Small puzzles are solved first so they never starve the big ones, and
// each puzzle gets a share of the budget by its size so one hard puzzle
// cannot eat the whole set's budget.
const TOTAL_WORK = 1000000;
const work = { used: 0, limit: TOTAL_WORK };

// ---------------------------------------------------------------------------
// Per-line placement marginals: for each cell, the fraction of the line's
// consistent placements in which the cell is filled. Computed with
// double-precision prefix/suffix placement counts, so the ratios stay
// meaningful even when the counts are astronomically large.
// ---------------------------------------------------------------------------
const margScratch = {
  pc: new Float64Array(0),
  sc: new Float64Array(0),
  diff: new Float64Array(0),
  out: new Float64Array(0),
};

function ensureMargScratch(m: number, n: number): void {
  const cells = (m + 1) * (n + 1);
  if (margScratch.pc.length < cells) {
    margScratch.pc = new Float64Array(cells);
    margScratch.sc = new Float64Array(cells);
  }
  if (margScratch.diff.length < n + 1) {
    margScratch.diff = new Float64Array(n + 1);
    margScratch.out = new Float64Array(n);
  }
}

// Returns P(filled) per cell, or null when the line has no placement.
function lineMarginals(cells: Int8Array, clue: number[]): Float64Array | null {
  const n = cells.length;
  const m = clue.length;
  ensureMargScratch(m, n);
  const { pc, sc, diff, out } = margScratch;
  const stride = n + 1;
  const canE = (i: number): boolean => cells[i] !== FILLED;
  const blockFits = (b: number, s: number): boolean => {
    for (let q = s; q < s + clue[b]; q++) {
      if (cells[q] === EMPTY) return false;
    }
    return true;
  };
  // pc[i][p]: placements of the first i blocks in the first p cells.
  pc.fill(0, 0, (m + 1) * stride);
  pc[0] = 1;
  for (let p = 1; p <= n; p++) pc[p] = canE(p - 1) ? pc[p - 1] : 0;
  for (let i = 1; i <= m; i++) {
    const b = clue[i - 1];
    const base = i * stride;
    const prev = (i - 1) * stride;
    for (let p = 0; p <= n; p++) {
      let v = 0;
      if (p > 0 && canE(p - 1)) v += pc[base + p - 1];
      if (p >= b) {
        const s = p - b;
        if (blockFits(i - 1, s)) {
          if (s === 0) {
            if (i === 1) v += 1;
          } else if (canE(s - 1)) {
            v += pc[prev + s - 1];
          }
        }
      }
      pc[base + p] = v;
    }
  }
  const total = pc[m * stride + n];
  if (total <= 0) return null;
  // sc[i][p]: placements of blocks i.. in cells [p, n).
  sc.fill(0, 0, (m + 1) * stride);
  sc[m * stride + n] = 1;
  for (let p = n - 1; p >= 0; p--) {
    sc[m * stride + p] = canE(p) ? sc[m * stride + p + 1] : 0;
  }
  for (let i = m - 1; i >= 0; i--) {
    const b = clue[i];
    const base = i * stride;
    const next = (i + 1) * stride;
    for (let p = n; p >= 0; p--) {
      let v = 0;
      if (p < n && canE(p)) v += sc[base + p + 1];
      if (p + b <= n && blockFits(i, p)) {
        if (p + b === n) {
          if (i === m - 1) v += 1;
        } else if (canE(p + b)) {
          v += sc[next + p + b + 1];
        }
      }
      sc[base + p] = v;
    }
  }
  // filledCount[x] via a difference array over each block's valid starts.
  diff.fill(0, 0, n + 1);
  for (let i = 0; i < m; i++) {
    const b = clue[i];
    for (let s = 0; s + b <= n; s++) {
      if (!blockFits(i, s)) continue;
      const pre =
        s === 0 ? (i === 0 ? 1 : 0) : canE(s - 1) ? pc[i * stride + s - 1] : 0;
      if (pre === 0) continue;
      const e = s + b;
      const suf =
        e === n
          ? i + 1 === m
            ? 1
            : 0
          : canE(e)
            ? sc[(i + 1) * stride + e + 1]
            : 0;
      if (suf === 0) continue;
      const w = pre * suf;
      diff[s] += w;
      diff[e] -= w;
    }
  }
  let run = 0;
  for (let x = 0; x < n; x++) {
    run += diff[x];
    out[x] = run / total;
  }
  return out;
}

// ---------------------------------------------------------------------------
// Scratch buffers, grown on demand and reused across line solves.
// ---------------------------------------------------------------------------
const scratch = {
  F: new Uint8Array(0),
  H: new Uint8Array(0),
  cnt: new Uint32Array(0),
  preF: new Int32Array(0),
  preE: new Int32Array(0),
  // startPs2[i * (n + 2) + s]: prefix sums over valid starts of block i.
  startPs2: new Int32Array(0),
  forced: new Int8Array(0),
  colBuf: new Int8Array(0),
};

function ensureScratch(m: number, n: number): void {
  const cells = (m + 1) * (n + 1);
  if (scratch.F.length < cells) {
    scratch.F = new Uint8Array(cells);
    scratch.H = new Uint8Array(cells);
    scratch.cnt = new Uint32Array(cells);
  }
  if (scratch.preF.length < n + 1) {
    scratch.preF = new Int32Array(n + 1);
    scratch.preE = new Int32Array(n + 1);
  }
  if (scratch.startPs2.length < m * (n + 2)) {
    scratch.startPs2 = new Int32Array(m * (n + 2));
  }
  if (scratch.forced.length < n) scratch.forced = new Int8Array(n);
  if (scratch.colBuf.length < n) scratch.colBuf = new Int8Array(n);
}

// ---------------------------------------------------------------------------
// Exact line solver.
// cells: length n, values UNKNOWN/FILLED/EMPTY. clue: block lengths.
// Writes forced values (UNKNOWN where the cell stays free) into out and
// returns false when no placement of the clue respects the known cells.
// ---------------------------------------------------------------------------
function solveLine(cells: Int8Array, clue: number[], out: Int8Array): boolean {
  const n = cells.length;
  const m = clue.length;
  ensureScratch(m, n);
  const { F, H, preF, preE } = scratch;
  const stride = n + 1;

  // canF[i]: cell i may be filled. canE[i]: cell i may be empty.
  // Prefix counts of cells that cannot be filled / cannot be empty, so a
  // whole block or gap is tested in O(1).
  preF[0] = 0;
  preE[0] = 0;
  for (let i = 0; i < n; i++) {
    preF[i + 1] = preF[i] + (cells[i] === EMPTY ? 1 : 0);
    preE[i + 1] = preE[i] + (cells[i] === FILLED ? 1 : 0);
  }
  const canE = (i: number): boolean => cells[i] !== FILLED;
  const blockFits = (b: number, s: number): boolean =>
    preF[s + clue[b]] - preF[s] === 0;

  // F[i][p]: blocks 0..i-1 fit in the first p cells.
  F.fill(0, 0, (m + 1) * stride);
  F[0] = 1;
  for (let p = 1; p <= n; p++) F[p] = F[p - 1] && canE(p - 1) ? 1 : 0;
  for (let i = 1; i <= m; i++) {
    const b = clue[i - 1];
    const base = i * stride;
    const prev = (i - 1) * stride;
    for (let p = 0; p <= n; p++) {
      let v = 0;
      if (p > 0 && F[base + p - 1] && canE(p - 1)) v = 1;
      else if (p >= b) {
        const s = p - b;
        if (
          blockFits(i - 1, s) &&
          (s === 0 ? i === 1 : canE(s - 1) && F[prev + s - 1])
        ) {
          v = 1;
        }
      }
      F[base + p] = v;
    }
  }
  if (!F[m * stride + n]) return false;

  // H[i][p]: blocks i..m-1 fit in cells [p, n).
  H.fill(0, 0, (m + 1) * stride);
  H[m * stride + n] = 1;
  for (let p = n - 1; p >= 0; p--) {
    H[m * stride + p] = H[m * stride + p + 1] && canE(p) ? 1 : 0;
  }
  for (let i = m - 1; i >= 0; i--) {
    const b = clue[i];
    const base = i * stride;
    const next = (i + 1) * stride;
    for (let p = n; p >= 0; p--) {
      let v = 0;
      if (p < n && canE(p) && H[base + p + 1]) v = 1;
      else if (p + b <= n && blockFits(i, p)) {
        if (p + b === n ? i === m - 1 : canE(p + b) && H[next + p + b + 1]) {
          v = 1;
        }
      }
      H[base + p] = v;
    }
  }

  // Valid starts of each block, with prefix sums, computed once per block
  // (not once per cell): a start s is valid when the block fits there, the
  // blocks before it fit in front of s with an empty separator, and the
  // blocks after it fit behind it with an empty separator.
  const ps2 = scratch.startPs2;
  const rowLen = n + 2;
  for (let i = 0; i < m; i++) {
    const b = clue[i];
    const last = n - b;
    const row = i * rowLen;
    ps2[row] = 0;
    for (let s = 0; s <= n; s++) {
      let ok = 0;
      if (s <= last && blockFits(i, s)) {
        const prefixOk =
          s === 0 ? i === 0 : canE(s - 1) && F[i * stride + s - 1];
        if (prefixOk) {
          const e = s + b;
          const suffixOk =
            e === n ? i + 1 === m : canE(e) && H[(i + 1) * stride + e + 1];
          if (suffixOk) ok = 1;
        }
      }
      ps2[row + s + 1] = ps2[row + s] + ok;
    }
  }

  // For every unknown cell, decide which values occur in some placement.
  for (let x = 0; x < n; x++) {
    if (cells[x] !== UNKNOWN) {
      out[x] = UNKNOWN;
      continue;
    }
    // Possibly empty: some split of the blocks around x.
    let pEmpty = false;
    for (let i = 0; i <= m; i++) {
      if (F[i * stride + x] && H[i * stride + x + 1]) {
        pEmpty = true;
        break;
      }
    }
    // Possibly filled: some block has a valid start covering x.
    let pFilled = false;
    for (let i = 0; i < m && !pFilled; i++) {
      const b = clue[i];
      const row = i * rowLen;
      const lo = Math.max(0, x - b + 1);
      const hi = Math.min(x, n - b);
      if (hi >= lo && ps2[row + hi + 1] - ps2[row + lo] > 0) pFilled = true;
    }
    if (!pEmpty && !pFilled) return false;
    if (pFilled && !pEmpty) out[x] = FILLED;
    else if (pEmpty && !pFilled) out[x] = EMPTY;
    else out[x] = UNKNOWN;
  }
  return true;
}

// Count the consistent placements of a line, capped at cap + 1.
function countPlacements(cells: Int8Array, clue: number[], cap: number): number {
  const n = cells.length;
  const m = clue.length;
  ensureScratch(m, n);
  const { cnt, preF, preE } = scratch;
  const stride = n + 1;
  preF[0] = 0;
  preE[0] = 0;
  for (let i = 0; i < n; i++) {
    preF[i + 1] = preF[i] + (cells[i] === EMPTY ? 1 : 0);
    preE[i + 1] = preE[i] + (cells[i] === FILLED ? 1 : 0);
  }
  const canE = (i: number): boolean => cells[i] !== FILLED;
  const blockFits = (b: number, s: number): boolean =>
    preF[s + clue[b]] - preF[s] === 0;
  cnt.fill(0, 0, (m + 1) * stride);
  cnt[0] = 1;
  for (let p = 1; p <= n; p++) cnt[p] = canE(p - 1) ? cnt[p - 1] : 0;
  for (let i = 1; i <= m; i++) {
    const b = clue[i - 1];
    const base = i * stride;
    const prev = (i - 1) * stride;
    for (let p = 0; p <= n; p++) {
      let v = 0;
      if (p > 0 && canE(p - 1)) v += cnt[base + p - 1];
      if (p >= b) {
        const s = p - b;
        if (blockFits(i - 1, s)) {
          if (s === 0) {
            if (i === 1) v += 1;
          } else if (canE(s - 1)) {
            v += cnt[prev + s - 1];
          }
        }
      }
      cnt[base + p] = v > cap ? cap + 1 : v;
    }
  }
  return cnt[m * stride + n];
}

// Enumerate every consistent placement of a line (call only when the count
// is small). Each placement is an Int8Array of FILLED/EMPTY, in fixed order:
// the empty cell is tried before a block starting there. Placements are
// built fresh from the recorded block starts, never from a shared mutable
// array, so no cell from a backtracked branch can leak into one.
function enumPlacements(
  cells: Int8Array,
  clue: number[],
  out: Int8Array[],
): void {
  const n = cells.length;
  const m = clue.length;
  const starts: number[] = [];
  const rec = (i: number, p: number): void => {
    if (out.length >= 64) return;
    if (i === m) {
      for (let q = p; q < n; q++) if (cells[q] === FILLED) return;
      const pl = new Int8Array(n).fill(EMPTY);
      for (let k = 0; k < starts.length; k++) {
        const s = starts[k];
        for (let q = s; q < s + clue[k]; q++) pl[q] = FILLED;
      }
      out.push(pl);
      return;
    }
    if (p < n && cells[p] !== FILLED) {
      rec(i, p + 1);
    }
    const b = clue[i];
    if (p + b <= n) {
      let ok = true;
      for (let q = p; q < p + b; q++) {
        if (cells[q] === EMPTY) {
          ok = false;
          break;
        }
      }
      if (ok && (p + b === n || cells[p + b] !== FILLED)) {
        starts.push(p);
        rec(i + 1, p + b + 1);
        starts.pop();
      }
    }
  };
  rec(0, 0);
}

// ---------------------------------------------------------------------------
// Puzzle state and propagation.
// A line id is a row index (0..h-1) or h + column index.
// ---------------------------------------------------------------------------
interface Puzzle {
  width: number;
  height: number;
  rowClues: number[][];
  colClues: number[][];
  // Combined row+column placement marginals, P(filled) per cell, computed
  // once from the bare clues. A static guide for branching: cells near 0
  // or 1 are the ones a guess is most likely to get right.
  guide: Float64Array;
}

interface State {
  grid: Int8Array;
  rowU: Int16Array;
  colU: Int16Array;
  unknown: number;
}

function newState(p: Puzzle): State {
  return {
    grid: new Int8Array(p.width * p.height),
    rowU: new Int16Array(p.height).fill(p.width),
    colU: new Int16Array(p.width).fill(p.height),
    unknown: p.width * p.height,
  };
}

function copyState(s: State): State {
  return {
    grid: s.grid.slice(),
    rowU: s.rowU.slice(),
    colU: s.colU.slice(),
    unknown: s.unknown,
  };
}

function copyInto(dst: State, src: State): void {
  dst.grid.set(src.grid);
  dst.rowU.set(src.rowU);
  dst.colU.set(src.colU);
  dst.unknown = src.unknown;
}

// Set one unknown cell; the caller guarantees it is currently UNKNOWN,
// but the call is a no-op on an already-set cell so a stale branch can
// never corrupt the unknown counts.
function setCell(s: State, p: Puzzle, x: number, y: number, v: number): void {
  const i = y * p.width + x;
  if (s.grid[i] !== UNKNOWN) return;
  s.grid[i] = v;
  s.unknown--;
  s.rowU[y]--;
  s.colU[x]--;
}

// Read one line's cells into a fresh view (rows) or the shared column buffer.
function lineCells(s: State, p: Puzzle, id: number): Int8Array {
  if (id < p.height) {
    return s.grid.subarray(id * p.width, (id + 1) * p.width);
  }
  const x = id - p.height;
  // Size the shared column buffer before gathering: typed-array writes
  // past its length are silently dropped, so an undersized buffer would
  // hand the solver an empty line.
  if (scratch.colBuf.length < p.height) {
    scratch.colBuf = new Int8Array(p.height);
  }
  const buf = scratch.colBuf;
  for (let y = 0; y < p.height; y++) buf[y] = s.grid[y * p.width + x];
  return buf.subarray(0, p.height);
}

function lineClue(p: Puzzle, id: number): number[] {
  return id < p.height ? p.rowClues[id] : p.colClues[id - p.height];
}

// Propagate from the given dirty lines. Returns 1 solved, 0 stalled,
// -1 contradiction. `forced` reuses the shared scratch buffer.
function propagate(s: State, p: Puzzle, dirty: number[]): number {
  const total = p.height + p.width;
  const inQueue = new Uint8Array(total);
  const queue: number[] = [];
  for (const id of dirty) {
    if (!inQueue[id]) {
      inQueue[id] = 1;
      queue.push(id);
    }
  }
  while (queue.length > 0) {
    const id = queue.pop()!;
    inQueue[id] = 0;
    const isRow = id < p.height;
    const idx = isRow ? id : id - p.height;
    if ((isRow ? s.rowU[idx] : s.colU[idx]) === 0) continue;
    work.used++;
    if (work.used > work.limit) return 0;
    const cells = lineCells(s, p, id);
    const clue = lineClue(p, id);
    ensureScratch(clue.length, cells.length);
    // Read forced fresh: ensureScratch may have grown (replaced) it.
    const forced = scratch.forced;
    if (!solveLine(cells, clue, forced)) return -1;
    const n = cells.length;
    for (let k = 0; k < n; k++) {
      if (forced[k] === UNKNOWN) continue;
      const x = isRow ? k : idx;
      const y = isRow ? idx : k;
      if (s.grid[y * p.width + x] !== UNKNOWN) continue;
      setCell(s, p, x, y, forced[k]);
      const cross = isRow ? p.height + x : y;
      if (!inQueue[cross]) {
        inQueue[cross] = 1;
        queue.push(cross);
      }
    }
  }
  return s.unknown === 0 ? 1 : 0;
}

// The line with the fewest unknown cells (rows before columns, lowest index
// on ties). Returns its id and unknown count.
function pickLine(s: State, p: Puzzle): { id: number; unknowns: number } {
  let bestId = -1;
  let bestU = Infinity;
  for (let y = 0; y < p.height; y++) {
    if (s.rowU[y] > 0 && s.rowU[y] < bestU) {
      bestU = s.rowU[y];
      bestId = y;
    }
  }
  for (let x = 0; x < p.width; x++) {
    if (s.colU[x] > 0 && s.colU[x] < bestU) {
      bestU = s.colU[x];
      bestId = p.height + x;
    }
  }
  return { id: bestId, unknowns: bestU };
}

// All unknown cells of a line, in index order, as [x, y] pairs.
function unknownCellsOf(s: State, p: Puzzle, id: number): [number, number][] {
  const out: [number, number][] = [];
  if (id < p.height) {
    const y = id;
    for (let x = 0; x < p.width; x++) {
      if (s.grid[y * p.width + x] === UNKNOWN) out.push([x, y]);
    }
  } else {
    const x = id - p.height;
    for (let y = 0; y < p.height; y++) {
      if (s.grid[y * p.width + x] === UNKNOWN) out.push([x, y]);
    }
  }
  return out;
}

// Probe every unknown cell of a line: tentatively set it, propagate a copy,
// and fix the opposite value when the trial contradicts. Returns the line
// ids touched by fixes, plus the cell whose trial propagation fixed the
// most cells (and which value did it), for branching when probing fixes
// nothing. The caller re-propagates from the touched lines.
function probeLine(
  s: State,
  p: Puzzle,
  id: number,
): { touched: number[]; best: [number, number, number, number] | null } {
  const touched = new Set<number>();
  let best: [number, number, number, number] | null = null;
  let bestProgress = -1;
  for (const [x, y] of unknownCellsOf(s, p, id)) {
    if (s.grid[y * p.width + x] !== UNKNOWN) continue;
    let badFilled = false;
    let badEmpty = false;
    let progressFilled = -1;
    let progressEmpty = -1;
    for (const v of [FILLED, EMPTY]) {
      const child = copyState(s);
      setCell(child, p, x, y, v);
      const r = propagate(child, p, [y, p.height + x]);
      if (r === -1) {
        if (v === FILLED) badFilled = true;
        else badEmpty = true;
      } else {
        const progress = s.unknown - child.unknown;
        if (v === FILLED) progressFilled = progress;
        else progressEmpty = progress;
      }
      if (work.used > work.limit) return { touched: [...touched], best };
    }
    const fixed = (badFilled && !badEmpty) || (badEmpty && !badFilled);
    if (badFilled && !badEmpty) {
      setCell(s, p, x, y, EMPTY);
      touched.add(y);
      touched.add(p.height + x);
    } else if (badEmpty && !badFilled) {
      setCell(s, p, x, y, FILLED);
      touched.add(y);
      touched.add(p.height + x);
    }
    // Only a cell that stays unknown is a branch candidate: a cell this
    // probe just fixed must never be branched on again.
    if (!fixed) {
      if (progressFilled > bestProgress) {
        bestProgress = progressFilled;
        best = [x, y, FILLED, progressFilled];
      }
      if (progressEmpty > bestProgress) {
        bestProgress = progressEmpty;
        best = [x, y, EMPTY, progressEmpty];
      }
    }
  }
  return { touched: [...touched], best };
}

// Full probing: test every unknown cell in both values, propagating a
// copy each time, and fix the opposite value when a trial contradicts.
// Repeats to a fixed point. This is the workhorse for medium puzzles:
// each round fixes the cells the cascade has newly forced, and the count
// fixed per round grows as the grid fills in. Stops when a round fixes
// almost nothing (the puzzle is too unconstrained for probing to bite)
// or the work budget runs out.
function fullProbe(s: State, p: Puzzle, allLines: number[]): void {
  for (let round = 0; round < 16; round++) {
    if (work.used > work.limit || s.unknown === 0) return;
    let fixed = 0;
    const cells: [number, number][] = [];
    for (let y = 0; y < p.height; y++) {
      for (let x = 0; x < p.width; x++) {
        if (s.grid[y * p.width + x] === UNKNOWN) cells.push([x, y]);
      }
    }
    for (const [x, y] of cells) {
      if (s.grid[y * p.width + x] !== UNKNOWN) continue;
      let badFilled = false;
      let badEmpty = false;
      for (const v of [FILLED, EMPTY]) {
        const child = copyState(s);
        setCell(child, p, x, y, v);
        if (propagate(child, p, [y, p.height + x]) === -1) {
          if (v === FILLED) badFilled = true;
          else badEmpty = true;
        }
        if (work.used > work.limit) return;
      }
      if (badFilled && !badEmpty) {
        setCell(s, p, x, y, EMPTY);
        fixed++;
      } else if (badEmpty && !badFilled) {
        setCell(s, p, x, y, FILLED);
        fixed++;
      }
    }
    propagate(s, p, allLines);
    if (fixed < 3) return;
  }
}

// Depth-first search. Returns true when the state was solved in place.
// `dirty` is the set of lines that still need solving on entry. Branching
// is guided by the placement marginals: the unknown cell whose combined
// marginal is most extreme is the one a guess is most likely to get right,
// and its likely value is tried first. (Trying FILLED first everywhere is
// wrong most of the time: a line's first cell, for instance, is filled
// only when its first block starts at position 0.)
function search(s: State, p: Puzzle, dirty: number[]): boolean {
  for (;;) {
    const r = propagate(s, p, dirty);
    if (r === -1) return false;
    if (r === 1) return true;
    if (work.used > work.limit) return false;

    const pick = pickLine(s, p);
    // Defensive: no line with unknowns means the state is solved or the
    // counts are off; either way, do not crash the whole run over it.
    if (pick.id === -1) return s.unknown === 0;
    const cells = lineCells(s, p, pick.id);
    const clue = lineClue(p, pick.id);
    const placements = countPlacements(cells, clue, 64);

    if (placements > 1 && placements <= 64) {
      // Branch over the line's few consistent placements.
      const list: Int8Array[] = [];
      enumPlacements(cells, clue, list);
      for (const pl of list) {
        const child = copyState(s);
        const isRow = pick.id < p.height;
        const idx = isRow ? pick.id : pick.id - p.height;
        const childDirty = new Set<number>([pick.id]);
        for (let k = 0; k < pl.length; k++) {
          const x = isRow ? k : idx;
          const y = isRow ? idx : k;
          if (child.grid[y * p.width + x] === UNKNOWN) {
            setCell(child, p, x, y, pl[k]);
            childDirty.add(isRow ? p.height + x : y);
          }
        }
        if (search(child, p, [...childDirty])) {
          copyInto(s, child);
          return true;
        }
        if (work.used > work.limit) return false;
      }
      return false;
    }

    if (pick.unknowns <= 12) {
      // Near completion, probe the line's cells: a fix restarts
      // propagation from the lines the fixes touched.
      const { touched } = probeLine(s, p, pick.id);
      if (touched.length > 0) {
        dirty = touched;
        continue;
      }
      if (work.used > work.limit) return false;
    } else {
      // Probe the picked line. A trial that fixes many cells is a strong
      // signal: correct guesses cascade, wrong ones fix almost nothing
      // (a single wrong cell does not contradict; several do). So when a
      // trial fixes a lot, branch on that cell and value at once, instead
      // of discarding the lead by merely looping on the free fixes.
      const { touched, best } = probeLine(s, p, pick.id);
      if (best !== null && best[3] >= 8) {
        const [bx, by, bv] = best;
        const order = bv === FILLED ? [FILLED, EMPTY] : [EMPTY, FILLED];
        const branchDirty = new Set<number>(touched);
        branchDirty.add(by);
        branchDirty.add(p.height + bx);
        for (const v of order) {
          const child = copyState(s);
          setCell(child, p, bx, by, v);
          if (search(child, p, [...branchDirty])) {
            copyInto(s, child);
            return true;
          }
          if (work.used > work.limit) return false;
        }
        return false;
      }
      if (touched.length > 0) {
        dirty = touched;
        continue;
      }
      if (work.used > work.limit) return false;
    }

    // Branch on the unknown cell with the most extreme combined marginal.
    let bx = -1;
    let by = -1;
    let bestScore = -1;
    let bestVal = FILLED;
    for (let y = 0; y < p.height; y++) {
      for (let x = 0; x < p.width; x++) {
        if (s.grid[y * p.width + x] !== UNKNOWN) continue;
        const g = p.guide[y * p.width + x];
        const score = Math.abs(g - 0.5);
        if (score > bestScore) {
          bestScore = score;
          bx = x;
          by = y;
          bestVal = g >= 0.5 ? FILLED : EMPTY;
        }
      }
    }
    const order = bestVal === FILLED ? [FILLED, EMPTY] : [EMPTY, FILLED];
    for (const v of order) {
      const child = copyState(s);
      setCell(child, p, bx, by, v);
      if (search(child, p, [by, p.height + bx])) {
        copyInto(s, child);
        return true;
      }
      if (work.used > work.limit) return false;
    }
    return false;
  }
}

// ---------------------------------------------------------------------------
// Puzzle parsing and driver.
// ---------------------------------------------------------------------------
function parsePuzzle(text: string): Puzzle {
  const lines = text.trim().split('\n');
  const [width, height] = lines[0].trim().split(/\s+/).map(Number);
  const clue = (l: string): number[] =>
    l.trim() === '0' ? [] : l.trim().split(/\s+/).map(Number);
  const rowClues = lines.slice(1, 1 + height).map(clue);
  const colClues = lines.slice(1 + height, 1 + height + width).map(clue);
  return { width, height, rowClues, colClues, guide: new Float64Array(0) };
}

// Combined row+column placement marginals for every cell, merged by adding
// log-odds (the two lines' placement distributions treated as independent
// evidence). Computed once from the bare clues, before any cell is fixed.
function computeGuide(p: Puzzle): void {
  const { width: w, height: h } = p;
  const guide = new Float64Array(w * h);
  const blankRow = new Int8Array(w);
  const blankCol = new Int8Array(h);
  const rowM: (Float64Array | null)[] = [];
  for (let y = 0; y < h; y++) {
    const mg = lineMarginals(blankRow, p.rowClues[y]);
    rowM.push(mg ? mg.slice() : null);
  }
  const colM: (Float64Array | null)[] = [];
  for (let x = 0; x < w; x++) {
    const mg = lineMarginals(blankCol, p.colClues[x]);
    colM.push(mg ? mg.slice() : null);
  }
  const clamp = (v: number): number =>
    v < 1e-6 ? 1e-6 : v > 1 - 1e-6 ? 1 - 1e-6 : v;
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      const pr = rowM[y] ? rowM[y]![x] : 0.5;
      const pc = colM[x] ? colM[x]![y] : 0.5;
      const logit =
        Math.log(clamp(pr) / (1 - clamp(pr))) +
        Math.log(clamp(pc) / (1 - clamp(pc)));
      guide[y * w + x] = 1 / (1 + Math.exp(-logit));
    }
  }
  p.guide = guide;
}

function main(): void {
  const ids = readdirSync(INPUT_DIR)
    .sort()
    .filter((id) => /^i\d+$/.test(id));
  const puzzles = ids.map((id) => ({
    id,
    puzzle: parsePuzzle(readFileSync(join(INPUT_DIR, id, 'puzzle.txt'), 'utf8')),
  }));
  // Small puzzles first: they are cheap, and the big ones keep the rest of
  // the work budget.
  puzzles.sort(
    (a, b) =>
      a.puzzle.width * a.puzzle.height - b.puzzle.width * b.puzzle.height,
  );
  for (const { id, puzzle } of puzzles) {
    // Every puzzle may use up to this much additional work. Small puzzles
    // use almost none of it; the cap only stops one hard puzzle from
    // starving the rest of the set. The biggest puzzles get a smaller cap:
    // they start so unconstrained that neither the search nor probing
    // makes headway on them, so a large budget there is only wall time.
    const cells = puzzle.width * puzzle.height;
    const share = cells <= 2500 ? 250000 : 100000;
    const puzzleLimit = Math.min(TOTAL_WORK, work.used + share);
    const state = newState(puzzle);
    computeGuide(puzzle);
    const allLines: number[] = [];
    for (let i = 0; i < puzzle.height + puzzle.width; i++) allLines.push(i);
    // Phase 1: the search on its own. Easy puzzles solve here for very
    // little work, and so do the ones the search suits.
    work.limit = Math.min(puzzleLimit, work.used + 50000);
    search(state, puzzle, allLines);
    if (state.unknown > 0) {
      // Phase 2: full probing collapses what it can. It is the only thing
      // that cracks the medium puzzles the search alone cannot finish.
      work.limit = puzzleLimit;
      fullProbe(state, puzzle, allLines);
    }
    if (state.unknown > 0) {
      // Phase 3: the search on the probed state. When probing left only
      // a small remainder it can finish, so it gets the full remaining
      // budget; when a huge remainder is left the puzzle is almost
      // certainly beyond reach, so only a short attempt is spent on it.
      work.limit =
        state.unknown > 800
          ? Math.min(puzzleLimit, work.used + 20000)
          : puzzleLimit;
      search(state, puzzle, allLines);
    }
    work.limit = puzzleLimit;
    const rows: string[] = [];
    for (let y = 0; y < puzzle.height; y++) {
      let line = '';
      for (let x = 0; x < puzzle.width; x++) {
        line += state.grid[y * puzzle.width + x] === FILLED ? '#' : '.';
      }
      rows.push(line);
    }
    mkdirSync(join(OUTPUT_DIR, id), { recursive: true });
    writeFileSync(join(OUTPUT_DIR, id, 'solution.txt'), rows.join('\n') + '\n');
  }
}

main();
