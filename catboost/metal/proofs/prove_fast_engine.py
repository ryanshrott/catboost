#!/usr/bin/env python3
"""Machine-checked proofs about the Metal fast engine's core arithmetic.

    pip install z3-solver
    python catboost/metal/proofs/prove_fast_engine.py

Every property is stated for all inputs, negated, and given to the Z3 solver: "unsat"
means no counterexample exists. The few finite ones are checked exhaustively.

The proofs are about models of the code written in this file. To keep the models
and the code together, each proof names the source lines it models, and fails if
they are no longer in the source word for word (whitespace aside). --self-test also
breaks each model in a way a bug would, and requires the proof to fail.

What is and is not covered is listed in docs/fast_engine_proofs.md.
"""
import argparse
import pathlib
import re
import sys

import z3

ROOT = pathlib.Path(__file__).resolve().parents[1]
SOURCES = {
    'gpu': ROOT / 'native' / 'metal_fast.mm',
    'gpu.h': ROOT / 'native' / 'metal_fast.h',
    'host': ROOT / 'train_lib' / 'fast_train.cpp',
    'cuda_random': ROOT.parent / 'cuda' / 'cuda_util' / 'kernel' / 'random_gen.cuh',
    'cuda_score': ROOT.parent / 'cuda' / 'methods' / 'kernel' / 'score_calcers.cuh',
}
TILE_ROWS = 8192
QUANTA = 1 << 17
WORDS_PER_GROUP = {1: 8, 4: 2, 8: 1}
THREADS = 256
PROOFS = []


class ProofFailed(Exception):
    pass


class Undecided(ProofFailed):
    """Not proved, but not refuted either: no evidence that a broken model is caught."""


def squeeze(text):
    return re.sub(r'\s+', ' ', text)


def models(source, *fragments):
    text = squeeze(SOURCES[source].read_text())
    for fragment in fragments:
        if squeeze(fragment) not in text:
            raise Undecided(f'the modelled code changed in {SOURCES[source].name}: {fragment}')


def prove(claim, *assumptions, timeout=120):
    solver = z3.Solver()
    solver.set('timeout', timeout * 1000)
    solver.add(*assumptions)
    if solver.check() != z3.sat:                # never prove something from nothing
        raise Undecided('the assumptions are contradictory or undecided')
    solver.add(z3.Not(claim))
    result = solver.check()
    if result == z3.sat:
        raise ProofFailed(f'counterexample: {solver.model()}')
    if result != z3.unsat:
        raise Undecided(solver.reason_unknown())


def proof(*mutations):
    """Registers a proof. Each mutation is a keyword argument that must break it."""
    def register(function):
        PROOFS.append((function, mutations))
        return function
    return register


@proof(dict(tile_rows=2 * TILE_ROWS), dict(quanta=4 * QUANTA))
def tile_sums_fit_in_int32(tile_rows=TILE_ROWS, quanta=QUANTA):
    """No histogram cell of a tile can overflow its 32-bit counter, whatever the data."""
    models('gpu.h', 'constexpr uint32_t TileRows = 8192;')
    models('host', 'constexpr double HistogramQuanta = 131072.0;',
           'const double gradientFactor = gradientLimit > 0 ? HistogramQuanta / gradientLimit : 1.0;',
           'jobs[nJobs++] = {start, Min(start + TileRows, end), HistSlots + scratch++, 0};')
    models('gpu', 'const int g = gw[2 * row], wt = gw[2 * row + 1];',
           'atomic_fetch_add_explicit(h + c, g, memory_order_relaxed);',
           'sum_g = atomic_load_explicit(total, memory_order_relaxed) - sum_g;')
    n, s, v, t = z3.Ints('n s v t')
    # Induction over the rows added so far, in any order: |sum| <= rows * quanta.
    prove(z3.And(s + v <= (n + 1) * quanta, s + v >= -(n + 1) * quanta),
          n >= 0, s <= n * quanta, s >= -n * quanta, v <= quanta, v >= -quanta)
    top = tile_rows * quanta
    prove(z3.And(s >= -2 ** 31, s < 2 ** 31), s <= top, s >= -top)
    # Two-bin features: bin 0 is the total minus bin 1. Both are sums over rows of the
    # tile, bin 1 over n of them, so the difference is a sum over the other rows.
    prove(z3.And(t - s <= top, t - s >= -top, t - s >= -2 ** 31, t - s < 2 ** 31),
          n >= 0, n <= tile_rows, t - s <= (tile_rows - n) * quanta, t - s >= -(tile_rows - n) * quanta)


@proof(dict(limit_error=z3.Q(1, 131072)))
def rounded_rows_stay_within_the_quanta(limit_error=z3.Q(1, 2 ** 50)):
    """A row's integer gradient or weight never exceeds 2^17, rounding errors included."""
    models('host', 'std::floor(g + double(hash >> 40) * (1.0 / 16777216.0)) : std::rint(g));',
           'constexpr double exactFrom = 128.0;',
           'const bool ditherGradient = std::fabs(g) < exactFrom, ditherWeight = !unit && w < exactFrom;')
    x, limit, e1, e2, u = z3.Reals('x limit e1 e2 u')
    out = z3.Int('out')
    # g = x * (2^17 / limit), two correctly rounded double operations.
    share = z3.Real('share')
    bound = z3.And(e1 >= -limit_error, e1 <= limit_error, e2 >= -limit_error, e2 <= limit_error)
    g = z3.Real('g')
    product = share * QUANTA
    near = z3.And(g <= product + 3 * QUANTA * limit_error, g >= product - 3 * QUANTA * limit_error)
    prove(z3.And(out <= QUANTA, out >= -QUANTA), share <= 1, share >= -1, near, bound,
          z3.ToReal(out) <= g + z3.Q(1, 2), z3.ToReal(out) >= g - z3.Q(1, 2))
    # Randomized rounding: floor(g + u), 0 <= u < 1, only below 128 quanta.
    prove(z3.And(out <= 128, out >= -128), g < 128, g > -128, u >= 0, u < 1,
          z3.ToReal(out) <= g + u, z3.ToReal(out) > g + u - 1)


@proof(dict(multiplier=36968), dict(swap=True))
def noise_generator_is_cudas(multiplier=36969, swap=False):
    """The integer steps of the score noise are CUDA's, for all 2^64 seeds."""
    step = ('v = 36969 * (v & 0xFFFF) + (v >> 16);', 'u = 18000 * (u & 0xFFFF) + (u >> 16);')
    models('cuda_random', *step, 'ui32 v = *seed >> 32;', 'ui32 u = *seed & 0xFFFFFFFF;',
           '*seed = ((ui64) v << 32) | (ui64) u;', 'return ((v << 16) + u) * 2.328306435996595e-10;')
    models('cuda_score', 'AdvanceSeed(&seed, 4);')
    models('host', *step, 'ui32 v = seed >> 32, u = seed & 0xFFFFFFFF;',
           'return static_cast<ui32>((v << 16) + u) * 2.328306435996595e-10;',
           'for (ui32 i = 0; i < 4; ++i) advance();')
    seed = z3.BitVec('seed', 64)

    def cuda(state):
        v, u = z3.Extract(31, 0, z3.LShR(state, 32)), z3.Extract(31, 0, state & 0xFFFFFFFF)
        v = 36969 * (v & 0xFFFF) + z3.LShR(v, 16)
        u = 18000 * (u & 0xFFFF) + z3.LShR(u, 16)
        return (z3.ZeroExt(32, v) << 32) | z3.ZeroExt(32, u)

    def metal(v, u):
        v = multiplier * (v & 0xFFFF) + z3.LShR(v, 16)
        u = 18000 * (u & 0xFFFF) + z3.LShR(u, 16)
        return (u, v) if swap else (v, u)

    def halves(state):
        return z3.Extract(63, 32, state), z3.Extract(31, 0, state)

    # One step from any state is the same, so any number of steps is.
    v, u = halves(seed)
    a, b = metal(v, u)
    c, d = halves(cuda(seed))
    prove(z3.And(a == c, b == d, (a << 16) + b == (c << 16) + d), z3.BoolVal(True))


@proof(dict(shift_error=1))
def packed_values_read_back(shift_error=0):
    """Read(Write(value)) == value, no other column changes, and the GPU reads the same."""
    models('host', 'return (Data[row * Words + column / perWord] >> ((column % perWord) * Bits)) & ((1u << Bits) - 1u);',
           'Data[row * Words + column / perWord] |= value << ((column % perWord) * Bits);')
    models('gpu', 'const uint bin = (word >> (k * BITS)) & MASK;', '#define FPW (32 / BITS)',
           '#define MASK ((1u << BITS) - 1u)')
    for bits in (1, 4, 8):
        word, value = z3.BitVecs('word value', 32)
        a, b = z3.BitVecs('a b', 32)
        per_word, mask = 32 // bits, z3.BitVecVal((1 << bits) - 1, 32)

        def read(w, k):
            return z3.LShR(w, k * bits) & mask

        written = word | (value << (a * bits + shift_error))
        prove(z3.And(read(written, a) == value, z3.Implies(b != a, read(written, b) == read(word, b))),
              z3.ULT(a, per_word), z3.ULT(b, per_word), z3.ULE(value, mask), read(word, a) == 0)


@proof(dict(half=8), dict(drop_last=True))
def paired_counting_equals_single(half=16, drop_last=False):
    """4-bit features counted in pairs give every feature the sums it would get alone."""
    models('gpu', 'const uint c = 2 * (((j * 4 + k) << 8) + ((word >> (k * 8)) & 255u));',
           'const uint local = c >> BITS, odd = local & 1u;',
           'const uint first = ((local >> 1) << 8) + (odd ? bin << 4 : bin);',
           'for (uint other = 0; other < 16; ++other) {',
           'const uint from = 2 * (first + (odd ? other : other << 4));',
           '#define PAIR_CELLS (WPG * 4 << 8)')
    word, j, feature, bin_ = z3.BitVecs('word j feature bin', 32)
    words = WORDS_PER_GROUP[4]
    local = feature                                   # position of the feature in the group
    odd = local & 1
    first = (z3.LShR(local, 1) << 8) + z3.If(odd == 1, bin_ << 4, bin_)
    used = [first + z3.If(odd == 1, z3.BitVecVal(o, 32), z3.BitVecVal(o << 4, 32))
            for o in range(half - (1 if drop_last else 0))]
    # A row adds (g, w) to one cell per byte. Over the cells that are read for
    # (feature, bin), it is counted once if the feature has that value, else never.
    # Sums of equal terms are equal, so this makes the totals equal as well.
    k = z3.BitVec('k', 32)
    value = z3.LShR(word, (feature & 7) * 4) & 15
    cell = ((j * 4 + k) << 8) + (z3.LShR(word, k * 8) & 255)
    hits = z3.Sum([z3.If(cell == u, 1, 0) for u in used])
    mine = z3.And(j == z3.LShR(feature, 3), k == z3.LShR(feature & 7, 1))
    prove(hits == z3.If(z3.And(mine, value == bin_), 1, 0),
          z3.ULT(j, words), z3.ULT(k, 4), z3.ULT(feature, words * 8), z3.ULT(bin_, 16))
    # All cells read are inside the table.
    prove(z3.And([z3.ULT(u, words * 4 << 8) for u in used]), z3.ULT(feature, words * 8), z3.ULT(bin_, 16))


@proof(dict(clear=2))
def set_bits_are_visited_once(clear=1):
    """The loop over the set bits of a one-bit word visits exactly the set bits."""
    models('gpu', 'while (word) {', 'const uint c = 2 * (((j * FPW + ctz(word)) << 1) + 1u);', 'word &= word - 1u;')
    word, bit = z3.BitVecs('word bit', 32)
    lowest = word & -word                             # 1 << ctz(word)
    after = word & (word - clear)
    mask = z3.BitVecVal(1, 32) << bit
    prove(z3.And(lowest != 0, lowest & (lowest - 1) == 0, word & lowest == lowest,     # one set bit is taken
                 after & lowest == 0,                                                  # and removed
                 z3.Implies(mask != lowest, after & mask == word & mask),              # the others stay
                 z3.ULT(after, word)),                                                 # so the loop ends
          word != 0, z3.ULT(bit, 32))


@proof(dict(stride=THREADS - 1), dict(pack=0))
def histogram_writes_are_in_bounds_and_disjoint(stride=THREADS, pack=1):
    """Histogram cells: in bounds, one writer each, and each written with its own sums."""
    models('gpu', '#define LCELLS (WPG * FPW << BITS)', 'for (uint c = tid; c < LCELLS; c += TG) {',
           'const uint f = w0 * FPW + (c >> BITS);', 'if (f >= p.features) continue;',
           'const uint bin = c & MASK;', 'if (bin >= offsets[f + 1] - off) continue;',
           'const ulong cell = (slot_base + off + bin) * 2;', 'const ulong slot_base = ulong(job.slot) * p.cells;',
           'const uint c = 2 * (((j * FPW + k) << BITS) + bin);',
           'return bits == 1 ? 8 : bits == 4 ? 2 : 1;', 'offsets[f] = cells;', 'cells += desc.BinCounts[f];',
           'const uint64_t slots = uint64_t(desc.MaxLeaves) + Scratch;', 'constexpr uint32_t ThreadsPerGroup = 256;')
    for bits, words in WORDS_PER_GROUP.items():
        per_word = 32 // bits
        cells = words * per_word << bits
        j, k, bin_, c = z3.BitVecs('j k bin c', 32)
        mask = (1 << bits) - 1
        local = ((j * per_word + k) << bits) + bin_
        # Counting and writing use the same cell for a (feature, bin), inside the table.
        prove(z3.And(z3.ULT(local, cells), z3.LShR(local, bits) == j * per_word + k, local & mask == bin_),
              z3.ULT(j, words), z3.ULT(k, per_word), z3.ULE(bin_, mask))
        # Threads: every local cell is cleared and written by exactly one of them.
        t1, t2, a, b, x = z3.Ints('t1 t2 a b x')
        prove(z3.And(t1 == t2, a == b), t1 >= 0, t1 < THREADS, t2 >= 0, t2 < THREADS, a >= 0, b >= 0,
              t1 + a * stride == t2 + b * stride, t1 + a * stride < cells)
        prove(z3.And(x - (x / THREADS) * THREADS >= 0, x - (x / THREADS) * THREADS < THREADS), x >= 0)
    # Device cells. offsets is increasing, so different features have separate ranges.
    slot, slot2, slots, total, off, off2, size, size2, b1, b2 = z3.Ints('slot slot2 slots total off off2 size size2 b1 b2')
    ranges = [off >= 0, size >= 0, off + size <= total, b1 >= 0, b1 < size, slot >= 0, slot < slots,
              off2 >= 0, size2 >= 0, off2 + size2 <= total, b2 >= 0, b2 < size2, slot2 >= 0, slot2 < slots]
    cell, cell2 = slot * total + off + b1, slot2 * total + off2 + b2
    prove(z3.And(cell >= 0, cell < slots * total), *ranges)
    same = z3.And(slot == slot2, z3.Or(z3.And(off == off2, size == size2), off + size <= off2, off2 + size2 <= off))
    if pack:
        prove(z3.Implies(cell == cell2, z3.And(off == off2, b1 == b2)), same, *ranges)
        gap = z3.Int('gap')
        prove(slot * total + off + b1 != (slot + gap) * total + off2 + b2, gap >= 1, total > 0, *ranges)
    else:                                             # overlapping feature ranges
        prove(z3.Implies(cell == cell2, z3.And(off == off2, b1 == b2)), slot == slot2, *ranges)


@proof(dict(scratch_extra=-1, factor=1))
def jobs_cover_each_leaf_and_fit(scratch_extra=4, factor=2):
    """Tiles split each leaf exactly, get separate slots, and always fit the tables."""
    models('host', 'const ui32 tiles = end - begin <= TileRows ? 1 : (end - begin + TileRows - 1) / TileRows;',
           'for (ui32 start = begin; start < end; start += TileRows) {',
           'jobs[nJobs++] = {start, Min(start + TileRows, end), HistSlots + scratch++, 0};',
           'reduces[nReduces++] = {slot, HistSlots + first, scratch - first, 0};',
           'if (!LearnRows || AllRows >= (ui64(1) << 31))')
    models('gpu', 'Scratch = 2 * (rows / TileRows) + 4;', 'JobCap = 2 * maxLeaves + rows / TileRows + 8;')
    T = TILE_ROWS
    begin, end, row, tile, other = z3.Ints('begin end row tile other')
    size = end - begin
    tiles = z3.If(size <= T, 1, (size + T - 1) / T)

    def inside(i):
        start = begin + i * T
        return z3.And(i >= 0, i < tiles, row >= start, row < z3.If(start + T < end, start + T, end))

    leaf = [begin >= 0, end >= begin, end < 2 ** 31]
    # The tile that holds a row exists and is the only one; no tile holds other rows.
    prove(inside((row - begin) / T), row >= begin, row < end, *leaf)
    prove(z3.And(tile == other, row >= begin, row < end), inside(tile), inside(other), *leaf)
    prove(size + T - 1 < 2 ** 32, *leaf)                                   # no 32-bit wrap
    # Capacity, by induction over the leaves: r rows and m leaves seen so far.
    r, m, scratch, jobs, n, rows, leaves = z3.Ints('r m scratch jobs n rows leaves')
    count = z3.If(n <= T, 1, (n + T - 1) / T)
    used = z3.If(n <= T, 0, count)
    f = z3.Int('f')                                   # sum of n_i / T over the leaves
    prove(z3.And(scratch + used <= factor * (f + n / T), jobs + count <= m + 1 + (f + n / T), T * (f + n / T) <= r + n),
          n >= 0, r >= 0, m >= 0, f >= 0, scratch <= factor * f, jobs <= m + f, T * f <= r)
    prove(z3.And(scratch <= 2 * (rows / T) + scratch_extra, jobs <= 2 * leaves + rows / T + 8),
          scratch >= 0, f >= 0, scratch <= 2 * f, jobs <= m + f, T * f <= rows, m <= leaves, rows >= 0, m >= 0)


@proof(dict(wrong_side=True))
def sibling_slots_hold_the_right_children(wrong_side=False):
    """The smaller child is counted, its sibling is parent minus it, each in its own slot."""
    models('host', 'source = right <= left ? i + half : i;', 'smallIsRight[i] = source == i + half;', 'slot = i + half;')
    models('gpu', 'float2 other = parent - small;', 'if (small_is_right[gid.y]) { hist[a] = other.x; hist[a + 1] = other.y; }',
           'hist[a] = small.x; hist[a + 1] = small.y; hist[b] = other.x; hist[b + 1] = other.y;',
           'const ulong b = (ulong(gid.y + p.half_leaves) * p.cells + gid.x) * 2;')
    left, right, hl, hr = z3.Ints('left right hl hr')
    small_is_right = right <= left
    small = z3.If(small_is_right, hr, hl)             # histogram of the counted child
    other = (hl + hr) - small                         # slot i held the parent
    flag = z3.Not(small_is_right) if wrong_side else small_is_right
    a, b = z3.If(flag, other, small), z3.If(flag, small, other)
    counted = z3.If(small_is_right, right, left)
    prove(z3.And(a == hl, b == hr, 2 * counted <= left + right), left >= 0, right >= 0)
    # Pairs of slots written by different threads do not overlap.
    i, k, half = z3.Ints('i k half')
    prove(z3.And(i != k + half, k != i + half, z3.Implies(i != k, i + half != k + half)),
          i >= 0, i < half, k >= 0, k < half)


@proof(dict(small_totals=257))
def ctr_codes_are_unambiguous(small_totals=255):
    """CTR state codes: exact and distinct below 255 rows, in range and ordered above."""
    models('host', 'static constexpr ui32 SmallTotals = 255;', 'static constexpr ui32 Codes = 65536;',
           'if (Y_LIKELY(total < SmallTotals)) return total * (total + 1) / 2 + good;',
           'bucket = Min<ui32>(7, 2 * (top - 8) + ((total >> (top - 1)) & 1) + 1);',
           'return 32768 | (bucket << 12) | Min<ui32>(ratio, 4095);')
    # Finite, so checked completely.
    codes = [t * (t + 1) // 2 + g for t in range(small_totals) for g in range(t + 1)]
    if sorted(codes) != list(range(len(codes))) or codes[-1] >= 32768:
        raise ProofFailed('two states share a code, or a code reaches the range of large totals')
    # Large totals: the bucket for every possible position of the top bit.
    total, bucket, ratio = z3.BitVecs('total bucket ratio', 32)
    for top in range(8, 32):
        raw = 2 * (top - 8) + z3.If(z3.LShR(total, top - 1) & 1 == 1, z3.BitVecVal(1, 32), z3.BitVecVal(0, 32)) + 1
        prove(z3.And(z3.UGE(z3.If(z3.ULT(raw, 7), raw, 7), 1), z3.ULE(z3.If(z3.ULT(raw, 7), raw, 7), 7)),
              z3.LShR(total, top) == 1)
    clipped = z3.If(z3.ULT(ratio, 4095), ratio, z3.BitVecVal(4095, 32))
    code = 32768 | (bucket << 12) | clipped
    prove(z3.And(z3.UGE(code, 32768), z3.ULT(code, 65536), z3.LShR(code, 12) & 7 == bucket, code & 4095 == clipped),
          z3.ULE(bucket, 7))


@proof(dict(shared=True))
def overlapped_blocks_never_share_a_written_buffer(shared=False):
    """GPU work allowed to overlap writes only buffers that belong to its own block."""
    text = SOURCES['gpu'].read_text()
    # Which buffers a kernel can write: pointer parameters that are not const.
    writes = {}
    for match in re.finditer(r'kernel void (\w+)\((.*?)\)\s*\{', text, re.S):
        parameters = re.findall(r'((?:const )?device|constant)\s+\w+\s*[*&]\s*(\w+)\s*\[\[buffer\((\d+)\)\]\]', match[2])
        if not parameters:
            raise ProofFailed(f'cannot read the parameters of {match[1]}')
        writes[match[1]] = {int(index) for kind, _, index in parameters if kind == 'device'}
    expected = {'Hist': {6}, 'Reduce': {0}, 'Sibling': {0}, 'ScorePartial': {3}, 'ScoreFinal': {1}}
    if writes != expected:
        raise ProofFailed(f'the kernels write other buffers than modelled: {writes}')
    # What is bound there: always a buffer of the block being encoded.
    own = {'block.Hist', 'block.Partial', 'block.Scores'}
    if shared:
        own.remove('block.Partial')
    pieces = {
        'Hist': text[text.index('void EncodeHistogram('):text.index('void EncodeReduce(')],
        'Reduce': text[text.index('void EncodeReduce('):text.index('void Dispatch2D(')],
        **{kernel: text[text.index(f'setComputePipelineState:{kernel}Kernel]'):].split('Dispatch2D', 1)[0]
           for kernel in ('Sibling', 'ScorePartial', 'ScoreFinal')},
    }
    for kernel, piece in pieces.items():
        bound = dict((int(i), b) for b, i in re.findall(r'setBuffer:Buffers\.at\(([\w.]+)\) offset:0 atIndex:(\d+)', piece))
        for index in writes[kernel]:
            if bound.get(index) not in own:
                raise ProofFailed(f'{kernel} writes {bound.get(index)}')
    # Those buffers are created per block, and every stage ends with a barrier.
    models('gpu', 'NewBuffer(slots * cells * 8, &block.Hist);', 'NewBuffer(uint64_t(ScoreChunks) * cells * 16, &block.Partial);',
           'NewBuffer(uint64_t(cells) * 16, &block.Scores);', 'const uint32_t handle = NextId++;', 'if (any) Barrier(encoder);',
           'if (Concurrent) [encoder memoryBarrierWithScope:MTLBarrierScopeBuffers];')


def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('--self-test', action='store_true', help='also require every proof to fail on a broken model')
    options = parser.parse_args()
    failed = 0
    for function, mutations in PROOFS:
        try:
            function()
            print(f'PROVED  {function.__name__}: {function.__doc__}')
        except ProofFailed as error:
            failed += 1
            print(f'FAILED  {function.__name__}: {error}')
            continue
        for mutation in mutations if options.self_test else ():
            try:
                function(**mutation)
            except Undecided as error:
                failed += 1
                print(f'FAILED  {function.__name__} is undecided with {mutation}: {error}')
            except ProofFailed as error:
                print(f'        breaks as it should with {mutation}: {str(error)[:100]}'.replace('\n', ' '))
            else:
                failed += 1
                print(f'FAILED  {function.__name__} still holds with {mutation}')
    print(f'{len(PROOFS)} properties, {failed} failures')
    return 1 if failed else 0


if __name__ == '__main__':
    sys.exit(main())
