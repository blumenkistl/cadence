"""A long-term memory of records under a fixed budget of slots.

``LongTermMemory`` holds records, each a key (an encoded meaning) with a value, for one stream.
It reads in two stages, keeps what is used, and revises what is told again. It stands beside a
brain as the other standalone stores do: the caller tells it records and holds what it reads on
input coordinates of the moment (docs/memory.md, "A long-term memory of records").

**The coarse stage: a sparse address.** Every key is coded as pattern separation codes it
(``PatternSeparator``): a fixed random projection onto ``expansion`` units, each unit's weights
at unit length, of which the ``winners`` most driven are the key's address. Each unit keeps the
slots whose address holds it. A cue activates its own winners, every slot sums the active units
it listens to, and the ``candidates`` most driven slots go on. No slot's key is read at this
stage. A memory of at most ``direct`` slots has no coarse stage and scores every slot, which costs
less than the address up to about twice the address's units; so does ``candidates=0``.

**The fine stage: the recall memory's read.** Over the candidates alone,

    p_i = softmax_i(cue . K_i / temperature)

and the read is ``sum_i p_i V_i``, as ``Recall`` reads its slots. With ``cosine=True`` the score
is the cosine, ``cue . K_i / (|cue| |K_i|)``, so a key that holds the cue and more scores below the
cue's own key where the dot product ties them. The founder ``temperature=0`` reads the first
choice whole. Several heads read in turn under the recall memory's law: a slot
is read in full once per moment, so each head takes of every candidate at most the share the
heads before it left; at temperature 0 each head reads its first choice among the slots left.

**What stays: depth and recent use.** Every slot keeps three leaky sums and no count or time
stamp, in the form cadence#253 gives the fading of the associative store's records:

* ``deep``, the attention the reads gave it plus one per write, kept at ``1 - 1 / hold`` a
  moment;
* ``recent``, the reads' attention alone, kept at ``1 - 1 / idle`` a moment;
* ``faded``, how far the record has faded. Every moment (``moment``) it grows by

      idle_i / (1 + (deep_i / depth) ** ORDER),    idle_i = 1 / (1 + (recent_i / FLOOR) ** 2)

  and a read that attends the slot with weight ``p`` leaves ``1 - p`` of it.

A write into a full memory replaces the most faded slot: an idle shallow record goes first, a
record in use does not fade, and a deep one fades far more slowly. ``fade=False`` replaces the
slot written longest ago instead, as the recall memory drops its oldest slot.

**Revision.** A write first reads with its own key. Where its first choice holds a key at cosine
``revise`` or above, the write is that record told again: it rewrites the slot's key and value in
place and deepens it, so a fact that changed is current and no second copy stays behind.
``revise=0`` appends every write.

**An address of pairs (``pairs=units``, cadence#310).** The address above lists every slot under
each of its units, so a cue's units name a share of the slots that stays the same as the records
grow, and the coarse stage's work grows with the records. With ``pairs`` a record is filed under
every pair of its ``pairs`` most driven units, in a table of cells sized to the capacity. A cue's
``winners`` name the pairs it reads, and the slots found under them go on, those found under the
most pairs first. A record far from the cue shares a pair with it far more rarely than a unit, so
the slots a read touches grow far slower than the records. ``fill`` writes many records told once
in one pass.

**Heads with cues of their own (``read_each``) and chains (``chain``).** A question of several
parts gives each head its own cue: head ``h`` reads ``cues[h]`` among the slots the heads before
it left. A chain reads a record, lays its value on the next cue's coordinates and reads again, so
one record's content is the next read's cue.

**Keys held apart (``apart=width``).** Two facts whose keys are one key are one record: the
second write revises the first. With ``apart`` a write also takes the fact's ``source``, a row of
``apart`` values that its key was coded from, and keeps a signature of it: its ``SIGN`` most
driven units under a second fixed projection. A write whose key a record holds revises that
record only where the signatures agree; another signature is another fact, which takes a slot of
its own. A read that carries its ``source`` takes, among the records that tie at its best score,
the one whose signature it shares.
"""

from __future__ import annotations

import os
from collections.abc import Callable, Mapping
from copy import copy, deepcopy
from dataclasses import dataclass, field
from typing import Any, ClassVar

import numpy as np

from .record_heads import RecordHeads
from .resident import _on_host
from .stream import PatternSeparator, _left, _share
from .stream import columns as _columns

__all__ = ["LongTermMemory", "LongTermRead", "LongTermRecords"]

try:
    import numba

    _njit: Any = numba.njit
except ImportError:  # pragma: no cover
    _njit = None


def _count_pairs(units: Any, flat: Any, depth: Any, expansion: Any, bits: Any, capacity: Any,
                 hits: Any, touched: Any, ats: Any, tags: Any, held: Any) -> int:
    """The pair address's coarse stage in one compiled loop: every pair of the cue's sorted
    ``units`` reads its cell (``depth`` entries of ``flat``, the cells row after row), and each
    slot found under the pair's tag counts one in ``hits`` (to 255); the slots found are
    ``touched[:n]``. The same integers as ``LongTermMemory._pair_cells`` and the NumPy read
    make, pair by pair.

    The pairs go by blocks of ``len(ats)``, each in three passes. The first works out every
    pair's cell and tag and reads one entry of each cell, so the cells' rows are fetched side by
    side. The second reads the rows and keeps the slots under their pairs' tags, without a
    branch on what it reads. The third counts them. The cells are read by offset: a row taken
    as an array of its own would count a reference per pair."""
    many = np.uint64(len(flat) // depth)
    mask = np.uint64((1 << (32 - bits)) - 1)
    mix = np.uint64(0x9E3779B97F4A7C15)
    shift, low, up = np.uint64(32), np.uint64(24), np.uint64(bits)
    wide = np.uint64(expansion)
    block = len(ats)
    n = 0
    k = 0
    seen = np.uint32(0)
    last = len(units) - 1
    for i in range(last):
        base = np.uint64(units[i]) * wide
        for j in range(i + 1, len(units)):
            mixed = (base + np.uint64(units[j])) * mix
            at = np.int64(((mixed >> shift) * many) >> shift) * depth
            ats[k] = at
            tags[k] = np.uint32(((mixed >> low) & mask) << up)
            seen ^= flat[at]
            k += 1
            if k == block or (i == last - 1 and j == last):
                m = 0
                for p in range(k):
                    at, tag = ats[p], tags[p]
                    for d in range(depth):
                        slot = flat[at + d] ^ tag
                        held[m] = slot
                        m += slot < capacity
                for q in range(m):
                    slot = held[q]
                    count = hits[slot]
                    if count == 0:
                        touched[n] = slot
                        n += 1
                    if count < 255:
                        hits[slot] = count + 1
                k = 0
    tags[0] = seen  # the first pass's reads are kept: they fetch the rows
    return n


def _rows_on_lines(rows: int, depth: int, fill: int) -> np.ndarray:
    """``rows`` rows of ``depth`` uint32 entries, each row on memory lines of its own (a row of
    16 entries is one line of 64 bytes), every entry ``fill``."""
    raw = np.empty(rows * depth + 16, dtype=np.uint32)
    start = (-raw.ctypes.data % 64) // 4
    out = raw[start : start + rows * depth].reshape(rows, depth)
    out.fill(fill)
    return out


# the compiled coarse stage where Numba is installed (``CADENCE_FUSED=0`` forces the NumPy read)
_COUNT_PAIRS: Any = None
if _njit is not None and os.environ.get("CADENCE_FUSED", "1") != "0":
    _COUNT_PAIRS = _njit(cache=True)(_count_pairs)


def _norms(keys: np.ndarray) -> np.ndarray:
    """The length of each row of ``keys``, the same for a row read alone as among many."""
    rows = np.asarray(keys, dtype=np.float64)
    return np.asarray(np.sqrt((rows * rows).sum(axis=1)))


@dataclass
class LongTermRead:
    """One read of a ``LongTermMemory``: the candidate slots, and each head's weights over
    them."""

    slots: np.ndarray
    weights: list[np.ndarray]

    def first(self, head: int = 0) -> int:
        """The slot the head attends most; -1 for a read of nothing."""
        w = self.weights[head]
        return int(self.slots[int(np.argmax(w))]) if len(w) and w.max() > 0 else -1

    def mass(self, slot: int, head: int = 0) -> float:
        """The head's weight on ``slot``."""
        at = np.flatnonzero(self.slots == slot)
        return float(self.weights[head][at[0]]) if len(at) else 0.0


@dataclass
class LongTermMemory:
    """Records under a fixed budget of slots, read by a sparse address and then by content,
    kept by depth and recent use, revised where a key is told again (the module's docstring
    gives the laws).

    ``width`` and ``value_width`` are the widths of a key and a value, ``capacity`` the slots.
    ``temperature`` is the fine read's (0 reads the first choice whole), and ``cosine`` scores
    the fine read by the cosine in place of the dot product. ``candidates``,
    ``expansion`` and ``winners`` shape the coarse stage; a memory of at most ``direct`` slots
    (twice the expansion unless given), or one whose capacity the candidates hold, reads every
    slot. ``depth`` is the depth at which a record fades at half the rate,
    ``hold`` the moments the depth is kept over (8 capacities unless given; ``inf`` keeps the
    whole sum) and ``idle`` the moments the recent use is kept over (a sixteenth of the
    capacity unless given). ``revise`` is the cosine at which a written key is a held record
    told again. ``seed`` draws the address's projection, and ``dtype`` is the type the keys and
    values are held in (float64; float32 halves their bytes). ``pairs`` files a record under the
    pairs of its ``pairs`` most driven units in place of its units (0: the address of units), and
    ``apart`` is the width of a fact's source, whose signature tells two facts with one key apart
    (0: a key told again is its record told again). A record's strength (cadence#336): ``blend``
    moves a record told again toward the new take, ``familiar`` weighs a read toward deep
    records, ``keep`` is the depth past which a record is kept for good, ``forget`` the fade at
    which a record below it is forgotten, and ``novelty`` the tellings a write of a wholly new
    key counts as (0 for each: as without them).
    """

    width: int
    value_width: int
    capacity: int
    temperature: float = 0.0
    candidates: int = 256
    expansion: int = 8192
    winners: int = 64
    depth: float = 2.0
    idle: float | None = None
    hold: float | None = None
    revise: float = 0.9
    fade: bool = True
    seed: int = 0
    direct: int | None = None
    dtype: Any = np.float64
    cosine: bool = False
    pairs: int = 0
    apart: int = 0
    blend: bool = False
    familiar: float = 0.0
    keep: float = 0.0
    forget: float = 0.0
    novelty: float = 0.0
    count: int = field(init=False, default=0)
    writes: int = field(init=False, default=0)

    # the fading's constants: the order of the depth's law and the recent use below which a slot
    # counts as idle
    ORDER = 4.0
    FLOOR = 0.01
    # the address of pairs: the slots a cell holds, the entries a cell is sized for, and the
    # multiplier that spreads a pair over the cells
    DEPTH = 16
    LOAD = 8
    MIX = 0x9E3779B97F4A7C15
    EMPTY = 0xFFFFFFFF
    BLOCK = 2048  # the pairs the compiled coarse stage fetches side by side
    # a source's signature: its units, the units they are drawn from, the shared units at which
    # two signatures are one source's, and the score within which two records tie
    SIGN = 8
    SIGNS = 1024
    SAME = 5
    TIE = 1e-6
    # whether the pair address's coarse stage runs compiled where Numba is installed; False
    # reads through NumPy, the reference the compiled loop equals
    COMPILED: ClassVar[bool] = True
    # the settings a description holds, and the arrays a memory keeps
    SETTINGS = ("width", "value_width", "capacity", "temperature", "candidates", "expansion",
                "winners", "depth", "idle", "hold", "revise", "fade", "seed", "direct", "dtype",
                "cosine", "pairs", "apart")
    # the opt-ins of a record's strength (cadence#336), named in a description only where set
    STRENGTH: ClassVar[dict[str, Any]] = {"blend": False, "familiar": 0.0, "keep": 0.0,
                                          "forget": 0.0, "novelty": 0.0}
    ARRAYS = ("keys", "values", "deep", "recent", "faded")
    ADDRESS = ("units", "places", "lists", "counts")
    PAIR_ADDRESS = ("cells", "fills")

    def __post_init__(self) -> None:
        for name in ("width", "value_width", "capacity"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < 1:
                raise ValueError(f"{name} must be a positive integer")
            setattr(self, name, int(value))
        if not np.isfinite(self.temperature) or self.temperature < 0:
            raise ValueError("temperature must be a nonnegative real: 0 reads the first choice")
        if (
            isinstance(self.candidates, bool)
            or not isinstance(self.candidates, (int, np.integer))
            or self.candidates < 0
        ):
            raise ValueError("candidates must be a nonnegative integer: 0 reads every slot")
        if not 0 <= self.revise <= 1:
            raise ValueError("revise must lie in [0, 1]: the cosine of a key told again")
        if not self.depth > 0:
            raise ValueError("depth must be positive (inf reads recent use alone)")
        if self.idle is None:
            self.idle = max(self.capacity / 16.0, 2.0)
        if self.hold is None:
            self.hold = 8.0 * self.capacity
        if not self.idle > 1 or not self.hold > 1:
            raise ValueError("idle and hold must exceed one moment")
        self.dtype = np.dtype(self.dtype)
        if self.dtype.kind != "f":
            raise ValueError("dtype must be a floating type: float64 or float32")
        n = self.capacity
        self.keys: np.ndarray = np.zeros((n, self.width), dtype=self.dtype)
        self.values: np.ndarray = np.zeros((n, self.value_width), dtype=self.dtype)
        self.deep: np.ndarray = np.zeros(n)
        self.recent: np.ndarray = np.zeros(n)
        self.faded: np.ndarray = np.zeros(n)
        # each key's length, which a cosine read divides by (held where ``cosine``)
        self.cosine = bool(self.cosine)
        self.norms: np.ndarray = np.zeros(n if self.cosine else 0)
        self._work = np.zeros((2, n))  # the fading's scratch
        self._cursor = 0  # the slot written longest ago (``fade=False``)
        for name in ("expansion", "winners"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        if self.winners > self.expansion:
            raise ValueError("winners must not exceed the expansion")
        if self.direct is None:
            self.direct = 2 * int(self.expansion)
        if (
            isinstance(self.direct, bool)
            or not isinstance(self.direct, (int, np.integer))
            or self.direct < 0
        ):
            raise ValueError("direct must be a nonnegative integer: the slots read without an "
                             "address")
        for name in ("pairs", "apart"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < 0:
                raise ValueError(f"{name} must be a nonnegative integer: 0 is without it")
            setattr(self, name, int(value))
        if self.pairs == 1 or self.pairs > self.winners:
            raise ValueError("pairs is 0 or the units whose pairs file a record: at least 2 and "
                             "at most the winners")
        if not isinstance(self.blend, (bool, np.bool_)):
            raise ValueError("blend must be boolean")
        self.blend = bool(self.blend)
        if self.blend and not self.cosine:
            raise ValueError("blend keeps the mean of a record's takes, whose length a read by "
                             "cosine does not weigh: it needs cosine=True")
        for name in ("familiar", "keep", "forget", "novelty"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, float, np.integer,
                                                                 np.floating)) \
                    or not np.isfinite(value) or value < 0:
                raise ValueError(f"{name} must be a finite nonnegative real: 0 is without it")
            setattr(self, name, float(value))
        if (self.keep or self.forget) and not self.fade:
            raise ValueError("keep and forget read the fade: they need fade=True")
        # with ``keep``, the records kept for good; with ``forget``, the records forgotten
        self.kept: np.ndarray = np.zeros(n if self.keep else 0, dtype=bool)
        self.gone: np.ndarray = np.zeros(n if self.forget else 0, dtype=bool)
        self.coarse = bool(self.candidates) and n > max(self.candidates, self.direct)
        self.dropped = 0  # the entries a full cell of the pair address did not take
        if self.apart:
            draw = np.random.default_rng(np.random.SeedSequence([int(self.seed), 310]))
            sign = draw.standard_normal((self.apart, self.SIGNS))
            self._sign: np.ndarray = np.ascontiguousarray(
                (sign / np.linalg.norm(sign, axis=0)).astype(self.dtype))
            self.signs: np.ndarray = np.full((n, self.SIGN), -1, dtype=np.int16)
        if self.coarse:
            separator = PatternSeparator(self.width, self.expansion, self.winners, seed=self.seed)
            assert separator.projection is not None
            # every unit's weights at unit length, so that the units win equally often and the
            # lists stay near one length
            weights = separator.projection / np.linalg.norm(separator.projection, axis=0)
            self.projection: np.ndarray = np.ascontiguousarray(weights.astype(self.dtype))
        if self.coarse and self.pairs:
            each = self.pairs * (self.pairs - 1) // 2
            cells = max(64, -(-n * each // self.LOAD))
            # an entry is a slot under its pair's tag: the slot in the low bits that hold the
            # capacity, the tag in the bits above, so one row of a cell is read at once
            self._bits = int(n).bit_length()
            if cells >= 2 ** 32 or self._bits > 28:
                raise ValueError("the pair address holds under 2**28 slots and 2**32 cells: "
                                 "fewer pairs or slots")
            self.cells: np.ndarray = _rows_on_lines(cells, self.DEPTH, self.EMPTY)
            self.fills: np.ndarray = np.zeros(cells, dtype=np.uint8)
            self._corners = {m: np.triu_indices(m, 1) for m in (self.pairs, self.winners)}
            self._hits: np.ndarray | None = None
            self._touched: np.ndarray | None = None
            self._sums = np.asarray(self.projection.sum(axis=0), dtype=self.dtype)
        elif self.coarse:
            self.units: np.ndarray = np.full((n, self.winners), -1, dtype=np.int32)
            self.places: np.ndarray = np.zeros((n, self.winners), dtype=np.int32)
            room = max(8, int(2 * n * self.winners / self.expansion) + 8)
            self.lists: np.ndarray = np.zeros((self.expansion, room), dtype=np.int32)
            self.counts: np.ndarray = np.zeros(self.expansion, dtype=np.int32)

    # -- the coarse stage

    def address(self, key: np.ndarray) -> np.ndarray:
        """The key's address: its ``winners`` most driven units, those driven above zero."""
        drive = self._drive(key) if self.pairs else np.asarray(key, dtype=self.dtype) @ \
            self.projection
        top = np.argpartition(drive, -self.winners)[-self.winners:]
        return np.asarray(top[drive[top] > 0], dtype=np.int32)

    def _listen(self, units: np.ndarray) -> np.ndarray:
        """Every slot's sum over the active ``units`` it listens to."""
        lists, counts = self.lists, self.counts
        ids = np.concatenate([lists[u, : counts[u]] for u in units.tolist()] or [lists[0, :0]])
        return np.asarray(np.bincount(ids, minlength=self.count))

    def _candidates(
        self, key: np.ndarray, units: np.ndarray | None = None
    ) -> tuple[np.ndarray, np.ndarray]:
        """The slots the fine stage reads for ``key`` and their keys: every held slot without a
        coarse stage, else the ``candidates`` slots its address drives most. A forgotten record
        (``forget``) is read by none."""
        slots = self._reached(key, units)
        # slots ascend where there is no coarse stage: as many as are held are all of them
        whole = len(slots) == self.count and (not self.coarse or self.count <= self.candidates)
        return slots, self.keys[: self.count] if whole else self.keys[slots]

    def _reached(self, key: np.ndarray, units: np.ndarray | None = None) -> np.ndarray:
        """The slots of ``_candidates``, without a copy of their keys."""
        if not self.coarse or self.count <= self.candidates:
            if self.forget:
                return np.flatnonzero(~self.gone[: self.count])
            return np.arange(self.count)
        if units is None:
            units = self.address(key)
        chosen = self._named(units) if self.pairs else self._driven(units)
        if self.forget:
            chosen = chosen[~self.gone[chosen]]
        return chosen

    def _driven(self, units: np.ndarray) -> np.ndarray:
        """The ``candidates`` slots the active ``units`` drive most."""
        heard = self._listen(units)
        # the slots driven at or above the lowest level that fits whole, then slots of the level
        # below, in slot order, until the candidates are full
        above = np.cumsum(np.bincount(heard)[::-1])[::-1]
        level = int(np.argmax(above <= self.candidates))
        chosen = np.flatnonzero(heard >= level)
        if len(chosen) < self.candidates and level:
            more = np.flatnonzero(heard == level - 1)[: self.candidates - len(chosen)]
            chosen = np.concatenate([chosen, more])
        return np.asarray(chosen)

    def _file(self, slot: int, units: np.ndarray) -> None:
        """The slot joins the lists of its address's units."""
        at = self.counts[units]
        if len(at) and at.max() >= self.lists.shape[1]:
            wider = np.zeros((self.expansion, 2 * self.lists.shape[1]), dtype=np.int32)
            wider[:, : self.lists.shape[1]] = self.lists
            self.lists = wider
        self.lists[units, at] = slot
        self.units[slot] = -1
        self.units[slot, : len(units)] = units
        self.places[slot, : len(units)] = at
        self.counts[units] = at + 1

    def _unfile(self, slot: int) -> None:
        """The slot leaves the lists of its address's units: each list's last slot takes its
        place."""
        held = self.units[slot] >= 0
        units, places = self.units[slot][held], self.places[slot][held]
        last = self.counts[units] - 1
        moved = self.lists[units, last]
        self.lists[units, places] = moved
        column = np.argmax(self.units[moved] == units[:, None], axis=1)
        self.places[moved, column] = places
        self.counts[units] = last

    # -- the address of pairs

    def _drive(self, keys: np.ndarray) -> np.ndarray:
        """The units' drive under the address of pairs, for one key or for rows of keys: the
        projection of each key less its own mean. A key of zeros and ones drives every unit by
        the sum of a few of its weights, so the units of the largest sums would win for every
        key and crowd their pairs' cells; a centred key drives each unit as often as any."""
        rows = np.asarray(keys, dtype=self.dtype)
        drive = rows @ self.projection
        drive -= rows.mean(axis=-1, keepdims=True) * self._sums
        return np.asarray(drive)

    def _filed(self, key: np.ndarray) -> np.ndarray:
        """The units whose pairs file a record with ``key``: its ``pairs`` most driven units,
        those driven above zero."""
        drive = self._drive(key)
        top = np.argpartition(drive, -self.pairs)[-self.pairs:]
        return np.asarray(top[drive[top] > 0], dtype=np.int32)

    def _pair_cells(self, units: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """The cell and the tag (in an entry's high bits) of every pair of ``units``: one row
        of units, or one row per record (then the rows' cells and tags one after another)."""
        units = np.sort(np.asarray(units, dtype=np.int64), axis=-1)
        m = units.shape[-1]
        corners = self._corners.get(m)
        low, high = np.triu_indices(m, 1) if corners is None else corners
        pair = (units[..., low] * int(self.expansion) + units[..., high]).astype(np.uint64)
        mixed = (pair * np.uint64(self.MIX)).ravel()
        cell = ((mixed >> np.uint64(32)) * np.uint64(len(self.cells))) >> np.uint64(32)
        tag = (mixed >> np.uint64(24)) & np.uint64((1 << (32 - self._bits)) - 1)
        return cell.astype(np.int64), (tag << np.uint64(self._bits)).astype(np.uint32)

    def _enter(self, cell: np.ndarray, tag: np.ndarray, slot: np.ndarray) -> None:
        """Each slot joins its pair's cell, in the order given; a full cell takes no more."""
        if not len(cell):
            return
        order = np.argsort(cell, kind="stable")
        cell, entry = cell[order], (tag | slot.astype(np.uint32))[order]
        start = np.flatnonzero(np.concatenate([[True], cell[1:] != cell[:-1]]))
        run = np.diff(np.concatenate([start, [len(cell)]]))
        at = self.fills[cell].astype(np.int64) + np.arange(len(cell)) - np.repeat(start, run)
        room = at < self.DEPTH
        self.cells[cell[room], at[room]] = entry[room]
        first = cell[start]
        self.fills[first] = np.minimum(self.fills[first].astype(np.int64) + run, self.DEPTH)
        self.dropped += int(len(room) - np.count_nonzero(room))

    def _leave(self, slot: int) -> None:
        """The slot leaves the cells of its held key's pairs: each cell's last entry takes its
        place."""
        units = self._filed(self.keys[slot])
        if len(units) < 2:
            return
        for cell, tag in zip(*(a.tolist() for a in self._pair_cells(units)), strict=True):
            held = int(self.fills[cell])
            row = self.cells[cell]
            at = np.flatnonzero(row[:held] == (tag | slot))
            if len(at):
                row[at[0]] = row[held - 1]
                row[held - 1] = self.EMPTY
                self.fills[cell] = held - 1

    def _named(self, units: np.ndarray) -> np.ndarray:
        """The ``candidates`` slots filed under the most pairs of the cue's ``units``, in slot
        order among equals."""
        if len(units) < 2:
            return np.zeros(0, dtype=np.int64)
        if _COUNT_PAIRS is not None and self.COMPILED:
            if self._hits is None:  # the compiled loop's scratch: a count per slot
                reach = min(self.capacity, self.winners * (self.winners - 1) // 2 * self.DEPTH)
                self._hits = np.zeros(self.capacity, dtype=np.uint8)
                self._touched = np.zeros(reach, dtype=np.uint32)
                self._ats = np.zeros(self.BLOCK, dtype=np.int64)
                self._tags = np.zeros(self.BLOCK, dtype=np.uint32)
                self._held = np.zeros(self.BLOCK * self.DEPTH + 1, dtype=np.uint32)
            assert self._touched is not None
            found = _COUNT_PAIRS(np.sort(np.asarray(units, dtype=np.int64)),
                                 self.cells.reshape(-1), self.DEPTH, int(self.expansion),
                                 self._bits, np.uint32(self.capacity), self._hits,
                                 self._touched, self._ats, self._tags, self._held)
            slots = self._touched[:found].astype(np.int64)
            hits = self._hits[slots].astype(np.int64)
            self._hits[slots] = 0
        else:
            cell, tag = self._pair_cells(units)
            # an entry under the pair's own tag is its slot once the tag is taken off; an empty
            # entry or another pair's leaves bits above the capacity
            entries = self.cells[cell] ^ tag[:, None]
            slots, hits = np.unique(entries[entries < np.uint32(self.capacity)],
                                    return_counts=True)
            slots, hits = slots.astype(np.int64), np.minimum(hits, 255)  # counted to 255
        if len(slots) > self.candidates:
            # the slots found under at least as many pairs as fit whole, then slots of the
            # level below, the lowest first, until the candidates are full
            above = np.cumsum(np.bincount(hits)[::-1])[::-1]
            fits = above <= self.candidates
            level = int(np.argmax(fits)) if fits.any() else len(above)
            chosen = slots[hits >= level]
            room = self.candidates - len(chosen)
            if room and level:
                below = slots[hits == level - 1]
                chosen = np.concatenate([chosen, np.partition(below, room - 1)[:room]])
            slots = chosen
        return np.asarray(np.sort(slots), dtype=np.int64)

    # -- a source's signature

    def _signature(self, source: Any) -> np.ndarray:
        """The signature of a fact's ``source``: its ``SIGN`` most driven units under the second
        projection, in order."""
        if not self.apart:
            raise ValueError("a source needs apart=its width")
        row = np.asarray(source, dtype=np.float64)
        if row.shape != (self.apart,) or not self._finite(row):
            raise ValueError(f"a source is one finite row of {self.apart} values")
        drive = row.astype(self.dtype) @ self._sign
        return np.sort(np.argpartition(drive, -self.SIGN)[-self.SIGN:]).astype(np.int16)

    def _shared(self, slots: np.ndarray, sign: np.ndarray) -> np.ndarray:
        """The units each slot's signature shares with ``sign``."""
        held = self.signs[slots]
        return np.asarray((held[:, :, None] == sign[None, None, :]).any(axis=2).sum(axis=1))

    # -- the fine stage

    def read(self, cue: np.ndarray, heads: int = 1, credit: bool = True,
             source: Any = None) -> LongTermRead:
        """Read the memory with ``cue``: the candidates and each head's weights over them. With
        ``credit`` the read deepens the slots it attends; a probe passes False. With a
        ``source`` (``apart``), among the records that tie at the best score the one whose
        signature the source shares scores first."""
        cue = self._key(cue, "cue")
        if isinstance(heads, bool) or not isinstance(heads, (int, np.integer)) or heads < 1:
            raise ValueError("heads must be a positive integer")
        sign = None if source is None else self._signature(source)
        if not self.count:
            return LongTermRead(np.zeros(0, dtype=np.int64), [np.zeros(0) for _ in range(heads)])
        slots, keys = self._candidates(cue)
        if not len(slots):
            return LongTermRead(slots, [np.zeros(0) for _ in range(heads)])
        scores = np.asarray(keys @ cue.astype(self.dtype), dtype=np.float64)
        if self.cosine:
            scores = self._cosines(slots, scores, cue)
        if self.familiar:  # a deeper record reads ahead of a shallower one as good
            scores = scores + self.familiar * np.log1p(self.deep[slots])
        if sign is not None:
            scores = self._told_apart(slots, scores, sign)
        weights = self._weights(scores, int(heads))
        if credit:
            self._credit(slots, weights)
        return LongTermRead(slots, weights)

    def _credit(self, slots: np.ndarray, weights: list[np.ndarray]) -> None:
        """A read deepens the slots its heads attend; the others keep their sums."""
        for w in weights:
            at = np.flatnonzero(w)
            held, share = slots[at], w[at]
            self.deep[held] += share
            self.recent[held] += share
            self.faded[held] *= 1.0 - np.minimum(share, 1.0)
            if self.keep:  # recall's attention counts toward the kept depth
                self.kept[held] |= self.deep[held] >= self.keep

    def _told_apart(self, slots: np.ndarray, scores: np.ndarray, sign: np.ndarray) -> np.ndarray:
        """The scores with the records that tie at the best one ordered by the units their
        signatures share with ``sign``."""
        tied = np.flatnonzero(scores >= scores.max() - self.TIE)
        if len(tied) < 2:
            return scores
        out = scores.copy()
        out[tied] += self.TIE * self._shared(slots[tied], sign)
        return out

    def read_each(self, cues: np.ndarray, credit: bool = True) -> LongTermRead:
        """Heads reading in turn, each with a cue of its own: head ``h`` reads ``cues[h]`` among
        the slots the heads before it left. The read's slots are the heads' candidates
        together."""
        rows = np.asarray(cues, dtype=np.float64)
        if rows.ndim != 2 or rows.shape[1] != self.width or not len(rows) \
                or not self._finite(rows):
            raise ValueError(f"cues is one finite row of {self.width} values per head")
        heads = len(rows)
        if not self.count:
            return LongTermRead(np.zeros(0, dtype=np.int64), [np.zeros(0) for _ in range(heads)])
        if not self.coarse or self.count <= self.candidates:
            slots, keys = self._candidates(rows[0])
        else:
            slots = np.unique(np.concatenate([self._candidates(row)[0] for row in rows]))
            keys = self.keys[slots]
        if not len(slots):
            return LongTermRead(slots, [np.zeros(0) for _ in range(heads)])
        scores = np.asarray(keys @ rows.astype(self.dtype).T, dtype=np.float64).T
        if self.cosine:
            scores = np.stack([self._cosines(slots, scores[h], rows[h]) for h in range(heads)])
        if self.familiar:
            scores = scores + self.familiar * np.log1p(self.deep[slots])[None, :]
        weights = self._weights_each(scores)
        if credit:
            self._credit(slots, weights)
        return LongTermRead(slots, weights)

    def chain(self, cue: np.ndarray, links: Any, at: int = 0,
              credit: bool = True) -> list[LongTermRead]:
        """A chain of reads, one record's content the next read's cue: read with ``cue``, then
        for each of ``links`` (a row of ``width`` values, what the question holds of the next
        cue) read with the link plus the value just read on the coordinates from ``at``. The
        reads, in order; a read of nothing ends the chain."""
        rows = np.asarray(links, dtype=np.float64)
        if rows.ndim != 2 or rows.shape[1] != self.width or not np.isfinite(rows).all():
            raise ValueError(f"links is one finite row of {self.width} values per further read")
        if isinstance(at, bool) or not isinstance(at, (int, np.integer)) \
                or not 0 <= at <= self.width - self.value_width:
            raise ValueError("at is where a value lies in a cue: the value must fit the key")
        reads = [self.read(cue, credit=credit)]
        for link in rows:
            if reads[-1].first() < 0:
                break
            following = link.copy()
            following[at : at + self.value_width] += self.value(reads[-1])
            reads.append(self.read(following, credit=credit))
        return reads

    def _cosines(self, slots: np.ndarray, dots: np.ndarray, cue: np.ndarray) -> np.ndarray:
        """The candidates' dot products with ``cue`` over their keys' lengths and the cue's: their
        cosines, 0 where a key or the cue is zeros."""
        lengths = self.norms[slots] * _norms(cue.astype(self.dtype)[None, :])[0]
        out = np.zeros(len(dots))
        np.divide(dots, lengths, out=out, where=lengths > 0)
        return out

    def _weights(self, scores: np.ndarray, heads: int) -> list[np.ndarray]:
        if self.temperature == 0:  # each head reads its first choice among the slots left, whole
            first = np.zeros(len(scores))
            first[int(np.argmax(scores))] = 1.0
            if heads == 1:
                return [first]
            out, open_ = [first], first == 0
            for _ in range(1, heads):
                w = np.zeros(len(scores))
                if open_.any():
                    best = int(np.argmax(np.where(open_, scores, -np.inf)))
                    w[best], open_[best] = 1.0, False
                out.append(w)
            return out
        logits = scores[None, :] / self.temperature
        p = np.exp(logits - logits.max())
        p = p / p.sum()
        shares, left = [p[0]], _left(p)
        for _ in range(1, heads):
            p = _share(logits, left, np.ones(1))
            shares.append(p[0])
            left = _left(p, left)
        return shares

    def _weights_each(self, scores: np.ndarray) -> list[np.ndarray]:
        """Each head's weights from scores of its own, ``(heads, slots)``, under the law of
        ``_weights``: a slot is read in full once, by the heads in turn."""
        heads, n = scores.shape
        if self.temperature == 0:
            out, open_ = [], np.ones(n, dtype=bool)
            for head in range(heads):
                w = np.zeros(n)
                if open_.any():
                    best = int(np.argmax(np.where(open_, scores[head], -np.inf)))
                    w[best], open_[best] = 1.0, False
                out.append(w)
            return out
        logits = scores / self.temperature
        p = np.exp(logits[:1] - logits[0].max())
        p = p / p.sum()
        shares, left = [p[0]], _left(p)
        for head in range(1, heads):
            p = _share(logits[head : head + 1], left, np.ones(1))
            shares.append(p[0])
            left = _left(p, left)
        return shares

    def value(self, read: LongTermRead, head: int = 0) -> np.ndarray:
        """What the head holds: its weights over the candidates' values."""
        if not len(read.slots):
            return np.zeros(self.value_width)
        weights = read.weights[head]
        if self.temperature == 0:  # the first choice whole, or nothing
            first = read.first(head)
            if first < 0:
                return np.zeros(self.value_width)
            return np.array(self.values[first], dtype=np.float64)
        return np.asarray(weights @ self.values[read.slots], dtype=np.float64)

    # -- the write

    def _finite(self, rows: np.ndarray) -> bool:
        """A finite input must stay finite in the store's arithmetic."""
        if self.dtype.itemsize < rows.dtype.itemsize:
            with np.errstate(over="ignore"):
                rows = rows.astype(self.dtype)
        return bool(np.isfinite(rows).all())

    def _key(self, key: Any, name: str = "key") -> np.ndarray:
        out = np.asarray(key, dtype=np.float64)
        if out.shape != (self.width,) or not self._finite(out):
            raise ValueError(f"a {name} is one finite row of {self.width} values")
        return out

    def write(
        self, key: np.ndarray, value: np.ndarray, recognised: int | None = None,
        source: Any = None, surprise: float | None = None, spare: Any = None,
        *, revisable: Callable[[np.ndarray], np.ndarray] | None = None,
    ) -> tuple[int, bool]:
        """Write one record and return its slot and whether the write revised a held record.
        A key the memory recognises (``revise``) rewrites that record; any other takes an empty
        slot, or in a full memory the most faded one. ``recognised`` is the recognition a
        caller made by reading first, the slot the key is told again in or -1 for none: the
        write then reads nothing itself. With a ``source`` (``apart``) the write keeps its
        signature, and a record that holds the key is this fact told again only where it holds
        the signature too. ``surprise`` (0 or more) counts as that many more tellings in the
        record's depth; without it a store with ``novelty`` reads it from how far its nearest
        record lies from the key. ``spare`` names slots a write that revises nothing does not
        replace (records a caller still awaits something for): in a full memory it replaces
        another record, and where every slot is spared it writes nothing and returns
        ``(-1, False)``. ``revisable`` judges the records a write may revise: it takes candidate
        slots and marks the ones that hold the same event; a record it leaves unmarked is
        another event, neither recognised nor revised, and a write that revises none takes a
        slot of its own."""
        key = self._key(key)
        value = np.asarray(value, dtype=np.float64)
        if value.shape != (self.value_width,) or not self._finite(value):
            raise ValueError(f"a value is one finite row of {self.value_width} values")
        if recognised is not None and (
            isinstance(recognised, bool) or not isinstance(recognised, (int, np.integer))
            or not -1 <= recognised < self.count
        ):
            raise ValueError("recognised is a held slot, or -1 for none")
        if surprise is not None:
            if isinstance(surprise, bool) or not np.isfinite(surprise) or surprise < 0:
                raise ValueError("surprise is a finite nonnegative real: the tellings it counts as")
            surprise = float(surprise)
        elif self.novelty:
            surprise = self.novelty * self._novel(key)
        sign = None if source is None else self._signature(source)
        units = self.address(key) if self.coarse else None
        slot, revised = -1, False
        if recognised is not None and self.revise:
            if recognised >= 0 and (
                revisable is None
                or bool(np.asarray(revisable(np.array([int(recognised)])))[0])
            ):
                slot, revised = int(recognised), True
        elif self.revise and self.count:
            slots, keys = self._candidates(key, units)
            if revisable is not None and len(slots):
                eligible = np.asarray(revisable(slots), dtype=bool)
                slots, keys = slots[eligible], keys[eligible]
            scores = np.asarray(keys @ key.astype(self.dtype), dtype=np.float64)
            if sign is not None and len(slots):
                # every record that holds the key; the one that holds the signature is the fact
                lengths = _norms(keys) * float(np.linalg.norm(key))
                same = np.flatnonzero((lengths > 0) & (scores >= self.revise * lengths))
                if len(same):
                    shared = self._shared(slots[same], sign)
                    best = int(np.argmax(shared))
                    if shared[best] >= self.SAME:
                        slot, revised = int(slots[same[best]]), True
            elif len(slots):
                best = int(np.argmax(self._cosines(slots, scores, key) if self.cosine
                                     else scores))
                norm = float(np.linalg.norm(key) * np.linalg.norm(self.keys[slots[best]]))
                if norm > 0 and scores[best] / norm >= self.revise:
                    slot, revised = int(slots[best]), True
        taken = slot < 0 and self.count < self.capacity  # an empty slot: nothing filed in it
        if slot < 0:
            spared = None if taken else self._spared(spare)
            if self.count < self.capacity:
                slot = self.count
                self.count += 1
            elif spared is not None:
                slot = self._replaced_sparing(spared)
                if slot < 0:
                    return -1, False  # every record is spared: nothing is written
            elif self.keep:
                slot = self._replaced()
            elif self.fade:
                slot = int(np.argmax(self.faded))
            else:
                slot = self._cursor
            if not self.fade:
                self._cursor = (slot + 1) % self.capacity
            self.deep[slot] = self.recent[slot] = 0.0
            if self.keep:
                self.kept[slot] = False
            if self.forget:
                self.gone[slot] = False
        elif self.blend and revised:  # a take told again moves its record toward it
            key, value = self._blended(slot, key, value)
            if self.coarse and not self.pairs:
                units = self.address(key)
        if self.coarse and self.pairs:
            # a record told again under the key it holds stays filed where it is
            if taken or not np.array_equal(self.keys[slot], key.astype(self.dtype)):
                if not taken:
                    self._leave(slot)
                filed = self._filed(key)
                if len(filed) > 1:
                    cell, tag = self._pair_cells(filed)
                    self._enter(cell, tag, np.full(len(cell), slot, dtype=np.int32))
        elif self.coarse:
            self._unfile(slot)
            assert units is not None
            self._file(slot, units)
        self.keys[slot], self.values[slot] = key, value
        if self.cosine:
            self.norms[slot] = _norms(self.keys[slot : slot + 1])[0]
        if self.apart:
            self.signs[slot] = -1 if sign is None else sign
        # a write deepens, a surprising one by its surprise more; only a read marks recent use
        self.deep[slot] += 1.0 if surprise is None else 1.0 + surprise
        if self.keep and self.deep[slot] >= self.keep:
            self.kept[slot] = True
        self.faded[slot] = 0.0
        self.writes += 1
        return slot, revised

    def _check_slot(self, slot: int) -> None:
        if (isinstance(slot, bool) or not isinstance(slot, (int, np.integer))
                or not 0 <= slot < self.count):
            raise ValueError("slot must name a held record")

    def attend(self, slot: int, share: float = 1.0) -> None:
        """A read's attention of ``share`` on one slot, credited as ``read`` credits it."""
        self._check_slot(slot)
        if not 0 <= share <= 1:
            raise ValueError("share must be a finite fraction in [0, 1]")
        self._credit(np.array([int(slot)]), [np.array([float(share)])])

    def rekey(self, slots: Any, keys: Any) -> None:
        """The records at ``slots`` (held slots, each once) keyed again by ``keys``, one row
        each; their values, depths, uses and signatures stay as they are, and the address files
        each slot under its new key. For a caller whose code of meaning has moved since the
        keys were written: a record is then found by the present code of what it holds. The
        store counts them as writes (``writes``), so a read cached under the count is read
        again. Refused whole, before anything changes, where a slot is not held, a slot is
        named twice or a key is not a finite row of the keys' width."""
        slots = np.asarray(slots)
        if slots.ndim != 1 or (len(slots) and slots.dtype.kind not in "iu"):
            raise ValueError("slots are one row of held slots")
        slots = slots.astype(np.int64)
        keys = np.asarray(keys, dtype=np.float64)
        if keys.shape != (len(slots), self.width) or not self._finite(keys):
            raise ValueError(f"keys are one finite row of {self.width} values a slot")
        if len(slots) and (slots.min() < 0 or slots.max() >= self.count):
            raise ValueError("slots are held slots")
        if len(np.unique(slots)) != len(slots):
            raise ValueError("each slot is keyed again once")
        if np.may_share_memory(keys, self.keys):
            keys = keys.copy()
        if self.coarse:
            for slot, key in zip(slots.tolist(), keys, strict=True):
                if self.pairs:
                    if np.array_equal(self.keys[slot], key.astype(self.dtype)):
                        continue  # under the key it holds it stays filed where it is
                    self._leave(slot)
                    filed = self._filed(key)
                    if len(filed) > 1:
                        cell, tag = self._pair_cells(filed)
                        self._enter(cell, tag, np.full(len(cell), slot, dtype=np.int32))
                else:
                    self._unfile(slot)
                    self._file(slot, self.address(key))
                self.keys[slot] = key
        else:
            self.keys[slots] = keys
        if self.cosine and len(slots):
            self.norms[slots] = _norms(self.keys[slots])
        self.writes += len(slots)

    def retell(self, slot: int, surprise: float | None = None) -> None:
        """A record told again just as it holds itself: nothing is rewritten, its depth gains
        one telling (``1 + surprise``) and its fade starts again."""
        self._check_slot(slot)
        if surprise is not None and (
            isinstance(surprise, bool) or not np.isfinite(surprise) or surprise < 0
        ):
            raise ValueError("surprise is a finite nonnegative real")
        self.deep[slot] += 1.0 if surprise is None else 1.0 + float(surprise)
        if self.keep and self.deep[slot] >= self.keep:
            self.kept[slot] = True
        self.faded[slot] = 0.0

    def _novel(self, key: np.ndarray) -> float:
        """How far the held record nearest ``key`` lies from it: 1 less their cosine, from 0
        (a key held) to 1 (a key at a right angle to every record, or an empty store)."""
        if not self.count:
            return 1.0
        slots, keys = self._candidates(key)
        if not len(slots):
            return 1.0
        dots = np.asarray(keys @ key.astype(self.dtype), dtype=np.float64)
        lengths = (self.norms[slots] if self.cosine else _norms(keys)) * float(
            np.linalg.norm(key))
        near = np.divide(dots, lengths, out=np.zeros(len(dots)), where=lengths > 0)
        return float(np.clip(1.0 - near.max(), 0.0, 1.0))

    def _blended(self, slot: int, key: np.ndarray, value: np.ndarray) -> tuple[np.ndarray,
                                                                                  np.ndarray]:
        """A record told again under ``blend``: its key and value move toward the new take by
        ``1 / (1 + deep)``, so a record told n times and never read holds the mean of its n
        takes."""
        rate = 1.0 / (1.0 + float(self.deep[slot]))
        held = np.asarray(self.keys[slot], dtype=np.float64)
        said = np.asarray(self.values[slot], dtype=np.float64)
        return held + rate * (key - held), said + rate * (value - said)

    def _replaced(self) -> int:
        """The slot a write into a full memory with ``keep`` takes: the most faded record not
        kept, and where every record is kept, the shallowest of them."""
        free = ~self.kept
        if free.any():
            return int(np.argmax(np.where(free, self.faded, -np.inf)))
        return int(np.argmin(self.deep))

    def _spared(self, spare: Any) -> np.ndarray | None:
        """``spare`` as a mark per slot; None where it names no held slot."""
        if spare is None:
            return None
        slots = np.asarray(spare, dtype=np.int64).reshape(-1)
        slots = slots[(slots >= 0) & (slots < self.capacity)]
        if not len(slots):
            return None
        spared = np.zeros(self.capacity, dtype=bool)
        spared[slots] = True
        return spared

    def _replaced_sparing(self, spared: np.ndarray) -> int:
        """The slot a write into a full memory takes where some records are ``spared``: the
        slot the memory's own rule takes among the others (``_replaced`` with ``keep``, the
        most faded with ``fade``, else the next from the cursor), or -1 where none is left."""
        open_ = ~spared
        if not open_.any():
            return -1
        if self.keep:
            free = open_ & ~self.kept
            if free.any():
                return int(np.argmax(np.where(free, self.faded, -np.inf)))
            return int(np.argmin(np.where(open_, self.deep, np.inf)))
        if self.fade:
            return int(np.argmax(np.where(open_, self.faded, -np.inf)))
        ahead = (self._cursor + np.arange(self.capacity)) % self.capacity
        return int(ahead[open_[ahead]][0])

    def fill(self, keys: Any, values: Any, sources: Any = None, chunk: int = 1024) -> np.ndarray:
        """Write many records told once, in one pass, and return their slots. Each takes an
        empty slot as a write with ``recognised=-1`` does: nothing is read, so a key told twice
        holds two records. The memory must have the empty slots."""
        keys, values = np.asarray(keys), np.asarray(values)
        if isinstance(chunk, bool) or not isinstance(chunk, (int, np.integer)) or chunk < 1:
            raise ValueError("chunk must be a positive integer")
        chunk = int(chunk)
        if keys.ndim != 2 or keys.shape[1] != self.width or values.shape != (
                len(keys), self.value_width):
            raise ValueError(f"fill takes rows of {self.width} values with rows of "
                             f"{self.value_width}")
        many = len(keys)
        if sources is not None:
            sources = np.asarray(sources)
            if not self.apart or sources.shape != (many, self.apart):
                raise ValueError("sources is one row per record of apart values")
        if self.count + many > self.capacity:
            raise ValueError("fill takes empty slots: the memory holds too few")
        batches = range(0, many, chunk)
        for block in (keys, values, sources):
            if block is not None:
                for start in batches:
                    with np.errstate(over="ignore"):
                        part = np.asarray(block[start : start + chunk], dtype=self.dtype)
                    if not np.isfinite(part).all():
                        raise ValueError("keys, values and sources must be finite")
        first = self.count
        for start in batches:
            rows = np.asarray(keys[start : start + chunk], dtype=self.dtype)
            said = np.asarray(values[start : start + chunk], dtype=self.dtype)
            slots = np.arange(self.count, self.count + len(rows))
            if self.coarse and self.pairs:
                drive = self._drive(rows)
                top = np.argpartition(drive, -self.pairs, axis=1)[:, -self.pairs:]
                whole = np.take_along_axis(drive, top, axis=1).min(axis=1) > 0
                cell, tag = self._pair_cells(top[whole])
                each = self.pairs * (self.pairs - 1) // 2
                self._enter(cell, tag, np.repeat(slots[whole].astype(np.int32), each))
                for i in np.flatnonzero(~whole):  # a key that drives fewer units than its pairs
                    filed = self._filed(rows[i])
                    if len(filed) > 1:
                        cell, tag = self._pair_cells(filed)
                        self._enter(cell, tag, np.full(len(cell), slots[i], dtype=np.int32))
            elif self.coarse:
                for slot, row in zip(slots.tolist(), rows, strict=True):
                    self._file(slot, self.address(row))
            self.keys[slots], self.values[slots] = rows, said
            if self.cosine:
                self.norms[slots] = _norms(self.keys[slots])
            if self.apart:
                self.signs[slots] = -1
                if sources is not None:
                    told = np.asarray(sources[start : start + chunk], dtype=self.dtype)
                    drive = told @ self._sign
                    top = np.argpartition(drive, -self.SIGN, axis=1)[:, -self.SIGN:]
                    self.signs[slots] = np.sort(top, axis=1).astype(np.int16)
            self.deep[slots], self.recent[slots], self.faded[slots] = 1.0, 0.0, 0.0
            if self.keep:
                self.kept[slots] = self.keep <= 1.0
            self.count += len(rows)
            self.writes += len(rows)
        if not self.fade and many:
            self._cursor = self.count % self.capacity
        return np.arange(first, self.count)

    def moment(self, awaited: Any = None) -> None:
        """One moment of the stream: every held slot fades by its depth's and its recent use's
        law, and the recent use and the depth decay. A record kept for good (``keep``) does not
        fade; one below it that fades to ``forget`` is forgotten, unless it is one of the slots
        ``awaited`` (records a caller still awaits something for)."""
        if not self.fade or not self.count:
            return
        n = self.count
        assert self.idle is not None and self.hold is not None
        recent, deep = self.recent[:n], self.deep[:n]
        rate = self._work[0, :n]  # 1 + (recent / FLOOR) ** 2, then its product with the depth's
        np.multiply(recent, 1.0 / self.FLOOR, out=rate)
        np.multiply(rate, rate, out=rate)
        rate += 1.0
        if np.isfinite(self.depth):
            law = self._work[1, :n]  # 1 + (deep / depth) ** ORDER
            np.multiply(deep, 1.0 / self.depth, out=law)
            np.multiply(law, law, out=law)  # ORDER is 4: two squarings
            np.multiply(law, law, out=law)
            law += 1.0
            rate *= law
        np.divide(1.0, rate, out=rate)
        if self.keep:
            rate[self.kept[:n]] = 0.0
        self.faded[:n] += rate
        if self.forget:
            lost = self.faded[:n] >= self.forget
            if self.keep:
                lost &= ~self.kept[:n]
            held = self._spared(awaited)
            if held is not None:
                lost &= ~held[:n]
            self.gone[:n] |= lost
        recent *= 1.0 - 1.0 / self.idle
        if np.isfinite(self.hold):
            deep *= 1.0 - 1.0 / self.hold

    # -- what a caller saves

    def to_dict(self) -> dict[str, Any]:
        """The memory's settings, as ``LongTermMemory(**settings)`` takes them."""
        out = {name: getattr(self, name) for name in self.SETTINGS}
        out["dtype"] = self.dtype.name
        for name, founder in self.STRENGTH.items():
            if getattr(self, name) != founder:
                out[name] = getattr(self, name)
        return out

    def arrays(self) -> dict[str, np.ndarray]:
        """The memory's state by name: its records, its sums and, with a coarse stage, the lists
        of its address; ``restore`` takes them back."""
        out = {name: np.array(getattr(self, name)) for name in self._names()}
        out["state"] = self._state()
        return out

    def _state(self) -> np.ndarray:
        return np.array([self.count, self.writes, self._cursor], dtype=np.int64)

    def _names(self) -> tuple[str, ...]:
        """The arrays a memory of these settings keeps."""
        address = () if not self.coarse else self.PAIR_ADDRESS if self.pairs else self.ADDRESS
        return (*self.ARRAYS, *address, *(("signs",) if self.apart else ()),
                *(("kept",) if self.keep else ()), *(("gone",) if self.forget else ()))

    def restore(self, arrays: dict[str, np.ndarray]) -> None:
        """Take back the ``arrays`` of a memory of the same settings."""
        names = self._names()
        missing = [name for name in (*names, "state") if name not in arrays]
        if missing:
            raise ValueError(f"the arrays of this memory hold {', '.join(missing)} as well")
        state = np.asarray(arrays["state"])
        if state.shape != (3,) or state.dtype.kind not in "iu":
            raise ValueError("memory state holds three integers: count, writes and cursor")
        count, writes, cursor = map(int, state)
        if not (0 <= count <= self.capacity and count <= writes <= np.iinfo(np.int64).max
                and 0 <= cursor < self.capacity):
            raise ValueError("memory state has an invalid count, writes or cursor")
        restored = {}
        for name in names:
            given, held = np.asarray(arrays[name]), getattr(self, name)
            if given.shape != held.shape and not (name == "lists" and given.ndim == 2
                                                  and given.shape[0] == held.shape[0]
                                                  and given.shape[1] > 0):
                raise ValueError(f"{name} has another shape: a memory of other settings")
            restored[name] = np.array(given, dtype=held.dtype)
            if name in self.ARRAYS and not np.isfinite(restored[name]).all():
                raise ValueError(f"{name} must be finite")
            if name in ("deep", "recent", "faded") and (restored[name] < 0).any():
                raise ValueError(f"{name} must be nonnegative")
        if self.cosine:
            restored["norms"] = _norms(restored["keys"])
        if "cells" in restored:
            self.cells[...] = restored.pop("cells")
        for name, array in restored.items():
            setattr(self, name, array)
        self.count, self.writes, self._cursor = count, writes, cursor

    @property
    def nbytes(self) -> int:
        """The bytes the memory holds: records, sums and, with a coarse stage, its address."""
        held = [self.keys, self.values, self.deep, self.recent, self.faded, self.norms]
        if self.coarse and self.pairs:
            held += [self.cells, self.fills, self.projection]
        elif self.coarse:
            held += [self.units, self.places, self.lists, self.counts, self.projection]
        if self.apart:
            held += [self.signs, self._sign]
        held += [self.kept, self.gone]  # empty without ``keep`` and ``forget``
        return int(sum(a.nbytes for a in held))


class _Beside:
    """Which entries stand in one statement, and how much more often than by chance."""

    def __init__(self, told: list[tuple[int, ...]], entries: int, until: int) -> None:
        self.until = until
        self._kin: dict[int, tuple[np.ndarray, np.ndarray]] = {}
        held = np.bincount([e for t in told for e in t], minlength=entries).astype(np.float64)
        # every ordered pair of entries of a statement, as one number each
        parts = [self._pairs(told[at:at + 1024], entries) for at in range(0, len(told), 1024)]
        pairs, at = np.unique(np.concatenate([p for p, _ in parts] or [np.zeros(0, np.int64)]),
                              return_inverse=True)
        times = np.bincount(at, weights=np.concatenate([n for _, n in parts] or [np.zeros(0)]),
                            minlength=len(pairs))
        rows, self.beside = np.divmod(pairs, max(entries, 1))
        lift = np.log(times * float(len(told)) / (held[rows] * held[self.beside]))
        lift = np.where(lift > 1e-9, lift, 0.0)
        # what stands in every statement of an entry is a part of it, not its company
        self.lift = np.where(times < held[rows], lift, 0.0)
        self.back = np.where(times < held[self.beside], lift, 0.0)  # the same, seen from there
        self.starts = np.searchsorted(rows, np.arange(entries + 1))
        self.norm = np.sqrt(np.bincount(rows, weights=self.lift**2, minlength=entries))
        self.entries = entries

    @staticmethod
    def _pairs(told: list[tuple[int, ...]], entries: int) -> tuple[np.ndarray, np.ndarray]:
        out = []
        for statement in told:
            t = np.array(statement, dtype=np.int64)
            out.append((t[:, None] * entries + t[None, :])[~np.eye(len(t), dtype=bool)])
        return np.unique(np.concatenate(out), return_counts=True)

    def kin(self, entry: int, most: int, near: float) -> tuple[np.ndarray, np.ndarray]:
        found = self._kin.get(entry)
        if found is not None:
            return found
        none = np.zeros(0, dtype=np.int64), np.zeros(0)
        if entry >= self.entries or not self.norm[entry]:
            return none
        at = slice(self.starts[entry], self.starts[entry + 1])
        others, lift = self.beside[at], self.lift[at]
        around, lift = others[lift > 0], lift[lift > 0]
        sizes = self.starts[around + 1] - self.starts[around]
        index = np.arange(int(sizes.sum())) - np.repeat(np.cumsum(sizes) - sizes, sizes)
        index += np.repeat(self.starts[around], sizes)
        like = np.bincount(self.beside[index], weights=self.back[index] * np.repeat(lift, sizes),
                           minlength=self.entries)
        like /= np.maximum(self.norm * self.norm[entry], 1e-12)
        like[others] = 0.0  # said together, so neither stands for the other
        like[entry] = 0.0
        best = np.lexsort((np.arange(self.entries), -like))[:most]
        best = best[like[best] >= near]
        self._kin[entry] = found = best, like[best]
        return found


class LongTermRecords:
    """A brain's own long-term memory (``Brain.compose(longterm=records)``): records keyed by
    the brain's held message, on regions the association reads.

    **The key.** The brain's held message (``message=units``) is held from a turn: a heard
    moment with the input channel ``message_boundary`` on, with ``message_boundary_holds``. From
    that moment the message keeps what the episode heard before the turn, so its key
    (``HeldMessage.key()``, the union over its blocks) says what the episode is about, and
    nothing heard after the turn changes it.

    **The write.** The moment after the turn is what the episode says: its observation, as the
    message hears it, is the record's value. The write reads the stream's records with the key
    first. Where a record holds the key (cosine ``revise`` or above) and the same value, the
    moment says nothing more and nothing is written; where it holds the key and another value,
    the write revises that record; where none holds the key, the write takes a slot. A silent
    moment after the turn writes nothing, so a question (the turn, then the brain's answer)
    leaves the records as they are.

    **The read.** Before every settle after a turn the key addresses the stream's records:
    ``heads`` heads read in turn, each its first choice by cosine to the message's key among the
    records the heads before it left (a record whose key holds the message's and more scores
    below the message's own), and a head holds its record only where the record's key lies at
    cosine ``match`` or above to the message's key. Head ``h`` holds ``amplitude`` times the
    record's value on the region ``longterm`` (head 0) or ``longterm_h``, which the association
    reads through plastic synapses, as it reads the recall memory's ports. Before a turn the
    regions are silent.

    **What stays.** Each stream keeps its records in a ``LongTermMemory`` of ``capacity``
    slots: a read deepens the records it holds, every moment the brain lives fades the idle
    ones by their depth and recent use, and a full memory replaces the most faded record. The
    records survive ``Brain.reset`` and every episode's end; ``clear()`` empties them.

    **Turns in a conversation (``turn=channel``).** Every heard moment with the input channel
    ``turn`` on is a turn, and an episode holds as many as it hears; the message is held as
    it is, with no boundary. A turn's key is the content of what was heard since the moment
    after the turn before: the units of the message's code (``Message.code``) of those moments
    that are rare, each unit on in at most a share ``rare`` of the moments the brain has heard
    (a running count over every stream, over at least ``10 / rare`` moments). A unit that the
    frequent words drive drops out, so a statement and a question about one person share the
    person's units. The moment after a turn is read with the key and written under it as
    above, and the next key begins after it.

    **Records read by what tells them apart (``distinct=share``, with turns).** Each distinct
    heard moment (its code under the message) is one entry of a codebook the records share, so
    two words whose codes share units stay two entries. A record holds the whole statement: the
    entries of the turn's window and of the moment after it. An entry's weight is its rarity
    among the stream's own records, ``log((n + 1) / (records holding it + 1))``: an entry every
    record holds weighs nothing and one only a person's records hold weighs most, in a lexicon of
    any size. A turn's cue keeps the window's entries whose weight is at least ``distinct``
    times the cue's heaviest (an entry no record holds weighs nothing), and the read takes the
    latest record that holds at least ``match`` of the cue's weight. Every value is written as a
    new record, so a fact told again is read from its latest telling. With a second head the
    read chains: of the first record's entries outside the cue, the one the most records hold
    (what the record is about: a person recurs in more records than the words around them)
    cues head 1, which reads the latest other record holding it. A stream's records are kept as
    lists: each record's entries, and for each entry the records that hold it, so a read touches
    only the records that hold the cue's entries, and the records and the codebook grow to any
    size.

    **The record that holds the most (``best=True``, with ``distinct``).** The read takes the
    record holding the largest share of the cue's weight, at least ``match``, and the latest
    among records holding the same share. A question that names a subject and a relation then
    reads the record of both, where the latest record above ``match`` may hold the subject
    alone; a fact told again holds the same share as its earlier telling, so the latest
    telling is read.

    **What the question asks beyond the first record (``rest=True``, with ``distinct``).** The
    second read is cued by the first record's entries outside the cue together with the
    cue's entries that the first record does not hold and that weigh at least ``distinct`` of
    the cue's heaviest. A question of two facts ("the capital of the country of a city") reads
    the city's country first, then the record that holds that country and "capital". The regions
    hold the chain from its end: the record that answers on head 0's region (``longterm``), the
    record before it on head 1's where there is one, so an answer is read from one region however
    many facts it takes; with one head, the region holds the answering record alone. Where the
    first record holds every such entry, the question asks one fact and the chain is that record.

    **What questions hold in common (``asked=True``, with ``distinct``).** A word can be rare
    among the records and yet stand in question after question ("what", "tell", "you"): the first
    record that happens to hold it would then answer them all. An entry weighs at most its rarity
    among the questions heard (turns whose value moment was silent),
    ``log((q + ASKED) / questions holding it)``. A name keeps its weight, and so does the word of
    a relation, which is as common among the records as among the questions. ``ASKED`` keeps the
    first few questions from deciding. ``questions`` and ``asked_in`` are the counts; ``clear``
    keeps them. A caller that asks one question over several turns, a word of the answer at each,
    turns ``counting`` off but for one of them, so that the question counts once.

    **An answer of several words over two facts (``own=channel``, with ``rest``).** A brain that
    says its answer word by word hears its own last words on the channels from ``own`` on, and a
    turn follows each word. These words belong to the answer, so the first read of the chain is
    cued by the question alone, at a share of ``FIRST`` (a question of two facts is longer than
    either record), and the second by what the first told, the question's rest and the brain's own
    words. The first must leave at least ``OPEN`` of the question's weight open. The second record
    is one that does not repeat the first and holds at least ``REST``
    of the weight of the question's rest and ``TOLD`` of what the first told. Where there is
    none, the question asks one fact and is read as without ``rest``.

    **A word that means much the same (``alike=share``, with ``distinct``).** A question may use a
    word that no record of its subject holds ("drinks", where "sips" was told). Two entries are
    alike as far as they are heard beside the same entries and never in one statement (``kin``):
    the cosine of the logarithms of how much more often than by chance each stands beside every
    other; what stands in every statement of an entry is a part of it and not counted, so an entry
    told of once has no kin. An entry of the cue that a record lacks then counts by ``alike`` times
    that cosine where the record holds one of its ``KIN`` nearest, at least ``NEAR`` alike; the
    entry itself counts in full, so the same word wins. In a chain with ``own`` an entry whose kin
    (at least ``MEANT`` alike) the first record holds is no longer open. Nothing is stored beside
    the records: the likeness is read from what they hold, anew at the first read after a write,
    which takes a second or two over thousands of statements. It tells what is said of the same
    things, not what is true of them: opposites are alike, too.

    **What was told before (``told=share``, with ``own``).** "He" and "she" name nobody: who is
    meant stands in a sentence before. A brain that goes on hearing that sentence in its own voice
    while it is told the next one holds both in one record. An entry of the cue that a record holds
    only so, in the brain's own voice, counts by ``share``; a word the record tells itself wins.
    Where two were spoken of, the records say who fits: a word that is common in statements with
    something told before them, yet comes rarer after this entry than by chance (``SURE`` standard
    deviations, at least ``COMMON`` expected), does not suit it, and what was told before counts
    ``ODD`` times as much in a statement with such a word. After a man's name few statements say
    "she". Nothing names the words or the names; it takes tens of stories to tell.

    **What is not said yet (``unsaid``, with ``told``).** A statement said in another order is in no
    record: after "in 1947 died" the record that goes on says "in" again. Where the question's
    window also holds words in the brain's own voice, as it repeats all it has said so far, the
    read stays in the statement that holds the most of the question and takes the word after the
    latest it said, or, where that is said already, the first one not said. Which word begins and
    where the order turns is for the synapses to learn; the names come from the record.

    **A name for "he" and "she" (``named``, with ``unsaid``).** Where the word due only stands in
    for somebody the question names, the read gives the name instead, word by word from the
    statement before that says it, and then goes on behind the word. A word stands in for others
    if, among the entries told before that are rarer than it and heard often enough to tell
    (``KNOWN`` expected), at least ``NAMES`` suit it and as many do not: "he" follows men and not
    women, "the" follows both. A word that does not suit the name is left as it is, for then the
    statement is about somebody else. After a read that gave a name, ``named`` is the record of the
    word it stands for, else None; from there on the caller lets the brain repeat what it has said,
    as for ``unsaid``.

    **What was just talked about (``talked``, with ``unsaid``).** "When did he die?" is answered by
    every statement of a death. What the window holds in the brain's own voice ahead of any word
    heard is the talk before the question: a word of the question that only stands in for a name
    (``named``) is left out of the cue, and a record that holds all of the talk's weight counts
    ``talked`` more, as a share of the question's. ``fit`` tells how the latest read used it: how
    many records held the question alone equally well, and the share of the talk that the one read
    holds. Many records and a small share: the talk does not say which is meant.

    **What the record lacks (``missing``, with ``distinct``).** "Is Paris the capital of Turkey?"
    finds the statement that names Ankara, and a record's word alone does not tell that Paris is not
    in it. A region of its own, ``longterm_missing``, holds the code of the question's words of
    weight that the record read does not hold, nor the one it was chained from; it is silent where
    they hold them all. A word no record holds weighs nothing and is not among them. What follows
    from a word missing is for the synapses to learn.

    ``weighing`` False leaves out ``alike``, ``told``, ``unsaid`` and ``talked``, for a caller that
    tells many statements in a row and needs no answer meanwhile.
    """

    # the store's settings that the brain does not name: the library store's founders, a first
    # choice read whole, and the read scored by cosine
    STORE: ClassVar[dict[str, Any]] = {"temperature": 0.0, "cosine": True}
    # the streams' records as one bank where they allow it (``batched``); False reads, writes
    # and fades them store by store, the reference the bank equals
    BATCHED: ClassVar[bool] = True
    # a record's strength (``strength``, #336): the tellings past which a record is kept for
    # good; a record below them is forgotten once it has faded for as long as the store keeps
    # its depth (``hold``, eight capacities): one time scale for both
    KEEP: ClassVar[float] = 8.0
    # the questions an entry's rarity among questions starts from (``asked``)
    ASKED: ClassVar[float] = 100.0
    # a chain with ``own``: the share of the question the first record holds, of the question's
    # rest the second holds, and of what the first told the second holds; and the weight, as a
    # share of the first record's mean, from which on an entry the first told leads to the second
    NAMING: ClassVar[float] = 0.6
    FIRST: ClassVar[float] = 0.3
    REST: ClassVar[float] = 0.1
    TOLD: ClassVar[float] = 0.2
    # the share of the question's weight that the first must leave open for a second read
    OPEN: ClassVar[float] = 0.25
    # with ``alike``: how many of an entry's nearest may stand for it, from which likeness on,
    # and from which on one answers for it in a chain
    KIN: ClassVar[int] = 8
    NEAR: ClassVar[float] = 0.45
    MEANT: ClassVar[float] = 0.45
    # with ``told``: how surely a word is rarer than by chance after an entry, how often it must
    # be expected there, and what the entry then counts in a statement with that word
    SURE: ClassVar[float] = 1.5
    COMMON: ClassVar[float] = 3.0
    ODD: ClassVar[float] = 0.5
    # with ``named``: how often a word must be expected after an entry, how many entries it must
    # suit and not suit, how much more often than an entry it is told, and the weight, as a share
    # of the question's heaviest, from which on an entry is part of a name
    KNOWN: ClassVar[float] = 8.0
    NAMES: ClassVar[int] = 3
    RARER: ClassVar[int] = 4
    PART: ClassVar[float] = 0.3
    MISSING: ClassVar[str] = "longterm_missing"  # the region of ``missing``

    def __init__(
        self,
        connectome: Any,
        message: Any,
        capacity: int,
        heads: int = 1,
        amplitude: float = 3.0,
        match: float = 0.75,
        revise: float = 0.999,
        seed: int = 0,
        turn: int | None = None,
        rare: float = 0.03,
        distinct: float | None = None,
        best: bool = False,
        rest: bool = False,
        pairs: int = 0,
        expansion: int | None = None,
        winners: int | None = None,
        candidates: int | None = None,
        fade: bool = True,
        attention: float | None = None,
        motor: float = 0.0,
        strength: bool = False,
        own: int | None = None,
        asked: bool = False,
        alike: float = 0.0,
        told: float = 0.0,
        unsaid: bool = False,
        named: bool = False,
        talked: float = 0.0,
        missing: bool = False,
    ) -> None:
        if strength and not fade:
            raise ValueError("longterm_strength reads the records' fade: it needs longterm_fade")
        if turn is None and (
            message is None or message.boundary is None or not message.boundary_holds
        ):
            raise ValueError(
                "longterm keys its records on the brain's held message from a turn: it needs "
                "message=units, message_boundary=channel and message_boundary_holds=True, or "
                "longterm_turn=channel"
            )
        if turn is not None and (message is None or not 0 <= int(turn) < int(message.inputs)):
            raise ValueError("longterm_turn is an input channel of the heard moment: it needs "
                             "message=units")
        if not 0.0 < float(rare) <= 1.0:
            raise ValueError("longterm_rare is a share of the moments heard: it lies in (0, 1]")
        if distinct is not None and (turn is None or not 0.0 < float(distinct) <= 1.0):
            raise ValueError("longterm_distinct is a share of a cue's heaviest weight in (0, 1], "
                             "and it reads turns: it needs longterm_turn=channel")
        if (best or rest) and distinct is None:
            raise ValueError("longterm_best and longterm_rest read records by what tells them "
                             "apart: they need longterm_distinct")
        if asked and (distinct is None or attention is not None):
            raise ValueError("longterm_asked weighs what longterm_distinct reads by: it needs "
                             "longterm_distinct, and longterm_attention has a law of its own")
        if not 0.0 <= float(alike) < 1.0:
            raise ValueError("longterm_alike is what a like word counts beside the word itself: "
                             "it lies in [0, 1)")
        if alike and (distinct is None or attention is not None or strength):
            raise ValueError("longterm_alike compares what longterm_distinct reads by: it needs "
                             "longterm_distinct, without longterm_attention or longterm_strength")
        if not 0.0 <= float(told) < 1.0:
            raise ValueError("longterm_told is what a word told before counts beside a word of the "
                             "record: it lies in [0, 1)")
        if told and (own is None or attention is not None or strength):
            raise ValueError("longterm_told reads what the brain repeats in its own voice: it "
                             "needs longterm_own, without longterm_attention or longterm_strength")
        if unsaid and not told:
            raise ValueError("longterm_unsaid knows a word it has said from the brain's own voice: "
                             "it needs longterm_told")
        if named and not unsaid:
            raise ValueError("longterm_named goes on behind a name by the words the brain has "
                             "said: it needs longterm_unsaid")
        if not 0.0 <= float(talked) < 1.0:
            raise ValueError("longterm_talked is what the talk before a question counts beside the "
                             "question: it lies in [0, 1)")
        if talked and not unsaid:
            raise ValueError("longterm_talked hears the talk before a question in the brain's own "
                             "voice: it needs longterm_unsaid")
        if missing and (distinct is None or attention is not None):
            raise ValueError("longterm_missing holds the words of weight that a record lacks: it "
                             "needs longterm_distinct, without longterm_attention")
        if own is not None and not rest:
            raise ValueError("longterm_own keeps the brain's own words out of the first read of a "
                             "chain: it needs longterm_rest")
        if attention is not None and distinct is None:
            raise ValueError("longterm_attention teaches each head where to look among records "
                             "read by what tells them apart: it needs longterm_distinct")
        self.distinct = None if distinct is None else float(distinct)
        self.best, self.rest = bool(best), bool(rest)
        self.asked = bool(asked)
        self.alike, self.told = float(alike), float(told)
        self.unsaid, self.naming = bool(unsaid), bool(named)
        # with ``naming``: the record of the "he" or "she" that the latest read gave a name for
        self.named: int | None = None
        self.talked = float(talked)
        # with ``talked``: how the latest read used the talk, and each stream's talk before the
        # latest question and before the one still being heard
        self.fit: tuple[int, float] | None = None
        self._talk: dict[int, set[int]] = {}
        self._open: dict[int, set[int]] = {}
        self._latest: dict[int, int] = {}  # each stream's latest word heard in its own voice
        self.weighing = True  # with ``alike`` or ``told``: whether reads weigh them
        # with ``told``: the entry of a heard one in the brain's own voice, and the statements of
        # each stream that hold such entries, with what does not suit each
        self.voiced: dict[int, int] = {}
        self._before: dict[int, tuple[Any, list[Any], dict[Any, Any]]] = {}
        self._beside: dict[int, _Beside] = {}  # each stream's entries side by side (``kin``)
        self.counting = True  # with ``asked``: whether a question heard now is counted
        self.own = None if own is None else int(own)
        self.linked: dict[int, int] = {}  # each stream's first record where its latest read chained
        self.own_entries: set[int] = set()  # the codebook's entries heard on the own channels
        self.message = message
        self.turn = None if turn is None else int(turn)
        self.rare = float(rare)
        self.capacity, self.heads = int(capacity), int(heads)
        self.amplitude, self.match, self.revise = float(amplitude), float(match), float(revise)
        self.seed = int(seed)
        # each stream's store: the address of pairs, its units, winners and candidates, and
        # whether the records fade; None leaves the store's own founder
        self.pairs, self.fade = int(pairs), bool(fade)
        self.expansion = None if expansion is None else int(expansion)
        self.winners = None if winners is None else int(winners)
        self.candidates = None if candidates is None else int(candidates)
        # a record's strength (#336): kept past KEEP tellings, the rest forgotten in time, the
        # moment's surprise counted as tellings; and that surprise per stream for this moment
        self.strength = bool(strength)
        self._told: np.ndarray | None = None
        # with ``strength``: the records the latest read delivered, ``(stream, slot)``, deepened
        # once the moment is accepted (``hear``): a refused moment's read deepens none, and a
        # moment's second read (a lesson's before the act's) takes the place of its first
        self._delivered: list[tuple[int, int]] = []
        self.width, self.value_width = int(message.units), int(message.inputs)
        populations = connectome.populations
        self.columns: list[slice | np.ndarray] = []
        for name in self.ports(self.heads):
            if name not in populations:
                raise ValueError(f"longterm needs a {name!r} population; Brain.compose adds it")
            neurons = np.asarray(populations[name], dtype=np.int64)
            if len(neurons) != self.value_width:
                raise ValueError(
                    f"the {name} population holds {len(neurons)} neurons, where a record's "
                    f"value holds {self.value_width}"
                )
            self.columns.append(_columns(neurons))
        # with ``missing``: the region of what the read record lacks, on the message's units
        self.missing: slice | np.ndarray | None = None
        if missing:
            neurons = np.asarray(populations.get(self.MISSING, ()), dtype=np.int64)
            if len(neurons) != self.width:
                raise ValueError(f"longterm_missing needs a {self.MISSING!r} population of "
                                 f"{self.width} neurons; Brain.compose adds it")
            self.missing = _columns(neurons)
        self.stores: list[LongTermMemory] = []
        # whether a store reads through an address (past ``direct`` slots): then the stores
        # are read one by one; and whether it reads by cosine
        probe = self._store()
        self._store_coarse, self._cosine = probe.coarse, probe.cosine
        self._binary = True
        self._bank()
        self.since = np.full(0, -1, dtype=np.int64)  # moments since each stream's turn
        self.read_slots = np.full((0, self.heads), -1, dtype=np.int64)  # the latest read
        self.counts = {"writes": 0, "revisions": 0, "agreed": 0, "reads": 0}
        self._private = False
        # with turns: what each stream heard since its last turn's value, each stream's key at
        # its latest turn, and how often each code unit has been on among the moments heard
        self.window = np.zeros((0, self.width))
        self.key = np.zeros((0, self.width))
        self.heard = np.zeros(self.width)
        self.moments = 0.0
        # with ``distinct``: each stream's slots' write order (0 for none); the codebook of heard
        # moments (an entry for each code, and each entry's code); each stream's records as
        # entries, each slot's entries in ascending order and each entry's slots; and each
        # stream's window and cue as entries
        self.stamps = np.zeros((0, self.capacity))
        self._entries: dict[bytes, int] = {}
        self._codes: list[np.ndarray] = []
        self._members: list[dict[int, np.ndarray]] = []
        self._postings: list[dict[int, list[int]]] = []
        self._wsets: list[set[int]] = []
        self._cues: list[np.ndarray] = []
        # with ``attention``: the heads' learned addresses (``RecordHeads``); each stream's
        # window and question as entries in the order heard; each slot's value as an entry; and
        # the accumulates of the latest read
        self.motor = float(motor)  # the scale of each region's projection to the motor region
        self.attention = None if attention is None else float(attention)
        self.attended: RecordHeads | None = None
        self._wlists: list[list[int]] = []
        self._asked: list[np.ndarray] = []
        self._said: list[dict[int, int]] = []
        self.work: float | None = None
        # the questions heard (turns whose value moment was silent) and how many of them held
        # each entry: what an entry no record holds weighs by; ``clear`` keeps them
        self.asked_in: dict[int, int] = {}
        self.questions = 0
        if attention is not None:
            self.attended = RecordHeads(self, connectome, attention)

    def __deepcopy__(self, memo: dict[int, Any]) -> LongTermRecords:
        """An independent copy: its stores' sums are rows of its own bank, as these stores' are of
        this one (``_bank``)."""
        twin = type(self).__new__(type(self))
        memo[id(self)] = twin
        for name, value in vars(self).items():
            setattr(twin, name, deepcopy(value, memo))
        twin._bank()
        return twin

    @staticmethod
    def ports(heads: int) -> tuple[str, ...]:
        """The regions the heads hold their records on."""
        return ("longterm", *(f"longterm_{h}" for h in range(1, int(heads))))

    def address(self) -> dict[str, Any]:
        """The settings of each stream's store that differ from the store's founders, by the
        names ``Brain.compose`` takes after ``longterm_``."""
        out: dict[str, Any] = {"pairs": self.pairs} if self.pairs else {}
        for name in ("expansion", "winners", "candidates"):
            if getattr(self, name) is not None:
                out[name] = getattr(self, name)
        if not self.fade:
            out["fade"] = False
        if self.strength:
            out["strength"] = True
        return out

    def _store(self) -> LongTermMemory:
        settings = {**self.STORE, **self.address()}
        if settings.pop("strength", False):  # kept past KEEP tellings; forgotten in time
            settings.update(keep=self.KEEP, forget=8.0 * self.capacity)
        return LongTermMemory(self.width, self.value_width, self.capacity, revise=self.revise,
                              seed=self.seed, **settings)

    @staticmethod
    def _saved(store: LongTermMemory) -> tuple[tuple[str, ...], tuple[str, ...]]:
        """The arrays of a store's address a checkpoint keeps: those kept by rows, the first
        ``count`` of each, and those kept whole."""
        if not store.coarse:
            return (), ()
        if store.pairs:
            return (), LongTermMemory.PAIR_ADDRESS
        return LongTermRecords.SAVED_ADDRESS_ROWS, ("lists", "counts")

    # -- the streams' records as one bank

    @property
    def batched(self) -> bool:
        """Whether the streams' records are read, written and faded as one bank: every slot
        scored (no address), and keys of zeros and ones, which a held message gives."""
        return self.BATCHED and self._binary and not self._store_coarse and not self.strength

    def _bank(self) -> None:
        """The streams' sums (``deep``, ``recent``, ``faded``) as rows of three shared arrays,
        each store's arrays views of its row, and each stream's keys as an index of the slots
        that hold each unit, ``(streams, units, slots)``: a read sums the rows of the cue's
        units, one product over every stream."""
        streams, capacity = len(self.stores), self.capacity
        names = ("deep", "recent", "faded", *(("norms",) if self._cosine else ()))
        sums = [np.zeros((streams, capacity)) for _ in range(4)]
        # stores read through an address are read one by one and keep no index
        index = np.zeros((streams, self.width, 0 if self._store_coarse else capacity),
                         dtype=np.uint8)
        binary = True
        for s, store in enumerate(self.stores):
            for shared, name in zip(sums, names, strict=False):
                shared[s] = getattr(store, name)
                setattr(store, name, shared[s])
            held = np.asarray(store.keys[: store.count])
            if self._store_coarse:
                continue
            binary = binary and bool(np.isin(held, (0.0, 1.0)).all())
            index[s, :, : store.count] = held.T.astype(np.uint8)
        self._deep, self._recent, self._faded, self._norms = sums
        self._index = index
        self._binary = binary
        self._cache: dict[int, tuple[int, np.ndarray, int]] = {}

    def _streams(self, batch: int) -> None:
        """Every stream of a batch of ``batch`` has its records; a stream that begins holds no
        turn."""
        if not self._private and len(self.stores) < batch:
            while len(self.stores) < batch:
                self.stores.append(self._store())
            self._bank()
        if len(self.stamps) < len(self.stores):
            grown = np.zeros((len(self.stores), self.capacity))
            grown[: len(self.stamps)] = self.stamps
            self.stamps = grown
        while len(self._members) < len(self.stores):
            self._members.append({})
            self._postings.append({})
        if self.distinct is not None and len(self._wsets) != batch:
            self._wsets = [set() for _ in range(batch)]
            self._cues = [np.zeros(0, dtype=np.int64) for _ in range(batch)]
        if self.attention is not None:
            while len(self._said) < len(self.stores):
                self._said.append({})
            if len(self._wlists) != batch:
                self._wlists = [[] for _ in range(batch)]
                self._asked = [np.zeros(0, dtype=np.int64) for _ in range(batch)]
        if len(self.since) != batch:
            self.since = np.full(batch, -1, dtype=np.int64)
            self.read_slots = np.full((batch, self.heads), -1, dtype=np.int64)
        if self.turn is not None and len(self.window) != batch:
            self.window = np.zeros((batch, self.width))
            self.key = np.zeros((batch, self.width))

    # -- the records' entries (``distinct``), as arrays

    @property
    def entries(self) -> int:
        """The codebook's entries: the distinct moments heard."""
        return len(self._codes)

    @property
    def codebook(self) -> np.ndarray:
        """Each entry's code, ``(entries, units)``."""
        if not self._codes:
            return np.zeros((0, self.width))
        return np.asarray(np.stack(self._codes), dtype=np.float64)

    @property
    def sets(self) -> np.ndarray:
        """Which entries each stream's slots hold, ``(streams, capacity, entries)``, zeros and
        ones (built from the lists; for a small memory)."""
        out = np.zeros((len(self.stores), self.capacity, self.entries), dtype=np.uint8)
        for row, members in enumerate(self._members[: len(self.stores)]):
            for slot, held in members.items():
                out[row, slot, held] = 1
        return out

    @property
    def wset(self) -> np.ndarray:
        """Each stream's window as entries, ``(batch, entries)``."""
        out = np.zeros((len(self._wsets), self.entries), dtype=np.uint8)
        for row, held in enumerate(self._wsets):
            out[row, sorted(held)] = 1
        return out

    @property
    def cue(self) -> np.ndarray:
        """Each stream's cue at its latest turn as entries, ``(batch, entries)``."""
        out = np.zeros((len(self._cues), self.entries), dtype=np.uint8)
        for row, held in enumerate(self._cues):
            out[row, held] = 1
        return out

    def _keys(self, batch: int) -> np.ndarray | None:
        """Each stream's key, ``(batch, units)``, where the message holds that batch; with turns
        each stream's key at its latest turn."""
        if self.turn is not None:
            return self.key if len(self.key) == batch else None
        held = self.message
        if len(held.trace) != batch:
            return None
        return np.asarray(held.key(), dtype=np.float64)

    def _holds(self, store: LongTermMemory, slot: int, key: np.ndarray, bar: float) -> bool:
        """Whether the record in ``slot`` holds ``key``: their cosine at ``bar`` or above."""
        if slot < 0:
            return False
        held = np.asarray(store.keys[slot], dtype=np.float64)
        norm = float(np.linalg.norm(held) * np.linalg.norm(key))
        return norm > 0 and float(held @ key) / norm >= bar - 1e-12

    def _choices(self, rows: np.ndarray, cues: np.ndarray, heads: int) -> np.ndarray:
        """Each stream's first choices among its records, ``(rows, heads)`` (-1 for none), as
        the store's read at temperature 0 makes them: the slot whose key shares the most of
        the cue's units (over the key's length and the cue's, by cosine), the lowest among
        equals, and each head the best the heads before it left. One product over every
        stream: the index rows of the cues' units, summed per stream."""
        counts = np.array([self.stores[int(r)].count for r in rows])
        active = [np.flatnonzero(cue) for cue in cues]
        lengths = np.array([len(units) for units in active])
        gathered = self._index[np.repeat(rows, lengths), np.concatenate(active)]
        starts = np.concatenate([[0], np.cumsum(lengths)[:-1]])
        shared = np.add.reduceat(gathered, starts, axis=0, dtype=np.int64)
        scores = np.asarray(shared, dtype=np.float64)
        if self._cosine:  # over each key's length and the cue's, as the store's read divides
            norm = self._norms[rows] * np.sqrt(lengths.astype(np.float64))[:, None]
            scores = np.zeros(shared.shape)
            np.divide(shared, norm, out=scores, where=norm > 0)
        scores[np.arange(self.capacity)[None, :] >= counts[:, None]] = -1
        out = np.full((len(rows), heads), -1, dtype=np.int64)
        each = np.arange(len(rows))
        for head in range(heads):
            pick = np.argmax(scores, axis=1)
            open_ = scores[each, pick] >= 0
            out[open_, head] = pick[open_]
            scores[each[open_], pick[open_]] = -2
        return out

    # -- the read, before the settle

    def stimulus(self, drive: np.ndarray, moment: Any = None) -> np.ndarray:
        """The drive with each head's record on its region; silent where a stream holds no
        turn."""
        out = np.array(_on_host(drive), dtype=float)
        batch = len(out)
        self._streams(batch)
        for columns in self.columns:
            out[:, columns] = 0.0
        if self.missing is not None:
            out[:, self.missing] = 0.0
        self.read_slots[:] = -1
        if not self._private:
            self._delivered = []
        if self.attended is not None:
            self.attended.last = {}  # a lesson reads the read of its own moment
            self.work = 0.0
        keys = self._keys(batch)
        if keys is None:
            return out
        reading = self.since >= 0 if self.turn is None else self.since == 0
        cued = np.asarray([len(c) > 0 for c in self._cues] if self.distinct is not None
                          else keys.any(axis=1), dtype=bool)
        rows = np.array([
            int(row) for row in np.flatnonzero(reading[:len(self.stores)])
            if self.stores[int(row)].count and cued[row]
        ], dtype=np.int64)
        if not len(rows):
            return out
        if self.distinct is not None:
            for row in rows:
                store, cue = self.stores[int(row)], self._cues[int(row)]
                if self.attended is not None:  # each head where its lessons taught it to look
                    slots = self.attended.read(int(row))
                else:
                    slots = self._turn_slots(int(row), cue)
                for head, (slot, columns) in enumerate(zip(slots, self.columns, strict=True)):
                    if slot >= 0:
                        out[row, columns] = self.amplitude * store.values[slot]
                        self.read_slots[row, head] = slot
                        if self.strength and not self._private:  # used: deepened at hear
                            self._delivered.append((int(row), int(slot)))
                if self.missing is not None:
                    out[row, self.missing] = self.amplitude * self._lacking(int(row), cue, slots)
            self.counts["reads"] += 0 if self._private else len(rows)
            return out
        if self.batched:
            picks = self._choices(rows, keys[rows], self.heads)
            if not self._private:
                for head in range(self.heads):  # a read deepens what it holds, as the store's
                    held = picks[:, head] >= 0
                    at, kept = rows[held], picks[held, head]
                    self._deep[at, kept] += 1.0
                    self._recent[at, kept] += 1.0
                    self._faded[at, kept] *= 0.0
                self.counts["reads"] += len(rows)
                for i, row in enumerate(rows):  # the read a write after the settle reuses
                    store = self.stores[int(row)]
                    self._cache[int(row)] = (int(picks[i, 0]), keys[row].copy(), store.writes)
        else:
            picks = np.full((len(rows), self.heads), -1, dtype=np.int64)
            for i, row in enumerate(rows):
                read = self.stores[int(row)].read(
                    keys[row], heads=self.heads,
                    credit=not self._private and not self.strength,  # with strength: the held
                )
                picks[i] = [read.first(head) for head in range(self.heads)]
                if self._store_coarse and not self._private:
                    # the read a write after the settle reuses, as the bank's
                    store = self.stores[int(row)]
                    self._cache[int(row)] = (int(picks[i, 0]), keys[row].copy(), store.writes)
            self.counts["reads"] += 0 if self._private else len(rows)
        for i, row in enumerate(rows):
            store, key = self.stores[int(row)], keys[row]
            for head, columns in enumerate(self.columns):
                slot = int(picks[i, head])
                if self._holds(store, slot, key, self.match):
                    out[row, columns] = self.amplitude * store.values[slot]
                    self.read_slots[row, head] = slot
                    if self.strength and not self._private:  # used: deepened at hear
                        self._delivered.append((int(row), int(slot)))
        return out

    def _lacking(self, row: int, cue: np.ndarray, slots: list[int]) -> np.ndarray:
        """The union of the codes of the question's words of weight that none of the records read
        holds; nothing where none was read."""
        assert self.distinct is not None
        out = np.zeros(self.width)
        read = [s for s in {*slots, self.linked.get(row, -1)} if s >= 0]
        question = cue[~np.isin(cue, list(self.own_entries))]
        if not read or not len(question):
            return out
        weight = self.weights(row, question)
        lacking = weight >= max(self.distinct * float(weight.max()), 1e-12)
        for slot in read:
            lacking &= ~self._answered(row, question, slot)
        for entry in question[lacking].tolist():
            out = np.maximum(out, self._codes[entry])
        return out

    def _turn_slots(self, row: int, cue: np.ndarray) -> list[int]:
        """Each head's record at a turn of stream ``row`` read by what tells its records apart:
        the first by the cue, each further head chained from the record before."""
        if self.own is not None:
            return self._own_chain(row, cue)
        slots = [self._read_distinct(row, cue)]
        # each head chains from the record before; with ``rest`` at least two reads
        for _ in range(1, max(self.heads, 2 if self.rest else 1)):
            slots.append(self._rest(row, slots, cue) if self.rest
                         else self._chain(row, slots, cue))
        if self.rest:  # the chain from its end: the record that answers on head 0's
            chain = [slot for slot in slots if slot >= 0][::-1]
            slots = (chain + [-1] * len(slots))[: self.heads]
        return slots

    def said(self, row: int, slot: int) -> int:
        """The entry of the value record ``slot`` of stream ``row`` holds (-1: no entry)."""
        held = self._said[row] if row < len(self._said) else {}
        found = held.get(slot)
        if found is None:
            code = self.message.code(np.asarray(self.stores[row].values[slot],
                                                dtype=np.float64)[None])[0]
            found = self._entries.get(np.asarray(code, dtype=np.uint8).tobytes(), -1)
            if row < len(self._said):
                held[slot] = found
        return int(found)

    # -- the write, after the settle

    def hear(self, observations: np.ndarray, surprise: Any = None) -> None:
        """After the message has heard the moment: a stream whose message turned at this moment
        holds its turn, and the moment after a turn is written where it says more than the
        record the key finds; every stream's records live one moment. With ``strength``,
        ``surprise`` (one value per stream, 0 or more) is the moment's surprise in tellings,
        which a record written or told again at this moment gains."""
        x = np.asarray(observations, dtype=float)
        batch = len(x)
        told = None
        if self.strength and surprise is not None:
            told = np.asarray(surprise, dtype=float)
            if told.shape != (batch,) or not np.isfinite(told).all() or (told < 0).any():
                raise ValueError("surprise is one finite value of 0 or more per stream")
        self._told = told
        if self.strength and not self._private:  # the accepted moment's read deepens what it used
            for at, slot in self._delivered:
                if at < len(self.stores) and slot < self.stores[at].count:
                    self.stores[at].attend(slot)
            self._delivered = []
        self._streams(batch)
        if self.turn is not None:
            self._hear_turns(x)
            return
        held = self.message.held if len(self.message.held) == batch else np.zeros(batch, bool)
        keys = self._keys(batch)
        turned = held & (self.since < 0)
        after = self.since >= 0
        self.since = np.where(after, self.since + 1, np.where(turned, 0, -1))
        if self._private:
            return
        if keys is not None:
            for row in np.flatnonzero(self.since == 1):
                if x[row].any() and keys[row].any():
                    self.record(int(row), keys[row], x[row])
        self._cache = {}
        self._live(batch)

    def content(self, window: np.ndarray) -> np.ndarray:
        """The rare units of ``window``: those on in at most a share ``rare`` of the moments
        heard."""
        # until the brain has heard ten moments a unit's share allows, a unit is content until
        # it has been on ten times
        share = self.heard / max(self.moments, 10.0 / self.rare)
        return np.asarray(window * (share <= self.rare + 1e-12), dtype=np.float64)

    def weights(self, row: int, entries: np.ndarray | None = None) -> np.ndarray:
        """The weight among stream ``row``'s records of each of ``entries`` (every codebook
        entry where None): ``log((n + 1) / (held + 1))`` for an entry ``held`` of the ``n``
        records hold, 0 for an entry none holds; with ``asked`` at most the entry's rarity
        among the questions heard."""
        n = self.stores[row].count
        postings = self._postings[row] if row < len(self._postings) else {}
        which = np.arange(self.entries) if entries is None else np.asarray(entries)
        held = np.array([len(postings.get(int(e), ())) for e in which], dtype=np.float64)
        weight = np.where(held > 0, np.log((n + 1.0) / (held + 1.0)), 0.0)
        if self.asked and self.questions:
            heard = np.array([self.asked_in.get(int(e), 0) for e in which], dtype=np.float64)
            rare = np.log((self.questions + self.ASKED) / np.maximum(heard, 1e-9))
            weight = np.minimum(weight, rare)
        return weight

    def entry(self, code: np.ndarray) -> int:
        """The codebook entry of a heard moment's code, added where it is new."""
        name = np.asarray(code, dtype=np.uint8).tobytes()
        found = self._entries.get(name)
        if found is not None:
            return found
        found = len(self._codes)
        self._entries[name] = found
        self._codes.append(np.asarray(code, dtype=np.uint8).copy())
        return found

    def _hold(self, row: int, slot: int, entries: np.ndarray) -> None:
        """Slot ``slot`` of stream ``row`` holds ``entries`` (ascending), in place of what it
        held."""
        members, postings = self._members[row], self._postings[row]
        for e in members.pop(slot, np.zeros(0, dtype=np.int64)).tolist():
            held = postings[e]
            held.remove(slot)
            if not held:
                del postings[e]
        members[slot] = entries
        for e in entries.tolist():
            postings.setdefault(e, []).append(slot)

    def _forgotten(self, row: int, store: LongTermMemory) -> None:
        """With ``strength`` and ``distinct``: a record the store has forgotten leaves the
        entries' postings, so no read by what tells records apart finds it; its slot is the
        first a new record takes."""
        members = self._members[row] if row < len(self._members) else {}
        if not members or not len(store.gone):
            return
        for slot in np.flatnonzero(store.gone[: store.count]).tolist():
            if slot in members:
                self._hold(row, slot, np.zeros(0, dtype=np.int64))
                del members[slot]

    def _read_distinct(self, row: int, cue: np.ndarray, exclude: Any = None,
                       match: float | None = None) -> int:
        """The latest record of stream ``row`` that holds at least ``match`` of the weight of
        the cue's distinct entries (``cue`` the entries, ascending); with ``best`` the latest of
        those that hold the most; -1 for none."""
        match = self.match if match is None else match
        n = self.stores[row].count
        cue = np.asarray(cue, dtype=np.int64)
        if not n or not len(cue):
            return -1
        assert self.distinct is not None
        talk = self._talk.get(row) if self.talked and self.weighing else None
        if talk:
            cue = np.array([e for e in cue.tolist() if e in self.own_entries
                            or not self._stands_in(row, e)], dtype=np.int64)
        weight = self.weights(row, cue)
        if not weight.any():
            return -1
        weight = weight * (weight >= self.distinct * weight.max() - 1e-12)
        kept = np.flatnonzero(weight)
        postings = self._postings[row]
        if self.weighing and (self.alike or self.told):
            fits = self._fits(row, cue[kept]) if self.told else np.ones(n)
            held_by = [self._meant(row, int(cue[i]), fits) for i in kept]
            parts = [slots for slots, _ in held_by]
            shares = np.concatenate([weight[i] * share for i, (_, share) in
                                     zip(kept, held_by, strict=True)])
        else:
            parts = [np.asarray(postings[int(cue[i])], dtype=np.int64) for i in kept]
            shares = np.repeat(weight[kept], [len(p) for p in parts])
        slots = np.concatenate(parts)
        found, at = np.unique(slots, return_inverse=True)
        held = np.bincount(at, weights=shares, minlength=len(found)) / weight.sum()
        if match <= 1e-12:  # every record holds a share of none at least
            every = np.zeros(n)
            every[found] = held
            found, held = np.arange(n), every
        able = held >= match - 1e-12
        if exclude is not None and len(exclude):
            able &= ~np.isin(found, np.asarray(exclude, dtype=np.int64))
        if not able.any():
            return -1
        if self.best:  # the records that hold the most of the cue's weight
            alone = able & (held >= held[able].max() - 1e-9)
            if talk:
                share = self._talk_held(row, talk)[found]
                held = held + self.talked * share
            able &= held >= held[able].max() - 1e-9
            if talk and self.fit is None:
                self.fit = int(alone.sum()), float(share[able].max())
        stamps = self.stamps[row, found]
        return int(found[int(np.argmax(np.where(able, stamps, -1.0)))])

    def _talk_held(self, row: int, talk: set[int]) -> np.ndarray:
        """The share of the talk's weight that each record of stream ``row`` holds, a word only
        told before it as ``told`` counts it."""
        heard = {voice: entry for entry, voice in self.voiced.items()}
        words = np.array(sorted(heard[voice] for voice in talk), dtype=np.int64)
        weight, postings = self.weights(row, words), self._postings[row]
        out = np.zeros(self.stores[row].count)
        for entry, w in zip(words.tolist(), weight.tolist(), strict=True):
            counts = np.zeros(len(out))
            counts[postings.get(self.voiced[entry], [])] = self.told
            counts[postings.get(entry, [])] = 1.0
            out += w * counts
        return out / max(float(weight.sum()), 1e-12)

    def kin(self, row: int, entry: int) -> tuple[np.ndarray, np.ndarray]:
        """The entries nearest in meaning to ``entry`` among stream ``row``'s records, at most
        ``KIN``, and how alike each is, the nearest first (``alike``)."""
        store = self.stores[row]
        beside = self._beside.get(row)
        if beside is None or beside.until != store.writes:
            told = {
                tuple(e for e in held.tolist() if e not in self.own_entries): None
                for held in self._members[row].values()
            }
            beside = self._beside[row] = _Beside(list(told), self.entries, store.writes)
        return beside.kin(entry, self.KIN, self.NEAR)

    def _meant(self, row: int, entry: int, fits: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """The records that hold ``entry``, had it told before or hold one of its kin, and what it
        counts in each; ``fits`` what the told counts in each record."""
        postings = self._postings[row]
        out = [np.asarray(postings.get(entry, ()), dtype=np.int64)]
        shares = [np.ones(len(out[0]))]
        if self.told and (before := postings.get(self.voiced.get(entry, -1))):
            slots = np.asarray(before, dtype=np.int64)
            out.append(slots)
            shares.append(self.told * fits[slots])
        near, likeness = self.kin(row, entry) if self.alike else (np.zeros(0), np.zeros(0))
        for other, share in zip(near.tolist(), likeness.tolist(), strict=True):
            slots = np.asarray(postings.get(other, ()), dtype=np.int64)
            out.append(slots)
            shares.append(np.full(len(slots), self.alike * share))
        # the most that a record says for it: the word itself comes first, then
        # what was told before, then its nearest
        slots, first = np.unique(np.concatenate(out), return_index=True)
        return slots, np.concatenate(shares)[first]

    def _fits(self, row: int, cue: np.ndarray) -> np.ndarray:
        """What the cue's entries count in each record that had them told before: ``ODD`` where the
        record holds a word that does not suit one of them, else 1."""
        postings, members = self._postings[row], self._members[row]
        out = np.ones(self.stores[row].count)
        for entry in cue.tolist():
            before = postings.get(self.voiced.get(entry, -1))
            if before:
                odd = self._unsuited(row, self.voiced[entry])
                if odd.any():
                    # a record that says the word itself needs nothing told before
                    for slot in set(before).difference(postings.get(entry, ())):
                        if odd[members[slot]].any():
                            out[slot] = self.ODD
        return out

    def _unsuited(self, row: int, voiced: int) -> np.ndarray:
        """Which entries come rarer than by chance in the statements that had this one told
        before."""
        state = (self.stores[row].writes, len(self.voiced))
        if self._before.get(row, (None,))[0] != state:
            postings, members, told = self._postings[row], self._members[row], {}
            voices = set(self.voiced.values())
            for slot in sorted({s for e in voices for s in postings.get(e, ())}):
                held = members[slot].tolist()
                said = tuple(e for e in held if e not in self.own_entries)
                own = {self.voiced.get(e) for e in said}
                before = frozenset(e for e in held if e in voices and e not in own)
                told[said, before] = None
            self._before[row] = (
                state, [(np.array(s, dtype=np.int64), t) for s, t in told if t], {})
        _, statements, known = self._before[row]
        if voiced not in known:
            every, after, times = np.zeros(self.entries), np.zeros(self.entries), 0
            for said, before in statements:
                every[said] += 1.0
                if voiced in before:
                    after[said] += 1.0
                    times += 1
            expected = times * every / max(len(statements), 1)
            known[voiced] = (expected >= self.COMMON) & (
                expected - after >= self.SURE * np.sqrt(expected))
        return known[voiced]

    def _answered(self, row: int, question: np.ndarray, first: int) -> np.ndarray:
        """Which entries of the question the record ``first`` holds, themselves, told before or as
        what is meant."""
        held = self._members[row][first]
        out = np.isin(question, held)
        if self.weighing and self.told:
            out |= np.isin([self.voiced.get(e, -1) for e in question.tolist()], held)
        if self.weighing and self.alike:
            for i in np.flatnonzero(~out):
                near, likeness = self.kin(row, int(question[i]))
                out[i] = bool(np.isin(near[likeness >= self.MEANT], held).any())
        return out

    def _chain(self, row: int, slots: list[int], cue: np.ndarray) -> int:
        """The next head's record: the latest other record holding the entry of the record
        before that the most records hold among those outside the cue with a weight (what that
        record is about: a person recurs in more records than the words around them)."""
        if slots[-1] < 0:
            return -1
        members = self._members[row][slots[-1]]
        outside = members[~np.isin(members, cue)]
        weight = self.weights(row, outside)
        if not weight.any():
            return -1
        about = int(outside[int(np.argmin(np.where(weight > 0, weight, np.inf)))])
        return self._read_distinct(row, np.array([about]), exclude=slots)

    def _company(self, row: int, word: int) -> dict[int, tuple[float, int]]:
        """How often ``word`` is expected and told in the statements that had each entry told
        before."""
        self._unsuited(row, next(iter(self.voiced.values())))
        _, statements, known = self._before[row]
        if ("company", word) not in known:
            times: dict[int, int] = {}
            after: dict[int, int] = {}
            every = 0
            for said, before in statements:
                told = bool((said == word).any())
                every += told
                for voice in before:
                    times[voice] = times.get(voice, 0) + 1
                    after[voice] = after.get(voice, 0) + told
            share = every / max(len(statements), 1)
            known["company", word] = {v: (n * share, after[v]) for v, n in times.items()}
        return known["company", word]

    def _stands_in(self, row: int, word: int) -> bool:
        """Whether many names suit the word and many others do not, as with "he" and "she"."""
        postings = self._postings[row]
        most = len(postings.get(word, ())) / self.RARER
        heard = {voice: entry for entry, voice in self.voiced.items()}
        rare = [told for voice, told in self._company(row, word).items()
                if told[0] >= self.KNOWN and len(postings.get(heard[voice], ())) <= most]
        suits = sum(told - due >= self.SURE * due ** 0.5 for due, told in rare)
        return min(suits, sum(due - told >= self.SURE * due ** 0.5
                              for due, told in rare)) >= self.NAMES

    def _statement(self, row: int, slot: int) -> list[int]:
        """The records of the statement that this one is of, in the order told."""
        members, voices = self._members[row], set(self.voiced.values())

        def told(s: int) -> tuple[set[int], set[int]]:
            held = set(members[s].tolist())
            return held - self.own_entries, held & voices

        this = told(slot)
        rarest = min(this[0], key=lambda e: len(self._postings[row][e]))
        return sorted((s for s in self._postings[row][rarest] if told(s) == this),
                      key=lambda s: float(self.stamps[row, s]))

    def _by_name(self, row: int, cue: np.ndarray, goes_on: bool) -> int:
        """Where the word due only stands in for somebody the question names: the record of the
        name, in the statement before that says it, and after the name what follows; else -1.
        ``goes_on``: the brain repeats what it has said, a name among it."""
        spoken = np.isin(cue, list(self.own_entries))
        slot = self._read_distinct(row, cue[~spoken] if goes_on else cue)
        if slot < 0:
            return -1
        members = self._members[row]
        held, weight = set(members[slot].tolist()), self.weights(row, cue)
        name = {e for e, w, own in zip(cue.tolist(), weight, spoken, strict=True)
                if not own and w >= self.PART * weight.max() and e not in held
                and self.voiced.get(e) in held}
        if not name:
            return -1
        slots = self._statement(row, slot)
        words = [self.said(row, s) for s in slots]
        at = (next((i for i, e in enumerate(words) if self._stands_in(row, e)), -1) if goes_on
              else slots.index(slot) if self._stands_in(row, self.said(row, slot)) else -1)
        if at < 0:
            return -1
        run = self._name(row, name, held)
        company = self._company(row, words[at])
        told = [company.get(self.voiced[self.said(row, s)], (0.0, 0)) for s in run]
        if not run or any(due >= self.COMMON and times < 0.8 * due for due, times in told):
            return -1  # "he" is not said of Laura: the statement is about somebody else
        self.named = slots[at]
        if not goes_on:
            return run[0]
        led = [s for s in slots if np.isin(cue[spoken], members[s]).any()]
        if led:
            return led[0]  # the brain's last two words lead on in the statement itself
        order = [*slots[:at], *run, *slots[at + 1:]]
        voices = [self.voiced.get(self.said(row, s), -1) for s in order]
        return next((after for voice, after in zip(voices, order[1:], strict=False)
                     if voice == self._latest.get(row)), -1)

    def _name(self, row: int, name: set[int], held: set[int]) -> list[int]:
        """The records of the entries of ``name`` that stand together in the statement told before
        the one that holds ``held``."""
        slots = sorted({s for e in name for s in self._postings[row].get(e, ())
                        if self.said(row, s) == e}, key=lambda s: float(self.stamps[row, s]))
        for start in slots:
            told = self._statement(row, start)
            voices = {self.voiced.get(self.said(row, s), -1) for s in told}
            if len(voices - held) > 1:  # a mark such as the full stop is not told again
                continue
            last = told.index(start)
            while last + 1 < len(told) and self.said(row, told[last + 1]) in name:
                last += 1
            return told[told.index(start):last + 1]
        return []

    def _unsaid(self, row: int, cue: np.ndarray, said: set[int]) -> int:
        """In the statement that answers the cue, the record of the word after the latest one said;
        where that is ``said`` already, of the first word that is not. -1 where all are."""
        question = cue[~np.isin(cue, list(self.own_entries))]
        first = self._read_distinct(row, question, match=self.FIRST)
        if first < 0:
            return -1
        members, postings = self._members[row], self._postings[row]

        def heard(slot: int) -> set[int]:
            return set(members[slot].tolist()) - self.own_entries

        statement = heard(first)
        rarest = min(statement, key=lambda e: len(postings[e]))
        slots = sorted((s for s in postings[rarest] if heard(s) == statement),
                       key=lambda s: float(self.stamps[row, s]))
        words = [self.voiced.get(self.said(row, s), -1) for s in slots]
        left = [i for i, word in enumerate(words) if word not in said]
        after = [i for i in left if i and words[i - 1] == self._latest.get(row)]
        return slots[(after or left)[0]] if left else -1

    def _own_chain(self, row: int, cue: np.ndarray) -> list[int]:
        """Each head's record with ``own``: the answering record, then the one before it."""
        self.linked.pop(row, None)
        silent = [-1] * (self.heads - 1)
        self.named = self.fit = None
        if self.unsaid and self.weighing:
            repeated = np.isin(cue, list(self.voiced.values()))
            if self.naming:
                slot = self._by_name(row, cue[~repeated], bool(repeated.any()))
                if slot >= 0:
                    return [slot, *silent]
                self.named = None
            if repeated.any():
                return [self._unsaid(row, cue[~repeated], set(cue[repeated].tolist())), *silent]
        one = [self._read_distinct(row, cue), *silent]
        spoken = np.isin(cue, list(self.own_entries))
        question, said = cue[~spoken], cue[spoken]
        first = self._read_distinct(row, question, match=self.FIRST)
        if first < 0:
            return one
        held = self._members[row][first]
        held = held[~np.isin(held, list(self.own_entries))]
        weight = self.weights(row, question)
        rest = question[(weight >= self.distinct * weight.max()) 
                        & ~self._answered(row, question, first)]
        told = held[~np.isin(held, question)]
        # a name leads on, a mark or a little word that many records hold does not
        told = told[self.weights(row, told) >= self.NAMING * self.weights(row, held).mean()]
        if not len(rest) or not len(told):
            return one
        if self.weights(row, rest).sum() < self.OPEN * weight.sum():
            return one  # the first answers most of the question
        # the records that say as much as the first are its own statement, a word further on
        able = (self._shares(row, rest) >= self.REST) & (self._shares(row, told) >= self.TOLD)
        able &= self._shares(row, held, weighed=False) < 1.0 - 1e-9
        second = self._read_distinct(row, np.unique(np.concatenate([told, rest, said])),
                                     exclude=np.flatnonzero(~able))
        if second < 0:
            return one
        self.linked[row] = first
        return [second, first, *silent][: self.heads]

    def _shares(self, row: int, entries: np.ndarray, weighed: bool = True) -> np.ndarray:
        """The share of the entries' weight, or of their number, that each record holds."""
        weight = self.weights(row, entries) if weighed else np.ones(len(entries))
        out = np.zeros(self.stores[row].count)
        for e, w in zip(entries.tolist(), weight.tolist(), strict=True):
            if w:
                out[self._postings[row][e]] += w
        return out / max(float(weight.sum()), 1e-12)

    def _rest(self, row: int, slots: list[int], cue: np.ndarray) -> int:
        """The next head's record with ``rest``: cued by the record before's entries outside
        the cue and the cue's entries of weight (at least ``distinct`` of its heaviest) that the
        record before does not hold; -1 where it holds them all."""
        if slots[-1] < 0:
            return -1
        assert self.distinct is not None
        members = self._members[row][slots[-1]]
        weight = self.weights(row, cue)
        heavy = weight >= max(self.distinct * float(weight.max(initial=0.0)), 1e-12)
        asked = cue[heavy & ~np.isin(cue, members)]
        if not len(asked):
            return -1
        told = members[~np.isin(members, cue)]
        return self._read_distinct(row, np.union1d(told, asked), exclude=slots)

    def _hear_turns(self, x: np.ndarray) -> None:
        """One moment with turns: the moment after a turn is written under the turn's key and
        begins the next window, a turn takes its key from its window, and any other moment
        joins the window."""
        batch = len(x)
        codes = np.asarray(self.message.code(x), dtype=np.float64)
        value = self.since == 0
        turned = (x[:, self.turn] > 0) & ~value
        if not self._private:
            self.heard += codes.sum(axis=0)
            self.moments += batch
            for row in np.flatnonzero(value):
                held = (self._asked[row] if self.attention is not None
                        else self._cues[row] if self.asked and self.counting else ())
                if not x[row].any() and len(held):
                    self.questions += 1  # a question: its entries are counted once each
                    for e in set(np.asarray(held).tolist()):
                        self.asked_in[e] = self.asked_in.get(e, 0) + 1
                if not (x[row].any() and self.key[row].any()):
                    continue
                if self.distinct is None:
                    self.record(int(row), self.key[row], x[row])
                    continue
                # the whole statement, every telling a record of its own
                store = self.stores[int(row)]
                whole = np.maximum(self.key[row], codes[row])
                said = self.entry(codes[row])
                slot, _ = store.write(
                    whole, x[row], recognised=-1,
                    surprise=None if self._told is None else float(self._told[row]),
                )
                if self.batched:
                    self._index[row, :, slot] = whole.astype(np.uint8)
                self._hold(int(row), int(slot), np.union1d(self._cues[row], [said]))
                if self.attention is not None:
                    self._said[row][int(slot)] = said
                self.stamps[row, slot] = store.writes
                self.counts["writes"] += 1
        grow = ~value & ~turned
        self.window[grow] = np.maximum(self.window[grow], codes[grow])
        if self.distinct is not None:
            for row in np.flatnonzero(grow):
                if codes[row].any():
                    heard = self.entry(codes[row])
                    if self.own is not None and not x[row, : self.own].any():
                        self.own_entries.add(heard)
                    elif self.told and heard not in self.voiced:
                        voice = np.zeros((1, x.shape[1]))
                        voice[0, self.own:] = x[row, : x.shape[1] - self.own]
                        if voice.any():
                            self.voiced[heard] = self.entry(self.message.code(voice)[0])
                    if self.unsaid and heard in self.own_entries and (
                            heard in self.voiced.values()):
                        self._latest[int(row)] = heard
                    if (self.talked and self.weighing and heard in self.own_entries
                            and heard in self.voiced.values()
                            and not self._wsets[row] - self.own_entries):
                        self._open.setdefault(int(row), set()).add(heard)
                    else:
                        self._wsets[row].add(heard)
                    if self.attention is not None:
                        self._wlists[row].append(heard)
        for row in np.flatnonzero(turned):
            self.key[row] = (self.content(self.window[row]) if self.distinct is None
                             else self.window[row].copy())
            self.window[row] = 0.0
            if self.distinct is not None:
                self._cues[row] = np.array(sorted(self._wsets[row]), dtype=np.int64)
                self._wsets[row] = set()
                self._talk[int(row)] = self._open.pop(int(row), set())
            if self.attention is not None:
                self._asked[row] = np.array(self._wlists[row], dtype=np.int64)
                self._wlists[row] = []
        self.since = np.where(turned, 0, -1).astype(np.int64)
        if self._private:
            return
        self._cache = {}
        self._live(batch)

    def record(self, row: int, key: np.ndarray, value: np.ndarray) -> None:
        """A statement of stream ``row``: ``value`` under ``key``, written where it says more
        than the record the key finds (the same key and value write nothing, the same key and
        another value revise that record, a key no record holds takes a slot)."""
        store = self.stores[row]
        key = store._key(key)
        binary = self.batched and bool(((key == 0) | (key == 1)).all())
        found = -1
        if store.count and binary and key.any():
            cached = self._cache.get(row)
            if cached is not None and cached[2] == store.writes and np.array_equal(cached[1], key):
                found = cached[0]  # the read before the settle, of the same records and key
            else:
                found = int(self._choices(np.array([row]), key[None, :], 1)[0, 0])
        elif store.count and self._store_coarse:
            cached = self._cache.get(row)
            if cached is not None and cached[2] == store.writes and np.array_equal(cached[1], key):
                found = cached[0]  # the read before the settle, through the address
            else:
                found = store.read(key, credit=False).first()
        elif store.count:
            found = store.read(key, credit=False).first()
        surprise = None if self._told is None else float(self._told[row])
        if store.count and self._holds(store, found, key, self.revise) and np.array_equal(
            np.asarray(store.values[found], dtype=np.float64), value
        ):
            self.counts["agreed"] += 1  # the moment says nothing the record does not
            if self.strength:  # yet it was told again: one more telling
                store.retell(found, surprise)
            return
        if self.batched or self._store_coarse:
            # the store's own recognition, on the slot the read found
            recognised = -1
            if found >= 0 and store.revise:
                score = float(np.asarray(store.keys[found]) @ key.astype(store.dtype))
                norm = float(np.linalg.norm(key) * np.linalg.norm(store.keys[found]))
                if norm > 0 and score / norm >= store.revise:
                    recognised = found
            slot, revised = store.write(key, value, recognised=recognised, surprise=surprise)
            if not self._store_coarse:
                if binary:
                    self._index[row, :, slot] = key.astype(np.uint8)
                else:
                    self._binary = False  # a key of other values: the stores read one by one
        else:
            slot, revised = store.write(key, value, surprise=surprise)
        self.counts["writes"] += 1
        self.counts["revisions"] += int(revised)

    def _live(self, batch: int) -> None:
        """One moment of every stream's records: each fades by the store's law."""
        if not self.batched:
            for row, store in enumerate(self.stores[:batch]):
                store.moment()
                if self.strength and self.distinct is not None:
                    self._forgotten(row, store)
            return
        held = max((store.count for store in self.stores[:batch]), default=0)
        if not held:
            return
        probe = self.stores[0]
        assert probe.idle is not None and probe.hold is not None
        recent = self._recent[:batch, :held]
        deep = self._deep[:batch, :held]
        rate = recent * (1.0 / probe.FLOOR)
        np.multiply(rate, rate, out=rate)
        rate += 1.0
        if np.isfinite(probe.depth):
            law = deep * (1.0 / probe.depth)
            np.multiply(law, law, out=law)  # ORDER is 4: two squarings
            np.multiply(law, law, out=law)
            law += 1.0
            rate *= law
        np.divide(1.0, rate, out=rate)
        self._faded[:batch, :held] += rate
        recent *= 1.0 - 1.0 / probe.idle
        if np.isfinite(probe.hold):
            deep *= 1.0 - 1.0 / probe.hold

    # -- the memory contract

    def reset(self, batch: int, rows: np.ndarray | None = None) -> None:
        """Streams that begin hold no turn; every record stays."""
        self._delivered = []
        if rows is None or len(self.since) != batch:
            self.since = np.full(batch, -1, dtype=np.int64)
            self.read_slots = np.full((batch, self.heads), -1, dtype=np.int64)
            if self.turn is not None:
                self.window = np.zeros((batch, self.width))
                self.key = np.zeros((batch, self.width))
                self._wsets = [set() for _ in range(batch)]
                self._cues = [np.zeros(0, dtype=np.int64) for _ in range(batch)]
                if self.attention is not None:
                    self._wlists = [[] for _ in range(batch)]
                    self._asked = [np.zeros(0, dtype=np.int64) for _ in range(batch)]
        else:
            self.since[rows] = -1
            self.read_slots[rows] = -1
            if self.turn is not None and len(self.window) == batch:
                self.window[rows] = 0.0
                self.key[rows] = 0.0
            if len(self._wsets) == batch:
                for row in np.arange(batch)[rows].tolist():
                    self._wsets[row] = set()
                    self._talk.pop(row, None)
                    self._open.pop(row, None)
                    self._cues[row] = np.zeros(0, dtype=np.int64)
                    if len(self._wlists) == batch:
                        self._wlists[row] = []
                        self._asked[row] = np.zeros(0, dtype=np.int64)
        self._cache = {}

    def snapshot(self) -> dict[str, Any]:
        """What ``reset`` changes of the streams (their turns, windows, keys and reads; no
        record), for ``resume`` to put back where the moment that ended an episode is
        refused."""
        return {
            "since": self.since.copy(), "read_slots": self.read_slots.copy(),
            "window": self.window.copy(), "key": self.key.copy(),
            "_wsets": [set(held) for held in self._wsets],
            "_cues": [held.copy() for held in self._cues],
            "_wlists": [list(held) for held in self._wlists],
            "_asked": [held.copy() for held in self._asked],
            "_delivered": list(self._delivered), "_latest": dict(self._latest),
            "_talk": {row: set(held) for row, held in self._talk.items()},
            "_open": {row: set(held) for row, held in self._open.items()},
        }

    def resume(self, held: Mapping[str, Any]) -> None:
        """The streams as a ``snapshot`` held them."""
        for name, value in held.items():
            setattr(self, name, value)
        self._cache = {}

    def keep(self, rows: np.ndarray) -> None:
        """Keep the streams of ``rows``, their records with them."""
        index = np.arange(len(self.since))[rows]
        self.stores = [self.stores[int(i)] for i in index if int(i) < len(self.stores)]
        self.since, self.read_slots = self.since[index], self.read_slots[index]
        if self.turn is not None and len(self.window) >= len(index):
            self.window, self.key = self.window[index], self.key[index]
        if len(self.stamps) >= len(index):
            self.stamps = self.stamps[index]
        kept = [int(i) for i in index if int(i) < len(self._members)]
        self._members = [self._members[i] for i in kept]
        self._postings = [self._postings[i] for i in kept]
        self._beside = {}
        if len(self._wsets) >= len(index):
            self._wsets = [self._wsets[int(i)] for i in index]
            self._cues = [self._cues[int(i)] for i in index]
        for name in ("_talk", "_open"):
            held = getattr(self, name)
            setattr(self, name, {at: held[int(i)] for at, i in enumerate(index) if int(i) in held})
        if self.attention is not None:
            self._said = [self._said[i] for i in kept if i < len(self._said)]
            if len(self._wlists) >= len(index):
                self._wlists = [self._wlists[int(i)] for i in index]
                self._asked = [self._asked[int(i)] for i in index]
            if self.attended is not None:
                self.attended.last = {}
        self._bank()

    def clear(self) -> None:
        """Empty every stream's records."""
        self.stores = []
        self.stamps = np.zeros((0, self.capacity))
        self._members, self._postings = [], []
        self._said = []
        self._beside = {}
        self.counts = dict.fromkeys(self.counts, 0)
        self._bank()

    def _reader(self) -> LongTermRecords:
        """A private read with its own choices, work and lesson, sharing the held records."""
        out = copy(self)
        out.read_slots = self.read_slots.copy()
        out._delivered = []
        if self.attended is not None:
            out.attended = copy(self.attended)
            out.attended.records = out
            out.attended.last = {}
        out.counts = dict(self.counts)
        out._cache = {}
        out._private = True
        return out

    def branch(self) -> LongTermRecords:
        """A private copy for an imagined branch: it reads the live records, credits none and
        writes none."""
        out = self._reader()
        out.since = self.since.copy()
        out.window, out.key, out.heard = self.window.copy(), self.key.copy(), self.heard.copy()
        out._wsets = [set(held) for held in self._wsets]
        out._cues = [held.copy() for held in self._cues]
        out._wlists = [list(held) for held in self._wlists]
        out._asked = [held.copy() for held in self._asked]
        out.linked = dict(self.linked)
        out.asked_in, out.own_entries = dict(self.asked_in), set(self.own_entries)
        out.voiced, out.weighing = dict(self.voiced), self.weighing
        out._latest = dict(self._latest)
        out._talk = {row: set(held) for row, held in self._talk.items()}
        out._open = {row: set(held) for row, held in self._open.items()}
        out._entries, out._codes = dict(self._entries), list(self._codes)
        return out

    def streams(self) -> dict[str, np.ndarray]:
        """What the streams hold, the records apart (with turns, their windows and keys)."""
        out: dict[str, np.ndarray] = {"since": self.since, "read_slots": self.read_slots}
        if self.turn is not None:
            out.update(window=self.window, key=self.key)
        return out

    # a record's arrays a checkpoint keeps, the first ``count`` rows of each, and the address's
    SAVED_ROWS = ("keys", "values", "deep", "recent", "faded")
    SAVED_ADDRESS_ROWS = ("units", "places")

    def to_dict(self) -> dict[str, Any]:
        out = {
            "capacity": self.capacity, "heads": self.heads, "amplitude": self.amplitude,
            "match": self.match, "revise": self.revise, "seed": self.seed,
            "records": [s.count for s in self.stores], **self.counts,
        }
        if self.turn is not None:
            out.update(turn=self.turn, rare=self.rare)
        if self.distinct is not None:
            out["distinct"] = self.distinct
        if self.best:
            out["best"] = True
        if self.rest:
            out["rest"] = True
        if self.own is not None:
            out["own"] = self.own
        if self.asked:
            out["asked"] = True
        if self.alike:
            out["alike"] = self.alike
        if self.told:
            out["told"] = self.told
        if self.unsaid:
            out["unsaid"] = True
        if self.naming:
            out["named"] = True
        if self.talked:
            out["talked"] = self.talked
        if self.missing is not None:
            out["missing"] = True
        if self.attention is not None:
            out["attention"] = self.attention
        if self.motor:
            out["motor"] = self.motor
        out.update(self.address())
        return out

    def arrays(self) -> dict[str, np.ndarray]:
        """What a checkpoint keeps (``Brain.save``): the streams' turns and every stream's
        records, the first ``count`` rows of each array (``store/<s>/<name>``), the store's
        counts (``store/<s>/state``) and, with an address, its lists."""
        out = {name: value.copy() for name, value in self.streams().items()}
        if self.turn is not None:
            out.update(heard=self.heard.copy(), moments=np.array(self.moments))
        if self.distinct is not None:
            # the records' entries as (stream, slot, entry) rows, the windows' and cues' as
            # (stream, entry) rows
            entries_held = [
                (row, slot, e) for row, members in enumerate(self._members[: len(self.stores)])
                for slot, entries in sorted(members.items()) for e in entries.tolist()
            ]
            window = [(row, e) for row, entries in enumerate(self._wsets) for e in sorted(entries)]
            cue = [(row, e) for row, entries in enumerate(self._cues) for e in entries.tolist()]
            out.update(stamps=self.stamps[: len(self.stores)].copy(),
                       codebook=self.codebook.astype(np.uint8),
                       held=np.array(entries_held, dtype=np.int64).reshape(-1, 3),
                       window_entries=np.array(window, dtype=np.int64).reshape(-1, 2),
                       cue_entries=np.array(cue, dtype=np.int64).reshape(-1, 2))
        if self.own is not None:
            out["own_entries"] = np.array(sorted(self.own_entries), dtype=np.int64)
        if self.told:
            out["voiced"] = np.array(sorted(self.voiced.items()), dtype=np.int64).reshape(-1, 2)
        if self.unsaid:
            out["latest"] = np.array(sorted(self._latest.items()), dtype=np.int64).reshape(-1, 2)
        if self.talked:
            for name, talk in (("talk", self._talk), ("talk_open", self._open)):
                rows = [(row, e) for row, said in sorted(talk.items()) for e in sorted(said)]
                out[name] = np.array(rows, dtype=np.int64).reshape(-1, 2)
        if self.attended is not None:
            # the windows and questions in the order heard, as (stream, entry) rows in order,
            # and the heads' maps
            out.update(
                window_order=np.array([(row, e) for row, held in enumerate(self._wlists)
                                       for e in held], dtype=np.int64).reshape(-1, 2),
                asked_order=np.array([(row, e) for row, held in enumerate(self._asked)
                                      for e in held.tolist()], dtype=np.int64).reshape(-1, 2),
                **self.attended.arrays(),
            )
        if self.attended is not None or self.asked:
            out.update(asked_counts=np.array(sorted(self.asked_in.items()),
                                             dtype=np.int64).reshape(-1, 2),
                       questions=np.array(self.questions))
        for s, store in enumerate(self.stores):
            by_rows, whole = self._saved(store)
            for name in (*self.SAVED_ROWS, *by_rows, *self._strong()):
                out[f"store/{s}/{name}"] = getattr(store, name)[: store.count].copy()
            out[f"store/{s}/state"] = store._state()
            for name in whole:
                out[f"store/{s}/{name}"] = getattr(store, name).copy()
        return out

    def _strong(self) -> tuple[str, ...]:
        """The rows a checkpoint keeps of a record's strength: which records are kept for good
        and which are forgotten (``strength``)."""
        return ("kept", "gone") if self.strength else ()

    @staticmethod
    def _tables_as_rows(arrays: Mapping[str, np.ndarray]) -> dict[str, np.ndarray]:
        """The entries of a file that keeps them as tables (``sets``, ``wset``, ``cue``, as
        0.97.1 saves them) as the rows ``take`` reads."""
        out = dict(arrays)
        for name in ("sets", "wset", "cue"):
            if name not in arrays:
                raise ValueError("missing saved long-term records: the records' entries")
        sets = np.asarray(arrays["sets"])
        wset, cue = np.asarray(arrays["wset"]), np.asarray(arrays["cue"])
        if sets.ndim != 3 or wset.ndim != 2 or cue.ndim != 2:
            raise ValueError("invalid saved long-term records: the records' entries")
        out["held"] = np.argwhere(sets > 0).astype(np.int64).reshape(-1, 3)
        out["window_entries"] = np.argwhere(wset > 0).astype(np.int64).reshape(-1, 2)
        out["cue_entries"] = np.argwhere(cue > 0).astype(np.int64).reshape(-1, 2)
        for name in ("sets", "wset", "cue"):
            del out[name]
        return out

    def take(self, arrays: Mapping[str, np.ndarray], stores: int,
             counts: Mapping[str, int] | None = None) -> None:
        """Take back what ``arrays`` kept of ``stores`` streams' records and of the streams'
        turns, into a memory of the same settings (``Brain.load``). Refused where a shape
        disagrees with the settings."""
        missing = [f"store/{s}/{name}" for s in range(int(stores)) for name in
                   (*self.SAVED_ROWS, *self._strong(), "state")
                   if f"store/{s}/{name}" not in arrays]
        missing += [name for name in ("since", "read_slots") if name not in arrays]
        if missing:
            raise ValueError(f"missing saved long-term records: {missing[0]}")
        self.stores = []
        for s in range(int(stores)):
            store = self._store()
            full = {name: getattr(store, name) for name in store._names()}
            state = np.asarray(arrays[f"store/{s}/state"])
            if state.shape != (3,) or not 0 <= int(state[0]) <= self.capacity:
                raise ValueError("invalid saved long-term records: counts")
            count = int(state[0])
            by_rows, whole = self._saved(store)
            for name in (*self.SAVED_ROWS, *by_rows, *self._strong()):
                given = np.asarray(arrays[f"store/{s}/{name}"])
                if given.shape != (count, *full[name].shape[1:]):
                    raise ValueError(f"invalid saved long-term records: {name}")
                full[name][:count] = given
            for name in whole:
                if f"store/{s}/{name}" not in arrays:
                    raise ValueError(f"missing saved long-term records: store/{s}/{name}")
                full[name] = np.asarray(arrays[f"store/{s}/{name}"])
            full["state"] = state
            store.restore(full)
            self.stores.append(store)
        since = np.asarray(arrays["since"]).astype(np.int64)
        slots = np.asarray(arrays["read_slots"]).astype(np.int64)
        if since.ndim != 1 or slots.shape != (len(since), self.heads):
            raise ValueError("invalid saved long-term records: the streams' turns")
        self.since, self.read_slots = since, slots
        if self.turn is not None:
            names = ("window", "key", "heard", "moments")
            if any(name not in arrays for name in names):
                raise ValueError("missing saved long-term records: the turns' windows")
            window, key = np.asarray(arrays["window"]), np.asarray(arrays["key"])
            heard = np.asarray(arrays["heard"])
            if window.shape != (len(since), self.width) or key.shape != window.shape \
                    or heard.shape != (self.width,):
                raise ValueError("invalid saved long-term records: the turns' windows")
            self.window, self.key = window.astype(float), key.astype(float)
            self.heard, self.moments = heard.astype(float), float(np.asarray(arrays["moments"]))
        self.stamps = np.zeros((len(self.stores), self.capacity))
        self._members = [{} for _ in self.stores]
        self._postings = [{} for _ in self.stores]
        self._entries, self._codes = {}, []
        self._wsets = [set() for _ in since]
        self._cues = [np.zeros(0, dtype=np.int64) for _ in since]
        if self.distinct is not None and "sets" in arrays and "held" not in arrays:
            arrays = self._tables_as_rows(arrays)  # a 0.97.1 file keeps the entries as tables
        if self.distinct is not None:
            saved = ("stamps", "codebook", "held", "window_entries", "cue_entries")
            if any(name not in arrays for name in saved):
                raise ValueError("missing saved long-term records: the records' entries")
            codebook = np.asarray(arrays["codebook"])
            entries = len(codebook)
            stamps, held = np.asarray(arrays["stamps"]), np.asarray(arrays["held"])
            window = np.asarray(arrays["window_entries"])
            cue = np.asarray(arrays["cue_entries"])
            if (codebook.shape != (entries, self.width) or stamps.shape != self.stamps.shape
                    or held.ndim != 2 or held.shape[1] != 3 or window.ndim != 2
                    or window.shape[1] != 2 or cue.ndim != 2 or cue.shape[1] != 2
                    or (len(held) and (held.min() < 0 or held[:, 0].max() >= len(self.stores)
                                       or held[:, 1].max() >= self.capacity
                                       or held[:, 2].max() >= entries))
                    or any(len(a) and (a.min() < 0 or a[:, 0].max() >= len(since)
                                       or a[:, 1].max() >= entries) for a in (window, cue))):
                raise ValueError("invalid saved long-term records: the records' entries")
            self.stamps = stamps.astype(float)
            for code in codebook:
                self.entry(code)
            by_slot: dict[tuple[int, int], list[int]] = {}
            for row, slot, e in held.tolist():
                by_slot.setdefault((row, slot), []).append(e)
            for (row, slot), got in by_slot.items():
                self._hold(row, slot, np.unique(np.asarray(got, dtype=np.int64)))
            for row, e in window.tolist():
                self._wsets[row].add(e)
            for row, e in cue.tolist():
                self._cues[row] = np.union1d(self._cues[row], [e]).astype(np.int64)
        if self.own is not None:
            own = np.asarray(arrays.get("own_entries", [-1]))
            if own.ndim != 1 or (len(own) and (own.min() < 0 or own.max() >= self.entries)):
                raise ValueError("invalid saved long-term records: the brain's own entries")
            self.own_entries = set(own.tolist())
        if self.told:
            voiced = np.asarray(arrays.get("voiced", [-1]))
            if voiced.ndim != 2 or voiced.shape[1] != 2 or (
                    len(voiced) and (voiced.min() < 0 or voiced.max() >= self.entries)):
                raise ValueError("invalid saved long-term records: the entries in its own voice")
            self.voiced = dict(voiced.tolist())
        if self.unsaid:
            latest = np.asarray(arrays.get("latest", [-1]))
            if latest.ndim != 2 or latest.shape[1] != 2 or (len(latest) and (
                    latest.min() < 0 or latest[:, 1].max() >= self.entries)):
                raise ValueError("invalid saved long-term records: the latest word of its own")
            self._latest = dict(latest.tolist())
        self._talk, self._open = {}, {}
        if self.talked:
            for name, talk in (("talk", self._talk), ("talk_open", self._open)):
                said = np.asarray(arrays.get(name, [-1]))
                if said.ndim != 2 or said.shape[1] != 2 or (len(said) and (
                        said.min() < 0 or said[:, 0].max() >= len(since)
                        or not set(said[:, 1].tolist()) <= set(self.voiced.values()))):
                    raise ValueError("invalid saved long-term records: the talk before a question")
                for row, e in said.tolist():
                    talk.setdefault(row, set()).add(e)
        self._said = [{} for _ in self.stores]
        self._wlists = [[] for _ in since]
        self._asked = [np.zeros(0, dtype=np.int64) for _ in since]
        if self.attended is not None or self.asked:
            if any(name not in arrays for name in ("asked_counts", "questions")):
                raise ValueError("missing saved long-term records: the questions' counts")
            counted = np.asarray(arrays["asked_counts"])
            if counted.ndim != 2 or counted.shape[1] != 2 or (len(counted) and (
                    counted.min() < 0 or counted[:, 0].max() >= self.entries)):
                raise ValueError("invalid saved long-term records: the questions' counts")
            self.asked_in = {int(e): int(n) for e, n in counted.tolist()}
            self.questions = int(np.asarray(arrays["questions"]))
        if self.attended is not None:
            for name in ("window_order", "asked_order"):
                if name not in arrays:
                    raise ValueError("missing saved long-term records: the questions' order")
            ordered = [np.asarray(arrays[name]) for name in ("window_order", "asked_order")]
            if any(a.ndim != 2 or a.shape[1] != 2 or (len(a) and (
                    a.min() < 0 or a[:, 0].max() >= len(since) or a[:, 1].max() >= self.entries))
                    for a in ordered):
                raise ValueError("invalid saved long-term records: the questions' order")
            for row, e in ordered[0].tolist():
                self._wlists[row].append(e)
            asked: list[list[int]] = [[] for _ in since]
            for row, e in ordered[1].tolist():
                asked[row].append(e)
            self._asked = [np.array(held, dtype=np.int64) for held in asked]
            self.attended.take(arrays)
        if counts is not None:
            self.counts = {name: int(counts.get(name, 0)) for name in self.counts}
        self._bank()

