"""Acoustic evidence for retrying a suspicious teacher-forced chunk."""

from bisect import bisect_left, bisect_right
from collections import defaultdict
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from itertools import groupby, pairwise
from math import log10
from statistics import median

import numpy as np


_MIN_REPETITIONS = 10
_MIN_MATCH_GAIN = 3
_ONSET_TOLERANCE = 0.08
Tie = tuple[str, int]


@dataclass(frozen=True)
class PitchedNote:
    start: float
    end: float
    pitch: int
    instrument: str


@dataclass
class DecodedChunk:
    tokens: list[int]
    notes: list[PitchedNote]
    ended: bool


def _db(amplitude: float) -> float:
    return 20 * log10(max(float(amplitude), 1e-9))


def _frequency(pitch: int) -> float:
    return 440 * 2 ** ((pitch - 69) / 12)


@dataclass
class _Spectrum:
    frequencies: np.ndarray
    amplitudes: np.ndarray
    peaks: np.ndarray
    level: float

    @classmethod
    def from_audio(cls, samples: np.ndarray, rate: int) -> "_Spectrum":
        window = np.hanning(len(samples))
        size = max(16384, 2 ** (len(samples) - 1).bit_length())
        amplitudes = np.abs(np.fft.rfft(samples * window, size)) * (2 / window.sum())
        center = amplitudes[1:-1]
        peaks = (
            np.flatnonzero((center > amplitudes[:-2]) & (center > amplitudes[2:])) + 1
        )
        return cls(
            np.fft.rfftfreq(size, 1 / rate),
            amplitudes,
            peaks,
            _db(np.sqrt(np.mean(samples**2))),
        )

    def evidence(self, frequency: float) -> tuple[float, float]:
        width = max(1.9, 0.012 * frequency)
        offsets = np.abs(self.frequencies - frequency)
        near = self.peaks[offsets[self.peaks] <= width]
        if not near.size:
            return -90.0, -90.0
        side = (offsets <= max(12, 0.09 * frequency)) & (offsets > width)
        peak = self.amplitudes[near].max()
        noise = np.median(self.amplitudes[side])
        return _db(peak / max(noise, 1e-9)), _db(peak)

    def pitch_score(self, pitch: int) -> int:
        if self.level < -65:
            return 0
        root = _frequency(pitch)
        prominence, level = self.evidence(root)
        floor = max(-70, self.level - 32)
        supported = prominence >= 6 and level >= floor
        partials = sum(
            p >= 6 and a >= floor
            for p, a in (self.evidence(root * h) for h in (2, 3, 4))
        )
        if supported and (partials or prominence >= 14):
            return 2
        return int(supported or partials >= 2)


def _repeating(notes: Sequence[PitchedNote]) -> bool:
    groups: list[tuple[float, set[Tie]]] = []
    for note in sorted(notes, key=lambda event: event.start):
        if not groups or note.start - groups[-1][0] > 0.015:
            groups.append((note.start, set()))
        groups[-1][1].add((note.instrument, note.pitch))
    for _, chain in groupby(groups, key=lambda group: group[1]):
        times = [start for start, _ in chain]
        if len(times) >= _MIN_REPETITIONS:
            gaps = [b - a for a, b in pairwise(times)]
            middle = median(gaps)
            if sum(abs(gap - middle) <= 0.025 for gap in gaps) >= 0.9 * len(gaps):
                return True
    return False


def _matches(notes: Sequence[PitchedNote], reference: Sequence[PitchedNote]) -> int:
    """Count pitch and time matches with at most one match per note."""
    by_pitch: dict[int, list[tuple[float, int]]] = defaultdict(list)
    for index, note in enumerate(reference):
        by_pitch[note.pitch].append((note.start, index))
    for group in by_pitch.values():
        group.sort()
    candidates = []
    for index, note in enumerate(notes):
        group = by_pitch[note.pitch]
        low = bisect_left(group, (note.start - _ONSET_TOLERANCE, -1))
        high = bisect_right(
            group, (note.start + _ONSET_TOLERANCE + 1e-9, len(reference))
        )
        candidates.extend(
            (abs(time - note.start), index, other) for time, other in group[low:high]
        )
    used, matched = set(), set()
    for _, index, other in sorted(candidates):
        if index not in used and other not in matched:
            used.add(index)
            matched.add(other)
    return len(matched)


def _in_span(
    notes: Sequence[PitchedNote], start: float, end: float
) -> list[PitchedNote]:
    return [note for note in notes if start <= note.start < end]


class AcousticTieRetry:
    """Choose a supported retry before the current note state is committed."""

    def __init__(self, audio: np.ndarray, rate: int, chunk_seconds: float):
        self.audio = audio
        self.rate = rate
        self.chunk_seconds = chunk_seconds
        self.follow_up = False
        self.witnesses: dict[float, DecodedChunk] = {}

    def _spectrum(self, start: float, end: float, minimum: float) -> _Spectrum | None:
        samples = self.audio[
            max(0, round(start * self.rate)) : max(0, round(end * self.rate))
        ]
        if len(samples) < minimum * self.rate:
            return None
        return _Spectrum.from_audio(samples, self.rate)

    def _unsupported(self, cut: float, ties: tuple[Tie, ...]) -> list[Tie]:
        left = self._spectrum(cut, cut + 0.18, 0.1)
        right = self._spectrum(cut + 0.07, cut + 0.28, 0.1)
        if left is None or right is None:
            return []
        unsupported = []
        for tie in ties:
            pitch = tie[1]
            grades = [frame.pitch_score(pitch) for frame in (left, right)]
            if not any(grades) or (
                2 not in grades
                and all(
                    max(frame.pitch_score(pitch - 1), frame.pitch_score(pitch + 1)) == 2
                    for frame in (left, right)
                )
            ):
                unsupported.append(tie)
        return sorted(unsupported, key=lambda tie: (tie[0] != "electric_bass", tie[1]))

    def _shifted_ties(self, cut: float, witness: DecodedChunk) -> tuple[Tie, ...]:
        before = self._spectrum(cut - 0.09, cut, 0.08)
        after = self._spectrum(cut, cut + 0.09, 0.08)
        if (
            before is None
            or after is None
            or not witness.ended
            or _repeating(witness.notes)
        ):
            return ()
        frames = (before, after)
        ties = set()
        for note in witness.notes:
            if not note.start < cut - 0.015 or not note.end > cut + 0.025:
                continue
            grades = [frame.pitch_score(note.pitch) for frame in frames]
            roots = [frame.evidence(_frequency(note.pitch)) for frame in frames]
            weak_root = all(
                p >= 3 and level >= max(-70, frame.level - 20)
                for frame, (p, level) in zip(frames, roots, strict=True)
            )
            if min(grades) > 0 or weak_root:
                ties.add((note.instrument, note.pitch))
        return tuple(sorted(ties))

    def select(
        self,
        start: float,
        end: float,
        held: tuple[Tie, ...],
        initial: DecodedChunk,
        decode_witnesses: Callable[[list[float]], list[DecodedChunk]],
        decode_retry: Callable[[tuple[Tie, ...] | None], DecodedChunk],
    ) -> DecodedChunk:
        follow_up, self.follow_up = self.follow_up, False
        if not held:
            return initial
        initial_notes = _in_span(initial.notes, start, end)
        repeating = _repeating(initial_notes)
        if not repeating and not follow_up:
            return initial
        unsupported = self._unsupported(start, held)
        if repeating and not unsupported:
            return initial

        middle = start + self.chunk_seconds / 2
        origins = (start - self.chunk_seconds / 2, middle)
        missing = [origin for origin in origins if origin not in self.witnesses]
        if missing:
            self.witnesses.update(zip(missing, decode_witnesses(missing), strict=True))
        self.witnesses = {origin: self.witnesses[origin] for origin in origins}
        reference = []
        for origin, left, right in zip(
            origins, (start, middle), (middle, end), strict=True
        ):
            witness = self.witnesses[origin]
            if witness.ended and not _repeating(witness.notes):
                reference.extend(_in_span(witness.notes, left, right))
        if len(reference) < _MIN_MATCH_GAIN:
            return initial
        initial_matches = _matches(initial_notes, reference)

        proposals: list[tuple[Tie, ...] | None] = []
        shifted = self._shifted_ties(start, self.witnesses[origins[0]])
        if shifted and shifted != held and len(shifted) <= 5:
            proposals.append(shifted)
        if repeating:
            if len(held) > 1:
                proposals.append(tuple(tie for tie in held if tie != unsupported[0]))
            retained = tuple(tie for tie in held if tie not in unsupported)
            if retained:
                proposals.append(retained)
            proposals.append(None)
            if len(held) in (2, 3):
                proposals.extend((tie,) for tie in held if tie[0] != "electric_bass")

        for proposal in dict.fromkeys(proposals):
            retry = decode_retry(proposal)
            notes = _in_span(retry.notes, start, end)
            if not retry.ended or _repeating(notes):
                continue
            matches = _matches(notes, reference)
            if repeating:
                accepted = matches >= initial_matches + _MIN_MATCH_GAIN
            else:
                # The first post-repair chunk can support a cleaner handoff
                # even when there is no new loop or gain in confirmed onsets.
                accepted = (
                    matches >= max(_MIN_MATCH_GAIN, initial_matches)
                    and len(notes) - matches
                    <= len(initial_notes) - initial_matches - _MIN_MATCH_GAIN
                )
            if accepted:
                self.follow_up = repeating
                return retry
        return initial
