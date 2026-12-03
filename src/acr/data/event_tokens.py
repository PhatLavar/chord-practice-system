"""Strict TE-DS interfaces: original template-288 and explicit unknown-289 adaptation."""

import math
from numbers import Integral

from acr.vocabulary import NOTES, QUALITIES

TIME_COUNT = 257
ROOTS = NOTES + ["N"]
TOKEN_QUALITIES = [
    "maj",
    "min",
    "dim",
    "aug",
    "maj7",
    "min7",
    "7",
    "dim7",
    "hdim7",
    "minmaj7",
    "maj6",
    "min6",
    "sus2",
    "sus4",
    "<quality>N",
]
LABELS = (
    [f"<time {tick / 10:.1f}>" for tick in range(TIME_COUNT)]
    + ROOTS
    + TOKEN_QUALITIES
    + ["<sos>", "<eos>", "<pad>"]
)
SOS, EOS, PAD = 285, 286, 287
ROOT_OFFSET, QUALITY_OFFSET = 257, 270


def vocabulary(size=288):
    """Keep template IDs stable; the 289 condition inserts X quality before SOS."""
    if type(size) is not int or size not in (288, 289):
        raise ValueError("Expected vocabulary size 288 or 289")

    labels = LABELS if size == 288 else LABELS[:SOS] + ["<quality>X"] + LABELS[SOS:]
    offset = size - 288
    return labels, SOS + offset, EOS + offset, PAD + offset


def check_duration(duration):
    if not math.isfinite(duration) or not 0 < duration <= 25.6:
        raise ValueError("Expected clip duration in (0, 25.6] seconds")


def encode_events(events, duration, *, vocabulary_size=288):
    """Encode event IDs; -100 means X only in explicit 289 mode, never token padding."""
    check_duration(duration)
    _, sos, eos, _ = vocabulary(vocabulary_size)
    result = [sos]
    previous = -1

    for start, label in events:
        if not math.isfinite(start) or not 0 <= start < duration:
            raise ValueError("Event onset lies outside the clip")
        unknown = vocabulary_size == 289 and label == -100
        if not isinstance(label, Integral) or not (0 <= label <= 168 or unknown):
            raise ValueError("Template has no unknown token; never convert OOV/padding to N")

        tick = int(round(round(float(start), 1) * 10))
        if tick <= previous or tick / 10 >= duration:
            raise ValueError("Onsets collapse or leave the clip on the 0.1-second grid")
        if previous < 0 and (start != 0 or tick != 0):
            raise ValueError("The initial event must cover time zero")

        if unknown:
            root, quality = 12, 15
        elif label == 0:
            root, quality = 12, 14
        else:
            root = (label - 1) // 14
            quality = TOKEN_QUALITIES.index(QUALITIES[(label - 1) % 14])
        result.extend([tick, ROOT_OFFSET + root, QUALITY_OFFSET + quality])
        previous = tick

    if previous < 0:
        raise ValueError("A clip needs at least one labeled event")

    return result + [eos]


def decode_events(tokens, duration, *, vocabulary_size=288):
    """Return complete (start, end, project label) intervals; no silent repair."""
    check_duration(duration)
    labels, sos, eos, pad = vocabulary(vocabulary_size)
    tokens = list(tokens)
    if any(not isinstance(token, Integral) or not 0 <= token < len(labels) for token in tokens):
        raise ValueError("Expected integer token IDs inside the declared vocabulary")
    if not tokens or tokens[0] != sos or eos not in tokens:
        raise ValueError("Missing SOS/EOS")

    end = tokens.index(eos)
    if any(token != pad for token in tokens[end + 1 :]):
        raise ValueError("Only padding may follow EOS")
    body = tokens[1:end]
    if not body or len(body) % 3:
        raise ValueError("Expected complete time/root/quality triples")

    events = []
    for index in range(0, len(body), 3):
        tick, root, quality = body[index : index + 3]
        if not 0 <= tick < TIME_COUNT or not ROOT_OFFSET <= root < QUALITY_OFFSET:
            raise ValueError("Invalid time/root token")
        if not QUALITY_OFFSET <= quality < sos:
            raise ValueError("Invalid quality token")
        if (root == ROOT_OFFSET + 12) != (quality >= QUALITY_OFFSET + 14):
            raise ValueError("N/X root and N/X quality must occur together")

        start = tick / 10
        if start >= duration or (events and start <= events[-1][0]):
            raise ValueError("Expected strictly increasing onsets inside the clip")
        if not events and start != 0:
            raise ValueError("The initial event must cover time zero")

        if quality == QUALITY_OFFSET + 15:
            label = -100
        elif root == ROOT_OFFSET + 12:
            label = 0
        else:
            label = (
                1
                + (root - ROOT_OFFSET) * 14
                + QUALITIES.index(TOKEN_QUALITIES[quality - QUALITY_OFFSET])
            )
        events.append((start, label))

    ends = [start for start, _ in events[1:]] + [duration]
    return [(start, end, label) for (start, label), end in zip(events, ends)]


def allowed_next(prefix, duration, *, vocabulary_size=288):
    """Grammar for project greedy inference: strict times, paired N and complete EOS."""
    check_duration(duration)
    _, sos, eos, _ = vocabulary(vocabulary_size)
    if not prefix or prefix[0] != sos:
        raise ValueError("Expected a prefix beginning with SOS")
    if prefix == [sos]:
        return [0]

    phase = (len(prefix) - 1) % 3
    if phase == 1:
        return list(range(ROOT_OFFSET, QUALITY_OFFSET))
    if phase == 2:
        return (
            list(range(QUALITY_OFFSET + 14, sos))
            if prefix[-1] == ROOT_OFFSET + 12
            else list(range(QUALITY_OFFSET, QUALITY_OFFSET + 14))
        )

    previous_tick = prefix[-3]
    return [tick for tick in range(previous_tick + 1, TIME_COUNT) if tick / 10 < duration] + [eos]
