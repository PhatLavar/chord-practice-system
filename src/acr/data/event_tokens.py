"""Strict project event interface for the pinned TE-DS 288-token template."""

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


def check_duration(duration):
    if not math.isfinite(duration) or not 0 < duration <= 25.6:
        raise ValueError("Expected clip duration in (0, 25.6] seconds")


def encode_events(events, duration):
    """Encode (onset seconds, project label); reject OOV and quantization collisions."""
    check_duration(duration)
    result = [SOS]
    previous = -1

    for start, label in events:
        if not math.isfinite(start) or not 0 <= start < duration:
            raise ValueError("Event onset lies outside the clip")
        if not isinstance(label, Integral) or not 0 <= label <= 168:
            raise ValueError("Template has no unknown token; never convert OOV/padding to N")

        tick = int(round(round(float(start), 1) * 10))
        if tick <= previous or tick / 10 >= duration:
            raise ValueError("Onsets collapse or leave the clip on the 0.1-second grid")
        if previous < 0 and (start != 0 or tick != 0):
            raise ValueError("The initial event must cover time zero")

        root = 12 if label == 0 else (label - 1) // 14
        quality = 14 if label == 0 else TOKEN_QUALITIES.index(QUALITIES[(label - 1) % 14])
        result.extend([tick, ROOT_OFFSET + root, QUALITY_OFFSET + quality])
        previous = tick

    if previous < 0:
        raise ValueError("A clip needs at least one labeled event")

    return result + [EOS]


def decode_events(tokens, duration):
    """Return complete (start, end, project label) intervals; no silent repair."""
    check_duration(duration)
    tokens = list(tokens)
    if any(not isinstance(token, Integral) or not 0 <= token < len(LABELS) for token in tokens):
        raise ValueError("Expected integer token IDs in 0..287")
    if not tokens or tokens[0] != SOS or EOS not in tokens:
        raise ValueError("Missing SOS/EOS")

    end = tokens.index(EOS)
    if any(token != PAD for token in tokens[end + 1 :]):
        raise ValueError("Only padding may follow EOS")
    body = tokens[1:end]
    if not body or len(body) % 3:
        raise ValueError("Expected complete time/root/quality triples")

    events = []
    for index in range(0, len(body), 3):
        tick, root, quality = body[index : index + 3]
        if not 0 <= tick < TIME_COUNT or not ROOT_OFFSET <= root < QUALITY_OFFSET:
            raise ValueError("Invalid time/root token")
        if not QUALITY_OFFSET <= quality < SOS:
            raise ValueError("Invalid quality token")
        if (root == ROOT_OFFSET + 12) != (quality == QUALITY_OFFSET + 14):
            raise ValueError("N root and N quality must occur together")

        start = tick / 10
        if start >= duration or (events and start <= events[-1][0]):
            raise ValueError("Expected strictly increasing onsets inside the clip")
        if not events and start != 0:
            raise ValueError("The initial event must cover time zero")

        label = (
            0
            if root == ROOT_OFFSET + 12
            else (
                1
                + (root - ROOT_OFFSET) * 14
                + QUALITIES.index(TOKEN_QUALITIES[quality - QUALITY_OFFSET])
            )
        )
        events.append((start, label))

    ends = [start for start, _ in events[1:]] + [duration]
    return [(start, end, label) for (start, label), end in zip(events, ends)]


def allowed_next(prefix, duration):
    """Grammar for project greedy inference: strict times, paired N and complete EOS."""
    check_duration(duration)
    if not prefix or prefix[0] != SOS:
        raise ValueError("Expected a prefix beginning with SOS")
    if prefix == [SOS]:
        return [0]

    phase = (len(prefix) - 1) % 3
    if phase == 1:
        return list(range(ROOT_OFFSET, QUALITY_OFFSET))
    if phase == 2:
        return (
            [QUALITY_OFFSET + 14]
            if prefix[-1] == ROOT_OFFSET + 12
            else list(range(QUALITY_OFFSET, QUALITY_OFFSET + 14))
        )

    previous_tick = prefix[-3]
    return [tick for tick in range(previous_tick + 1, TIME_COUNT) if tick / 10 < duration] + [EOS]
