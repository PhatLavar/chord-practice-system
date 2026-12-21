"""AUX-AUDIT-v1.1 timing rules: C1 clip-initial boundaries and the J4 first-chord classes."""

import numpy as np

from acr.data.auxaudit.signal import HOP

J4_CLASSES = ("D", "R", "U")


def split_initial(boundaries, rate, hop=HOP):
    """C1: (kept, initial). A boundary less than one hop (hop / rate s) from the file start is
    clip-initial: it is reported separately and never enters the A5 hit fraction."""
    limit = hop / rate
    kept = [b for b in boundaries if b >= limit - 1e-12]
    initial = [b for b in boundaries if b < limit - 1e-12]
    return kept, initial


def span_max_db(db, rate, start, end, hop=HOP):
    """Loudest RMS frame (dB re clip max) whose start lies in [start, end); None if no frame."""
    starts = np.arange(len(db)) * hop / rate
    inside = (starts >= start - 1e-9) & (starts < end - 1e-9)
    return float(db[inside].max()) if inside.any() else None


def first_chord_class(
    first_onset,
    hop_seconds,
    midi_notes_in_first,
    first_frames_max_db,
    first_span_max_db,
    threshold_db,
    onset_near_start,
):
    """J4 class of a clip's first chord (operational rule declared in the v1.1 config).

    The protocol names the classes but no numeric test; this rule was written by the
    implementer after a first look at the 3 clips' RMS, MIDI and onsets (disclosed).

    R (render-silent first chord): MIDI has notes in the first chord span, but every RMS frame
    of that span is below `threshold_db`.
    D (detector miss, audible from the start): the first MIDI cluster starts within one hop of
    t = 0, the loudest of the first 10 RMS frames is >= `threshold_db`, and no detected onset
    lies within the A5 tolerance of the first cluster.
    U: anything else (including a first cluster that is not at the clip start).
    """
    if midi_notes_in_first and first_span_max_db is not None and first_span_max_db < threshold_db:
        return "R"
    if (
        midi_notes_in_first
        and first_onset < hop_seconds - 1e-12
        and first_frames_max_db is not None
        and first_frames_max_db >= threshold_db
        and not onset_near_start
    ):
        return "D"
    return "U"
