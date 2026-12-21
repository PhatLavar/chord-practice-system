"""AUX-AUDIT-v1.1 Guitar-TECHS roots: G1 MIDI candidates, G2 tie-break, G3 block structure.

G1: quality from the file name; root candidates = roots whose template equals the sounding
set, or, when none does, roots whose template is a strict subset of it; none -> X (non-fit).
G2: a unique candidate is taken; otherwise the candidate equal to the block-consistent root
(block start + index; block start = modal (root - index) over unique-candidate chords of the
block); otherwise X. aug always stays X.
G3: blocks of 13 (triads) or 12 (sevenths) roots, +1 semitone per chord, restarting per
inversion. Gate rule: chords are assigned to blocks in file order (chord j -> block j // size,
index j % size). The window-index and pause-delimited assignments are diagnostics only.
"""

from collections import Counter

from acr.data.auxaudit.labels import TONES

TRIADS = ("maj", "min", "dim", "aug")
NO_ROOT = ("aug",)


def block_size(quality):
    return 13 if quality in TRIADS else 12


def template(root, quality):
    return frozenset((root + t) % 12 for t in TONES[quality])


def g1_candidates(quality, sounding):
    """(roots, kind): kind 'exact', 'subset' or 'none'."""
    exact = [r for r in range(12) if template(r, quality) == sounding]
    if exact:
        return exact, "exact"
    subset = [r for r in range(12) if template(r, quality) < sounding]
    if subset:
        return subset, "subset"
    return [], "none"


def positions_by_order(windows, size):
    """Gate rule: the j-th chord of the file -> (j // size, j % size)."""
    return [(j // size, j % size) for j in range(len(windows))]


def positions_by_window(windows, size):
    """Diagnostic: 4 s window index k -> (k // size, k % size)."""
    return [(k // size, k % size) for k in windows]


def positions_by_pause(windows):
    """Diagnostic: a new block after an empty 4 s window; index = window offset in the block."""
    result, block, first = [], -1, None
    previous = None
    for k in windows:
        if previous is None or k - previous > 1:
            block += 1
            first = k
        result.append((block, k - first))
        previous = k
    return result


def block_starts(candidate_lists, positions):
    """{block: modal (root - index) % 12 over unique-candidate chords, None on a modal tie}."""
    votes = {}
    for roots, (block, index) in zip(candidate_lists, positions):
        if len(roots) == 1:
            votes.setdefault(block, Counter())[(roots[0] - index) % 12] += 1
    result = {}
    for block, counter in votes.items():
        ranked = counter.most_common()
        tie = len(ranked) > 1 and ranked[0][1] == ranked[1][1]
        result[block] = None if tie else ranked[0][0]
    return result


def expected_root(starts, position):
    start = starts.get(position[0])
    return None if start is None else (start + position[1]) % 12


def g2_roots(quality, candidate_lists, positions, starts):
    """Per chord: (root or None, rule)."""
    result = []
    for roots, position in zip(candidate_lists, positions):
        if quality in NO_ROOT:
            result.append((None, "aug-stays-x"))
        elif not roots:
            result.append((None, "no-candidate"))
        elif len(roots) == 1:
            result.append((roots[0], "unique"))
        else:
            target = expected_root(starts, position)
            if target is not None and target in roots:
                result.append((target, "block"))
            else:
                result.append((None, "tie-unresolved"))
    return result


def pattern_share(roots, positions, starts, seconds):
    """(matched seconds, resolved seconds): resolved chords whose root = block start + index."""
    matched = resolved = 0.0
    for root, position, duration in zip(roots, positions, seconds):
        if root is None:
            continue
        resolved += duration
        matched += duration * (root == expected_root(starts, position))
    return matched, resolved


def bass_constancy(roots, positions, basses):
    """(constant, resolved): resolved chords whose bass interval equals their block's mode."""
    per_block = {}
    for root, (block, _), bass in zip(roots, positions, basses):
        if root is not None:
            per_block.setdefault(block, []).append((bass - root) % 12)
    constant = resolved = 0
    for intervals in per_block.values():
        resolved += len(intervals)
        constant += Counter(intervals).most_common(1)[0][1]
    return constant, resolved
