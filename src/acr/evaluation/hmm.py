"""Moved: Viterbi decoding is `acr.decoding.hmm`; timeline helpers are `acr.evaluation.metrics`.

Kept only so existing documentation links resolve; new code imports the modules above.
"""

from acr.decoding.hmm import (  # noqa: F401
    calibrate,
    count_changes,
    path_score,
    self_transition_rate,
    stat_penalty,
    viterbi_penalty,
    within,
)
from acr.evaluation.metrics import frame_agreement, frame_timeline, seg  # noqa: F401
