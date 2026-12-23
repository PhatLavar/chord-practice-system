"""Reuse librosa's CQT filter bank between calls with identical arguments (speed only).

librosa 0.11 rebuilds the same filters for every clip, which takes most of a short clip's time.
The filters depend on the call's arguments alone, so the chroma values stay bit-identical; this
is checked by tests/test_aux_audit_v2.py.
"""

from contextlib import contextmanager
import pickle

from librosa.core import constantq

NAME = "__vqt_filter_fft"
_memo = {}


@contextmanager
def reused_filters():
    original = getattr(constantq, NAME)

    def cached(*args, **kwargs):
        key = pickle.dumps((args, sorted(kwargs.items())))
        if key not in _memo:
            _memo[key] = original(*args, **kwargs)
        basis, n_fft, lengths = _memo[key]
        # The caller scales the basis in place, so every call gets its own copy.
        return basis.copy(), n_fft, lengths.copy()

    setattr(constantq, NAME, cached)
    try:
        yield
    finally:
        setattr(constantq, NAME, original)
