"""A2/A5 audio measurements: decode inventory, spectral-flux onsets, -40 dB silence frames."""

import io

import librosa
import numpy as np
import soundfile as sf

HOP = 512
FRAME = 2048


def inventory(raw):
    """Decode one audio file from bytes; duration from the decoded sample count."""
    try:
        info = sf.info(io.BytesIO(raw))
        samples, rate = sf.read(io.BytesIO(raw), dtype="float32", always_2d=True)
    except Exception as error:  # noqa: BLE001 - any decoder error is the measurement
        return dict(decode_ok=False, error=f"{type(error).__name__}: {error}")
    return dict(
        decode_ok=True,
        sample_rate=rate,
        channels=samples.shape[1],
        dtype=info.subtype,
        frames=len(samples),
        duration=len(samples) / rate,
        finite=bool(np.isfinite(samples).all()),
    )


def mono(raw):
    """Channel mean (declared downmix) as float32 plus the native rate."""
    samples, rate = sf.read(io.BytesIO(raw), dtype="float32", always_2d=True)
    return samples.mean(axis=1), rate


def onsets(samples, rate):
    """Spectral-flux onset times (librosa onset_strength + default peak picking)."""
    envelope = librosa.onset.onset_strength(y=samples, sr=rate, hop_length=HOP)
    frames = librosa.onset.onset_detect(
        onset_envelope=envelope, sr=rate, hop_length=HOP, units="frames"
    )
    return librosa.frames_to_time(frames, sr=rate, hop_length=HOP)


def level_db(samples):
    """Frame RMS in dB relative to the clip maximum, and frame centre times in samples."""
    rms = librosa.feature.rms(y=samples, frame_length=FRAME, hop_length=HOP, center=True)[0]
    peak = rms.max(initial=0.0)
    if peak <= 0:
        return np.full(len(rms), -np.inf)
    return 20 * np.log10(np.maximum(rms, 1e-12) / peak)


def boundary_hits(boundaries, detected, tolerance):
    """Per boundary: distance to the nearest detected onset and whether it is within tolerance."""
    detected = np.sort(np.asarray(detected, dtype=np.float64))
    result = []
    for boundary in boundaries:
        if not len(detected):
            result.append((boundary, None, False))
            continue
        index = np.searchsorted(detected, boundary)
        candidates = detected[max(index - 1, 0) : index + 1]
        distance = float(np.min(np.abs(candidates - boundary)))
        result.append((boundary, distance, distance <= tolerance + 1e-9))
    return result


def clip_mask(samples, rate, threshold_db, onset_time=0.0):
    """Clip-label mask on the RMS frame grid (hop 512 samples).

    A frame keeps the clip label only if it starts at/after `onset_time` and its level is at
    least `threshold_db` re clip max; every other frame is X (ignored), never N.
    Returns (keep mask, labelled seconds, X seconds, first kept time, last kept end).
    """
    db = level_db(samples)
    starts = np.arange(len(db)) * HOP / rate
    keep = (db >= threshold_db) & (starts >= onset_time - 1e-9)
    duration = len(samples) / rate
    ends = np.minimum(starts + HOP / rate, duration)
    lengths = np.clip(ends - starts, 0, None)
    labelled = float(lengths[keep].sum())
    first = float(starts[keep][0]) if keep.any() else None
    last = float(ends[keep][-1]) if keep.any() else None
    return keep, labelled, float(lengths.sum() - labelled), first, last
