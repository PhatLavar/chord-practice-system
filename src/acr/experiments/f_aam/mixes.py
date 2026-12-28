"""AAM audio mixes read one by one from their ZIP. The ZIP is untrusted and is never unpacked.

The dataset paper (doi 10.1186/s13636-023-00278-7) names FLAC at 44.1 kHz, and a script of the
authors' generator (github.com/fabianostermann/ArtificialSongGenerator) writes `<ID>_mix.<ext>`. The
real layout was unknown when this was written, so any folder, `0001.flac`, wav and mp3 are read too.
"""

import hashlib
import io
from pathlib import PurePosixPath
import re
import zipfile
import zlib

import numpy as np
import soundfile as sf

from acr.data.auxaudit.archive import members, unsafe_reason

NAME = re.compile(r"(\d{4})(?:[ _-]?mix)?", re.IGNORECASE)
# Extension -> container names that libsndfile reports for it.
FORMATS = {".wav": ("WAV", "WAVEX", "RF64"), ".flac": ("FLAC",), ".mp3": ("MP3",)}
AUDIO = (*FORMATS, ".ogg", ".opus", ".m4a", ".aac", ".wma", ".aif", ".aiff", ".wv", ".ape", ".mp4")
MAXIMUM_BYTES = 500_000_000  # one song; a larger member is not a mix
# The largest value of a 16-bit file. mp3 decoding can go beyond it.
FULL_SCALE = 32767 / 32768


def inventory(archive, expected, song_name=NAME):
    """{song: member} and what is wrong with the ZIP. The first group of `song_name` is the song.

    `layout` lists names that this reader cannot place; they say nothing about the songs, so they
    stop the run without a verdict on AAM. `problems` are the missing, extra and double songs.
    """
    listing = members(archive)
    names = [name for name, _, _ in listing]
    layout = [f"unsafe member: {n}" for n, kind, _ in listing if unsafe_reason(n, kind)]
    if len(names) != len(set(names)):
        layout.append("two members with the same name")
    found, ignored = {}, []
    for name, kind, size in listing:
        path = PurePosixPath(name)
        if kind == "dir":
            continue
        # macOS adds copies of the file attributes under the same name.
        if "__MACOSX" in path.parts or path.name.startswith("."):
            ignored.append(name)
            continue
        match, suffix = song_name.fullmatch(path.stem), path.suffix.lower()
        if match and suffix in FORMATS:
            found.setdefault(match.group(1), []).append(name)
            if size > MAXIMUM_BYTES:
                layout.append(f"too large for one song: {name}")
        elif match or suffix in AUDIO:
            layout.append(f"not a wav, flac or mp3 mix named by its song ID: {name}")
        else:
            ignored.append(name)
    missing, extra = sorted(set(expected) - set(found)), sorted(set(found) - set(expected))
    double = sorted(sid for sid, paths in found.items() if len(paths) > 1)
    problems = [
        f"{len(songs)} songs {text}: {', '.join(songs[:5])}"
        for text, songs in (("missing", missing), ("not annotated", extra), ("double", double))
        if songs
    ]
    return {sid: paths[0] for sid, paths in sorted(found.items())}, dict(
        mixes=len(found),
        missing=missing,
        extra=extra,
        double=double,
        ignored_members=ignored,
        layout=layout,
        problems=problems,
    )


def read(source):
    """Bytes of a local file (path) or of one ZIP member ((archive, member))."""
    if isinstance(source, str):
        with open(source, "rb") as stream:
            return stream.read()
    archive, member = source
    with zipfile.ZipFile(archive) as stream:
        try:
            return stream.read(member)
        except (zipfile.BadZipFile, zlib.error, EOFError, NotImplementedError) as error:
            raise ValueError(f"does not read from the ZIP: {error}") from error


def decode(raw):
    """[samples, channels] float32 and the native rate; ValueError when it is not a usable mix."""
    try:
        kind = sf.info(io.BytesIO(raw)).format
        if kind not in {name for names in FORMATS.values() for name in names}:
            raise ValueError(f"format {kind}")
        samples, rate = sf.read(io.BytesIO(raw), dtype="float32", always_2d=True)
    except (sf.LibsndfileError, ValueError, RuntimeError) as error:
        raise ValueError(f"does not decode as wav, flac or mp3: {error}") from error
    if not len(samples):
        raise ValueError("no samples")
    return samples, rate


def facts(raw, samples, rate):
    """What step 4 needs to know about the sound itself."""
    level = np.abs(samples)
    finite = bool(np.isfinite(samples).all())
    return dict(
        sha256=hashlib.sha256(raw).hexdigest(),
        rate=rate,
        channels=samples.shape[1],
        duration=len(samples) / rate,
        finite=finite,
        peak=float(level.max()) if finite else None,
        full_scale_share=float((level >= FULL_SCALE).mean()) if finite else None,
    )


def encode_flac(samples, rate):
    """16-bit FLAC, for the rehearsal only. Values beyond full scale are clipped."""
    stream = io.BytesIO()
    sf.write(stream, np.clip(samples, -1, 1), rate, format="FLAC", subtype="PCM_16")
    return stream.getvalue()
