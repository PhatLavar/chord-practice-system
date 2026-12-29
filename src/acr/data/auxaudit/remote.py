"""Single members of a remote ZIP by HTTP range, and whole files that can be continued.

The idea of reading one ZIP member with range requests is known from remotezip
(github.com/gtsystem/python-remotezip, MIT) and unzip-http (github.com/saulpw/unzip-http, MIT). No
code is copied. Here the ZIP directory is not read from the server: name, sizes, CRC and place of
every member are pinned beforehand, and a member that differs from its pin is refused.
"""

from http.client import HTTPException
import json
import os
from pathlib import Path
import struct
import time
import urllib.error
import urllib.request
import zlib

from acr.data.auxaudit.archive import unsafe_reason

AGENT = "dataset-survey"
BLOCK = 1 << 20
HEADER = struct.Struct("<4s5H3I2H")  # local file header without name and extra field
STORED, DEFLATED = 0, 8
BUSY = (408, 429, 500, 502, 503, 504)


class Broken(ValueError):
    """The server sent something else than what was pinned or asked for."""


def opened(url, headers, timeout):
    return urllib.request.urlopen(  # noqa: S310 - the caller checks the address
        urllib.request.Request(url, headers={"User-Agent": AGENT, **headers}), timeout=timeout
    )


def pause(error, attempt, rules, sleep):
    """Wait longer after every failure, or as long as the server asks for."""
    asked = getattr(error, "headers", None)
    asked = asked.get("Retry-After", "") if asked else ""
    seconds = rules["first_wait_seconds"] * 2**attempt
    if asked.isdigit():
        seconds = max(seconds, int(asked))
    sleep(min(seconds, rules["longest_wait_seconds"]))


def attempts(action, rules, sleep=time.sleep):
    """`action()` until it works; only a busy server or a broken line is worth another try.

    `action` may raise `Progress` to say that the line broke after new bytes were saved; the count
    of failures then starts again.
    """
    failed = 0
    while True:
        try:
            return action()
        except urllib.error.HTTPError as error:
            if error.code not in BUSY:
                raise Broken(f"the server answers {error.code}") from error
            last = error
        except Progress as error:
            failed, last = 0, error
        except (urllib.error.URLError, HTTPException, TimeoutError, ConnectionError) as error:
            last = error
        failed += 1
        if failed >= rules["attempts"]:
            raise Broken(f"no answer after {failed} attempts: {last}") from last
        pause(last, failed - 1, rules, sleep)


class Progress(Exception):
    """The line broke, but the saved part has grown."""


def read_json(url, rules, sleep=time.sleep):
    """A small JSON document."""

    def once():
        with opened(url, {}, rules["timeout_seconds"]) as answer:
            text = answer.read(rules["maximum_json_bytes"] + 1)
        if len(text) > rules["maximum_json_bytes"]:
            raise Broken("the record is too large")
        return json.loads(text)

    return attempts(once, rules, sleep)


def fetch(url, path, start, stop, rules, total=None, sleep=time.sleep):
    """Bytes [start, stop) of `url` in the file `path`; an interrupted file is continued."""
    path, wanted = Path(path), stop - start
    path.parent.mkdir(parents=True, exist_ok=True)

    def have():
        return path.stat().st_size if path.exists() else 0

    def once():
        before = got = have()
        if got > wanted:
            raise Broken(f"{path.name} is longer than the asked range")
        if got == wanted:
            return path
        asked = f"bytes={start + got}-{stop - 1}"
        try:
            with opened(url, {"Range": asked}, rules["timeout_seconds"]) as answer:
                place = (answer.headers.get("Content-Range") or "").strip()
                here = f"bytes {start + got}-{stop - 1}/"
                if answer.status != 206 or not place.startswith(here):
                    raise Broken(f"asked for {asked}, got {answer.status} {place}")
                if total is not None and place != here + str(total):
                    raise Broken(f"the file has another size than {total}: {place}")
                with path.open("ab") as stream:
                    while got < wanted:
                        block = answer.read(min(BLOCK, wanted - got))
                        if not block:
                            raise ConnectionError("the line ended early")
                        stream.write(block)
                        got += len(block)
        except (urllib.error.URLError, HTTPException, TimeoutError, ConnectionError) as error:
            if have() > before:
                raise Progress(str(error)) from error
            raise
        return path

    return attempts(once, rules, sleep)


def unpack(raw, pin):
    """The content of one member. `raw` starts at its local header; `pin` is its directory entry."""
    name = pin["name"]
    if unsafe_reason(name):
        raise Broken(f"{name}: {unsafe_reason(name)}")
    if len(raw) < HEADER.size:
        raise Broken(f"{name}: no local header")
    mark, _, flags, method, _, _, _, _, _, letters, extra = HEADER.unpack_from(raw)
    here = raw[HEADER.size : HEADER.size + letters]
    if mark != b"PK\3\4" or here != name.encode():
        raise Broken(f"{name}: another member lies at this place")
    if flags & 1 or method != pin["type"] or method not in (STORED, DEFLATED):
        raise Broken(f"{name}: encrypted or packed in another way")
    begin = HEADER.size + letters + extra
    packed = raw[begin : begin + pin["packed"]]
    if len(packed) != pin["packed"]:
        raise Broken(f"{name}: incomplete")
    if method == DEFLATED:
        unzip = zlib.decompressobj(-15)
        try:
            packed = unzip.decompress(packed, pin["size"] + 1)
        except zlib.error as error:
            raise Broken(f"{name}: broken data") from error
    if len(packed) != pin["size"] or zlib.crc32(packed) != pin["crc"]:
        raise Broken(f"{name}: size or CRC differs from the pin")
    return bytes(packed)


def first_name(raw):
    """Name of the member whose local header starts `raw`."""
    if len(raw) < HEADER.size or raw[:4] != b"PK\3\4":
        raise Broken("not the start of a ZIP")
    letters = HEADER.unpack_from(raw)[9]
    return raw[HEADER.size : HEADER.size + letters].decode("utf-8", "replace")


def put(path, content):
    """Write a finished file in one step."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_name(path.name + ".part")
    part.write_bytes(content)
    os.replace(part, path)


def intact(path, pin):
    """True when the file on disk is the pinned member."""
    path = Path(path)
    if not path.is_file() or path.stat().st_size != pin["size"]:
        return False
    return zlib.crc32(path.read_bytes()) == pin["crc"]


def runs(pins):
    """Neighbouring members of one ZIP in one request: [(start, stop, [pins])].

    `until` is where the next member of the ZIP begins, so nothing else is ever asked for.
    """
    result = []
    for pin in sorted(pins, key=lambda p: p["at"]):
        if result and result[-1][1] == pin["at"]:
            start, _, group = result[-1]
            result[-1] = (start, pin["until"], [*group, pin])
        else:
            result.append((pin["at"], pin["until"], [pin]))
    return result
