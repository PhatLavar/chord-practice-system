"""JSON and CSV reading/writing used by every experiment.

`write_json` keeps the historical byte format (indent 2, `allow_nan=False`, trailing newline,
text mode with platform newline translation) so regenerated artifacts stay byte-identical.
"""

import csv
import json
import os
from pathlib import Path


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path, value):
    """Atomically replace `path` with the JSON text of `value`."""
    path = Path(path)
    text = json.dumps(value, indent=2, allow_nan=False) + "\n"
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        with temporary.open("w", encoding="utf-8") as stream:
            stream.write(text)
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()


def write_rows(path, rows):
    """CSV with the first row's keys as header (csv module default CRLF row ends)."""
    with Path(path).open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
