"""jazznet (Zenodo 7192653 v1) name parsing and declared chord-clip label conversion."""

from acr.data.auxaudit.labels import TONES

DEGREES = {0: "1", 2: "2", 3: "b3", 4: "3", 5: "4", 6: "b5", 7: "5", 8: "#5", 9: "6", 10: "b7"}
DEGREES[11] = "7"


def parse_name(name):
    """'<root>-<octave>-<mode>-<inversion>' -> (root, octave, mode, inversion)."""
    parts = name.split("-")
    if len(parts) < 4:
        raise ValueError("Unexpected jazznet name: " + name)
    return parts[0], int(parts[1]), "-".join(parts[2:-1]), int(parts[-1])


def bass_degree(quality, inversion):
    """Harte bass degree of the k-th inversion (k-th ascending chord tone); '' for root."""
    tones = TONES[quality]
    if not 0 <= inversion < len(tones):
        raise ValueError(f"Inversion {inversion} out of range for {quality}")
    if inversion == 0:
        return ""
    interval = tones[inversion]
    if quality == "dim7" and interval == 9:
        return "bb7"
    return DEGREES[interval]


def chord_harte(root, mode, inversion, table):
    """Declared conversion of a chord clip; undeclared modes (intervals) are OOV."""
    quality = table.get(mode)
    if quality is None:
        return "OOV:" + mode
    degree = bass_degree(quality, inversion)
    return f"{root}:{quality}" + (f"/{degree}" if degree else "")
