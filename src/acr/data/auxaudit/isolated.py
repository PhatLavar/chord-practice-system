"""isolated-guitar-chords (Hugging Face, pinned commit): folder labels, L4/L5 (v2, v2.1)."""

import re

NAME = re.compile(r"^([A-Ha-h]#?[mM]?)_.*_(\d+)\.wav$")
# Strums the card calls slow, by file number. Report only: v2.1 dropped the mask because the
# card's list does not reliably match the files.
CARD_SLOW = dict(Train=frozenset({5, 6, 14, 15, 23, 24}), Test=frozenset({4}))


def parse_path(relative):
    """'Train/A#m/A#m_..._7.wav' -> clip record. The folder is the label (L1)."""
    split, folder, name = relative.split("/")
    if split not in CARD_SLOW:
        raise ValueError("Unexpected split folder: " + relative)
    match = NAME.match(name)
    record = dict(clip=relative, split=split, folder=folder, number=None, name_agrees=None)
    if match:
        record["number"] = int(match[2])
        prefix = match[1][0].upper() + match[1][1:].lower()
        # German H is B natural; it only cross-checks the folder.
        record["name_agrees"] = prefix.replace("H", "B") == folder
    if folder == "Noise":
        return dict(record, label="X", root=None, quality=None, rule="L5")
    root = folder.removesuffix("m")
    if not re.fullmatch(r"[A-G]#?", root):
        raise ValueError("Unexpected chord folder: " + relative)
    quality = "min" if folder.endswith("m") else "maj"
    rule = "L4" if "garage_band" in name.lower() else ""
    if not rule and record["number"] is None:
        raise ValueError("Unexpected file name: " + relative)
    return dict(record, label=f"{root}:{quality}", root=root, quality=quality, rule=rule)


def card_slow(relative):
    """Whether the card's list calls this chord clip a slow strum."""
    clip = parse_path(relative)
    return clip["number"] in CARD_SLOW[clip["split"]]
