"""AUX-AUDIT-v4: the two approved downloads. Nothing here runs without its own stage name.

JazzSAMBA: 518 pinned members of 74 songs, by HTTP range out of two ZIPs. BPSD v3: one whole ZIP.
Addresses, sizes and md5 come from the Zenodo record; what is asked for comes from the pinned member
list, never from the server. Everything goes into a Git-ignored folder.
"""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path, PurePosixPath

from acr.data.auxaudit import remote
from acr.data.auxaudit.archive import file_digests
from acr.experiments.auxaudit import v4_common as common
from acr.experiments.auxaudit import v4_data
from acr.experiments.auxaudit.v3_common import Stopped, git


def zenodo_record(cfg, dataset):
    """{file name: (address, bytes, md5)} of the published ZIPs, and the licence as listed."""
    rules, number = cfg["parts"]["download"], cfg["datasets"][dataset]["record"]
    if remote.AGENT != rules["agent"]:
        raise ValueError("Another User-Agent than the locked one")
    address = f"{rules['records']}{number}"
    record, files = remote.read_json(address, rules["http"]), {}
    for entry in record["files"]:
        kind, _, md5 = entry["checksum"].partition(":")
        url = entry["links"]["self"]
        if not entry["key"].endswith(".zip"):
            continue
        if kind != "md5" or not url.startswith(address + "/files/"):
            raise Stopped("the record lists a file in an unknown way: " + entry["key"])
        files[entry["key"]] = (url, int(entry["size"]), md5)
    return files, record.get("metadata", {}).get("license", {}).get("id")


def private(folder):
    """The folder, after Git has confirmed that it ignores it."""
    folder = Path(folder)
    if git("check-ignore", "-q", (folder / "file").as_posix()) is None:
        raise ValueError("Git does not ignore " + folder.as_posix())
    folder.mkdir(parents=True, exist_ok=True)
    return folder


def which_zip(files, folder, rules):
    """{first folder inside the ZIP: (address, bytes)}: read from the first bytes of each ZIP."""
    result = {}
    for index, (url, size, _) in enumerate(files.values()):
        path = folder / f"start-{index}.part"
        path.unlink(missing_ok=True)
        raw = remote.fetch(url, path, 0, 200, rules, total=size).read_bytes()
        path.unlink()
        result[remote.first_name(raw).split("/")[0]] = (url, size)
    return result


def fetch_run(task):
    """Neighbouring members in one request. A damaged run is fetched once more, then refused."""
    url, size, start, stop, pins, part, root, rules = task
    targets = {pin["name"]: root / PurePosixPath(pin["name"]) for pin in pins}
    if all(remote.intact(targets[pin["name"]], pin) for pin in pins):
        return 0
    for last in (False, True):
        raw = memoryview(remote.fetch(url, part, start, stop, rules, total=size).read_bytes())
        try:
            found = {
                pin["name"]: remote.unpack(
                    bytes(raw[pin["at"] - start : pin["until"] - start]), pin
                )
                for pin in pins
            }
            break
        except remote.Broken:
            part.unlink()
            if last:
                raise
    for name, content in found.items():
        remote.put(targets[name], content)
    part.unlink()
    return stop - start


def jazzsamba(cfg, clock):
    spec, rules = cfg["datasets"]["jazzsamba"], cfg["parts"]["download"]
    folder = private(spec["folder"])
    pins = common.members(cfg, "jazzsamba")
    v4_data.JazzSamba(cfg, verify=False)  # refuses a left-out song or an unsafe name in the list
    files, licence = zenodo_record(cfg, "jazzsamba")
    zips = which_zip(files, folder, rules["http"])
    if missing := set(spec["groups"]) - set(zips):
        raise Stopped(f"no ZIP of the record starts with {missing}")
    tasks = []
    for name in spec["groups"]:
        url, size = zips[name]
        group = [pin for pin in pins if pin["name"].startswith(name + "/")]
        for start, stop, neighbours in remote.runs(group):
            part = folder / "parts" / f"{name}-{start}.part"
            tasks.append(
                (url, size, start, stop, neighbours, part, folder / "files", rules["http"])
            )
    done, received = 0, 0
    with ThreadPoolExecutor(rules["parallel"]) as pool:
        try:
            for count in pool.map(fetch_run, tasks):
                done, received = done + 1, received + count
                if done % 10 == 0 or done == len(tasks):
                    print(f"{done}/{len(tasks)} requests, {received / 1e6:.0f} MB", flush=True)
        except BaseException:
            pool.shutdown(wait=False, cancel_futures=True)
            raise
    v4_data.JazzSamba(cfg)
    return dict(
        songs=spec["recordings"],
        files=len(pins),
        bytes=sum(pin["size"] for pin in pins),
        check="size and CRC-32 of every member",
        licence_in_the_record=licence,
        zips={name: dict(bytes=size) for name, (_, size) in zips.items()},
    )


def bpsd(cfg, clock):
    spec, rules = cfg["datasets"]["bpsd"], cfg["parts"]["download"]
    folder = private(spec["folder"])
    files, licence = zenodo_record(cfg, "bpsd")
    match = [entry for entry in files.values() if entry[1] == spec["bytes"]]
    if len(match) != 1:
        raise Stopped(f"the record lists {len(match)} ZIPs of {spec['bytes']} bytes")
    url, size, md5 = match[0]
    archive, part = folder / spec["archive"], folder / (spec["archive"] + ".part")
    if not archive.is_file():
        print(f"{size / 1e6:.0f} MB; an interrupted download is continued", flush=True)
        remote.fetch(url, part, 0, size, rules["http"], total=size)
        if file_digests(part)[0] != md5:
            part.unlink()
            raise Stopped("md5 differs from the record; the file was removed, download again")
        part.replace(archive)
    found, sha256 = file_digests(archive)
    if archive.stat().st_size != size or found != md5:
        raise Stopped("the ZIP differs from the record")
    v4_data.Bpsd(cfg)
    return dict(
        recordings=spec["recordings"],
        archive=dict(bytes=size, md5=md5, sha256=sha256),
        licence_in_the_record=licence,
    )


def download_part(cfg, dataset, clock, workers=None):
    common.gate(cfg, "download", dataset)
    try:
        found = {"jazzsamba": jazzsamba, "bpsd": bpsd}[dataset](cfg, clock)
    except remote.Broken as error:
        raise Stopped(str(error)) from error
    return common.write_receipt(cfg, "download", "complete", dataset, **found)
