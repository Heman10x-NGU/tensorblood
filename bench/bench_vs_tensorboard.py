#!/usr/bin/env python3
"""Compare tensorblood with TensorBoard: bit-exact parity, negative controls, and benchmarks.

    --self-test  no Blood binary needed: a pure-Python stand-in plays its part, then deliberately broken
                 stand-ins must be caught by every check
    --quick      the real binary: parity, negative controls, and the no-network gate
    --full       --quick plus the benchmark table

Results are written as JSON and Markdown under --results. A number that was not measured is null.
Exit codes: 0 everything passed, 1 a check failed or a number is missing, 2 bad arguments.
"""

import argparse
import collections
import concurrent.futures as cf
import contextlib
import functools
import http.client
import json
import math
import multiprocessing as mp
import os
import platform
import re
import shutil
import signal
import socket
import statistics
import struct
import subprocess
import sys
import tempfile
import time

import numpy as np
from PIL import Image

if sys.argv[1:2] != ["--standin"]:  # the stand-in must not lean on TensorBoard, and starts faster without it
    import gen_tfevents as gen

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
KEEP_ALL = {"scalars": 0, "tensors": 0}
FIELDS = ("run", "tag", "n", "first_step", "last_step", "min_bits", "max_bits", "digest")
STATS = ("bytes", "records", "scalars", "skipped_non_scalar", "bad_lines", "corrupt_files", "purged")
NETWORK_SYMBOLS = re.compile(r"socket|connect|getaddrinfo|CFNetwork|NSURLSession|nw_", re.I)
POINT = np.dtype([("step", "<i8"), ("wall", "<f8"), ("val", "<f4")])
GOLDEN = bytes.fromhex(
    "1800000000000000a37f4b22090000000000408f401a0d627261696e2e4576656e743a3273ae6b56"
    "1500000000000000d6ab6b2b090000000000408f402a0a0a080a016c1500000000fc3efd9f"
)


def palette():
    """The curve colors, read from the frozen contract so the two cannot drift apart."""
    with open(os.path.join(REPO, "core", "types.blood")) as f:
        body = f.read().split("pub const PALETTE", 1)[1]
    colors = [int(h, 16) for h in re.findall(r"0x([0-9A-Fa-f]{6})u32", body)]
    return [((c >> 16) & 255, (c >> 8) & 255, c & 255) for c in colors]


# ------------------------------------------------- CRC32C and the section 5.1 digest

_CRC = []
for _b in range(256):
    for _ in range(8):
        _b = (_b >> 1) ^ (0x82F63B78 if _b & 1 else 0)
    _CRC.append(_b)


def crc32c(data):
    c, table = 0xFFFFFFFF, _CRC
    for b in data:
        c = table[(c ^ b) & 255] ^ (c >> 8)
    return c ^ 0xFFFFFFFF


def masked(crc):
    return (((crc >> 15) | (crc << 17)) + 0xA282EAD8) & 0xFFFFFFFF


def summarize(run, tag, points):
    """The --dump-summary object of one series, from a POINT array."""
    bits = points["val"].copy().view("<u4")
    bits[np.isnan(points["val"])] = 0x7FC00000
    canon = points.copy()
    canon["val"] = bits.view("<f4")
    finite = bits[np.isfinite(points["val"])]
    fv = finite.view("<f4")
    return {
        "run": run,
        "tag": tag,
        "n": len(points),
        "first_step": int(points["step"][0]),
        "last_step": int(points["step"][-1]),
        "min_bits": f"{int(finite[fv.argmin()]):08x}" if len(fv) else None,
        "max_bits": f"{int(finite[fv.argmax()]):08x}" if len(fv) else None,
        "digest": f"{crc32c(canon.tobytes()):08x}",
    }


def series_key(s):
    return (s["run"].encode("utf-8", "surrogatepass"), s["tag"].encode("utf-8", "surrogatepass"))


def to_points(steps, walls, vals):
    a = np.empty(len(steps), POINT)
    a["step"], a["wall"], a["val"] = steps, walls, vals
    return a


# ----------------------------------------------------------- reference: TensorBoard


def _quiet_tensorboard():
    from tensorboard.util import tb_logging

    tb_logging.get_logger().setLevel("ERROR")  # it warns about each purge, which the corpus causes on purpose


def _tensor_points(events, known_scalar):
    from tensorboard.util import tensor_util

    accepted = {t[0] for t in gen._DTYPES.values()}
    rows = []
    for e in events:
        if e.tensor_proto.dtype not in accepted:
            continue
        arr = tensor_util.make_ndarray(e.tensor_proto)
        if arr.size != 1:
            if known_scalar:
                raise ValueError(f"a scalars tensor has {arr.size} elements")
            continue
        with np.errstate(over="ignore", invalid="ignore"):
            rows.append((e.step, e.wall_time, arr.reshape(-1).astype("<f4")[0]))
    return np.array(rows, POINT)


def _reference_run(job):
    """Every scalar series of one run directory, as TensorBoard's EventAccumulator reads it."""
    run, path, check_ui = job
    _quiet_tensorboard()
    from tensorboard.backend.event_processing import event_accumulator, plugin_event_accumulator

    ea = event_accumulator.EventAccumulator(path, size_guidance=KEEP_ALL)
    ea.Reload()
    tags = ea.Tags()
    out, notes = {}, []
    for tag in tags["scalars"]:
        ev = ea.Scalars(tag)
        out[tag] = to_points([e.step for e in ev], [e.wall_time for e in ev], [e.value for e in ev])
    ui = None
    for tag in tags["tensors"]:
        md = ea.summary_metadata.get(tag)
        name = md.plugin_data.plugin_name if md else ""
        if name not in ("", "scalars"):
            continue
        if tag in out:
            raise ValueError(f"{run}/{tag} is both simple_value and tensor; the design defines no order for that")
        out[tag] = _tensor_points(ea.Tensors(tag), name == "scalars")
        if check_ui:
            # EventAccumulator forgets to purge tensors after a restart. The accumulator behind TensorBoard's
            # own UI does purge them, and so does the design (section 4.2), so for tensors the UI's answer wins.
            if ui is None:
                ui = plugin_event_accumulator.EventAccumulator(path, size_guidance=KEEP_ALL)
                ui.Reload()
            shown = _tensor_points(ui.Tensors(tag), name == "scalars")
            if shown.tobytes() != out[tag].tobytes():
                notes.append({"run": run, "tag": tag, "event_accumulator_n": len(out[tag]), "ui_n": len(shown)})
                out[tag] = shown
    return [summarize(run, t, p) for t, p in out.items() if len(p)], notes


def event_files(root):
    for d, _, fs in os.walk(root):
        for f in fs:
            if "tfevents" in f:
                yield os.path.join(d, f)


@functools.lru_cache(maxsize=None)  # a corpus never changes once it is read: controls edit private copies first
def reference(root, check_ui=True, jobs=1):
    dirs = sorted({os.path.dirname(f) for f in event_files(root)})
    work = [(os.path.relpath(d, root), d, check_ui) for d in dirs]
    if jobs > 1:
        with mp.get_context("spawn").Pool(min(jobs, len(work))) as pool:
            parts = pool.map(_reference_run, work, chunksize=1)
    else:
        parts = [_reference_run(w) for w in work]
    series = sorted((s for p, _ in parts for s in p), key=series_key)
    return series, [n for _, notes in parts for n in notes]


# ------------------------------------------------------------------ parity checker


def parse_summary(text):
    """(series, stats) from --dump-summary output. Raises ValueError when it breaks the section 5.1 format."""
    rows = [json.loads(line) for line in text.splitlines() if line.strip()]
    if not rows or set(rows[-1]) != {"stats"}:
        raise ValueError("the last line is not a stats object")
    stats = rows.pop()["stats"]
    if set(stats) != set(STATS) or any(type(v) is not int for v in stats.values()):
        raise ValueError(f"stats must hold exactly these integers: {', '.join(STATS)}")
    for r in rows:
        if set(r) != set(FIELDS):
            raise ValueError(f"a series has fields {sorted(r)}")
        for k in ("min_bits", "max_bits", "digest"):
            if not (r[k] is None and k != "digest") and not re.fullmatch(r"[0-9a-fA-F]{8}", str(r[k])):
                raise ValueError(f"{k} is not 8 hex digits: {r[k]!r}")
            r[k] = r[k] and r[k].lower()
    return rows, stats


def compare(ref, series, stats, corrupt_files=0):
    """Every difference between TensorBoard's series and ours. An empty list means bit-exact parity.

    Series with no points are ignored on both sides: TensorBoard lists fully purged tags, and the contract
    does not say whether --dump-summary does.
    """
    errors = []
    ours = [s for s in series if s["n"] != 0]
    keys = [series_key(s) for s in series]
    if keys != sorted(keys):
        errors.append("series are not sorted by run bytes, then tag bytes")
    if len(set(keys)) != len(keys):
        errors.append("a series is listed twice")
    a, b = {series_key(s): s for s in ref}, {series_key(s): s for s in ours}
    if not a:
        errors.append("the reference is empty, so nothing was compared")
    errors += [f"missing series {k}" for k in sorted(a.keys() - b.keys())]
    errors += [f"extra series {k}" for k in sorted(b.keys() - a.keys())]
    for k in sorted(a.keys() & b.keys()):
        for f in FIELDS:
            if type(a[k][f]) is not type(b[k][f]) or a[k][f] != b[k][f]:
                errors.append(f"{k} {f}: TensorBoard {a[k][f]!r}, tensorblood {b[k][f]!r}")
    if stats["corrupt_files"] != corrupt_files:
        errors.append(f"corrupt_files is {stats['corrupt_files']}, expected {corrupt_files}")
    if stats["bad_lines"] != 0:
        errors.append(f"bad_lines is {stats['bad_lines']} on a corpus with no text files")
    kept = sum(s["n"] for s in series)
    if stats["scalars"] - stats["purged"] != kept:
        errors.append(f"stats: scalars {stats['scalars']} - purged {stats['purged']} is not the {kept} points listed")
    return errors


class Target:
    """The program under test: the Blood binary, or the Python stand-in."""

    def __init__(self, *cmd):
        self.cmd = list(cmd)
        self.env = {k: v for k, v in os.environ.items() if k != "BLOOD_UI_HEADLESS_SCRIPT"}

    def run(self, *args, timeout=600):
        p = subprocess.run([*self.cmd, *args], capture_output=True, env=self.env, timeout=timeout)
        if p.returncode != 0:
            raise RuntimeError(f"exit {p.returncode} from {' '.join(args)}: {p.stderr.decode(errors='replace')[-400:]}")
        return p.stdout.decode("utf-8")

    def dump(self, root, *extra):
        return parse_summary(self.run(root, "--dump-summary", *extra))

    def render(self, root, png):
        info = json.loads(self.run(root, "--render-png", png))
        with Image.open(png) as im:
            px = np.asarray(im.convert("RGB")).astype(np.int16)
        if (info["px_w"], info["px_h"]) != (px.shape[1], px.shape[0]):
            raise ValueError(f"reported size {info['px_w']}x{info['px_h']}, PNG is {px.shape[1]}x{px.shape[0]}")
        return px


# --------------------------------------------------------------- negative controls


def records(path):
    """(payload offset, payload length) of every record in an event file."""
    with open(path, "rb") as f:
        data = f.read()
    at = 0
    while at < len(data):
        n = struct.unpack_from("<Q", data, at)[0]
        yield at + 12, n
        at += 16 + n


def patch(path, at, data):
    with open(path, "r+b") as f:
        f.seek(at)
        f.write(data)


def curve_mask(px):
    """Color index + 1 of each pixel that shows a palette color, 0 elsewhere."""
    out = np.zeros(px.shape[:2], np.uint8)
    for i, rgb in enumerate(palette()):
        out[(np.abs(px - np.array(rgb, np.int16)) <= 8).all(axis=2)] = i + 1
    return out


def _longest_run(row):
    edges = np.flatnonzero(np.diff(np.concatenate(([0], row.astype(np.int8), [0]))))
    return int((edges[1::2] - edges[::2]).max()) if len(edges) else 0


def level_rows(mask):
    """Center rows of the long horizontal strokes, per color. Text and swatches are far too short to count."""
    lengths = {c: np.array([_longest_run(r) for r in mask == c]) for c in np.unique(mask) if c}
    widest = max((v.max() for v in lengths.values()), default=0)
    out = {}
    for c, v in lengths.items():
        rows = np.flatnonzero(v >= max(20, 0.3 * widest))
        if len(rows):
            groups = np.split(rows, np.flatnonzero(np.diff(rows) > 1) + 1)
            out[int(c)] = [float(g[0] + g[-1]) / 2 for g in groups]
    return out


def _write_run(root, name, vals, tag="flat/line"):
    with gen.EventFile(os.path.join(root, name), 1, gen.WALL_BASE) as f:
        for i, v in enumerate(vals):
            f.scalar(tag, i, gen.WALL_BASE + i, v)


def control_flipped_byte(t, tmp, rng, corpus):
    """One flipped payload byte: the digest changes, corrupt_files is 1, and parity still holds.

    One flip hits a float value, where the record still parses and only the CRC can tell. The other hits any byte.
    """
    return _flip_once(t, tmp, rng, corpus, True) or _flip_once(t, tmp, rng, corpus, False)


def _flip_once(t, tmp, rng, corpus, in_value):
    root = os.path.join(tmp, f"flip-{in_value}")
    shutil.copytree(corpus, root)
    before, st0 = t.dump(root)
    path = rng.choice(sorted(f for f in event_files(root) if not in_value or "run_002" in f or "run_004" in f))
    recs = list(records(path))
    recs = recs[len(recs) // 4 : len(recs) * 3 // 4]
    with open(path, "rb") as f:
        data = f.read()
    # A simple_value event ends with field 2, wire type 5, then the four bytes of the float.
    floats = [(at + n - 4, 4) for at, n in recs if data[at + n - 5] == 0x15]
    at, n = rng.choice(floats if in_value and floats else recs)
    at += rng.randrange(n)
    patch(path, at, bytes([data[at] ^ rng.randrange(1, 256)]))
    after, st1 = t.dump(root)
    if st0["corrupt_files"] != 0 or st1["corrupt_files"] != 1:
        return f"corrupt_files went from {st0['corrupt_files']} to {st1['corrupt_files']}, expected 0 to 1"
    if [s["digest"] for s in before] == [s["digest"] for s in after]:
        return "no digest changed"
    if not compare(reference(corpus)[0], after, st1, corrupt_files=1):
        return "the parity checker accepted a corrupt corpus as equal to the original"
    errors = compare(reference(root)[0], after, st1, corrupt_files=1)
    return f"TensorBoard stops at the same record, but: {errors[0]}" if errors else None


def control_one_bit_value(t, tmp, rng, corpus):
    """The lowest bit of one value, with a valid CRC: only that series changes, and only in value fields."""
    root = os.path.join(tmp, "ulp")
    _write_run(root, "a", [1.0 + i for i in range(50)])
    _write_run(root, "b", [1.0 + i for i in range(50)])
    before, _ = t.dump(root)
    path = next(f for f in event_files(root) if os.path.basename(os.path.dirname(f)) == "a")
    at, n = list(records(path))[rng.randrange(2, 50)]
    with open(path, "rb") as f:
        data = bytearray(f.read())
    spot = data.index(b"\x15", data.index(b"flat/line", at)) + 1  # simple_value: field 2, wire type 5
    data[spot] ^= 1
    data[at + n : at + n + 4] = struct.pack("<I", masked(crc32c(data[at : at + n])))
    patch(path, 0, bytes(data))
    after, stats = t.dump(root)
    if stats["corrupt_files"]:
        return "a record with a valid CRC was called corrupt"
    if before[0]["digest"] == after[0]["digest"]:
        return "the digest missed a one-bit change"
    return None if before[1] == after[1] else "a different run changed too"


def control_hidden_runs(t, tmp, rng, corpus):
    """With no run to show, no curve-colored pixel remains. The CLI has no hide switch, so the event files
    are renamed until discovery no longer matches them."""
    root = os.path.join(tmp, "hidden")
    for r in range(3):
        fn = gen.curve(rng)
        _write_run(root, f"r{r}", [fn(i / 300) for i in range(300)])
    shown = int(np.count_nonzero(curve_mask(t.render(root, os.path.join(tmp, "shown.png")))))
    if shown < 300:
        return f"only {shown} curve-colored pixels before hiding, so the check proves nothing"
    for f in list(event_files(root)):
        os.rename(f, os.path.join(os.path.dirname(f), "hidden.bin"))
    left = int(np.count_nonzero(curve_mask(t.render(root, os.path.join(tmp, "hidden.png")))))
    return f"{left} curve-colored pixels remain" if left else None


def control_changed_data(t, tmp, rng, corpus):
    """The same data gives the same curves, and different data gives different ones."""
    masks = []
    fns = [gen.curve(rng), gen.curve(rng)]
    data = [[fn(i / 300) for i in range(300)] for fn in fns]
    for n, vals in enumerate((data[0], data[0], data[1])):
        root = os.path.join(tmp, f"changed{n}")
        _write_run(root, "r", vals)
        masks.append(curve_mask(t.render(root, os.path.join(tmp, f"changed{n}.png"))))
    if not masks[0].any():
        return "no curve-colored pixels at all"
    if (masks[0] != masks[1]).any():
        return "two renders of the same data differ"
    changed = int(np.count_nonzero(masks[0] != masks[2]))
    return None if changed >= 50 else f"only {changed} pixels changed"


def control_flat_line(t, tmp, rng, corpus):
    """A flat line lands within 2 px of its predicted row. A second run that holds 0 and then 1 marks those two
    rows, so the prediction needs no knowledge of the layout or the y padding."""
    root = os.path.join(tmp, "flat")
    level = rng.uniform(0.2, 0.8)
    _write_run(root, "a_frame", [0.0] * 500 + [1.0] * 500)
    _write_run(root, "b_flat", [level] * 1000)
    rows = level_rows(curve_mask(t.render(root, os.path.join(tmp, "flat.png"))))
    frame = [r for r in rows.values() if len(r) == 2]
    flat = [r for r in rows.values() if len(r) == 1]
    if len(frame) != 1 or len(flat) != 1:
        return f"expected one stepped and one flat line, found strokes at rows {rows}"
    (top, bottom), got = frame[0], flat[0][0]
    want = bottom - struct.unpack("<f", struct.pack("<f", level))[0] * (bottom - top)
    return None if abs(got - want) <= 2 else f"the line is at row {got}, predicted {want:.1f}"


CONTROLS = {
    "flipped payload byte": control_flipped_byte,
    "one-bit value change": control_one_bit_value,
    "hidden runs leave no curve pixels": control_hidden_runs,
    "changed data changes the image": control_changed_data,
    "flat line on its predicted row": control_flat_line,
}


def run_control(name, target, rng, corpus):
    """None when the control passes, otherwise the reason it failed."""
    with tempfile.TemporaryDirectory(prefix="tensorblood-control-") as tmp:
        try:
            return CONTROLS[name](target, tmp, rng, corpus)
        except (RuntimeError, ValueError, KeyError, IndexError, OSError, subprocess.TimeoutExpired) as e:
            return f"{type(e).__name__}: {e}"


def mutations(series, stats):
    """(name, series, stats) copies of a correct summary, each with one deliberate error."""
    i = next(k for k, s in enumerate(series) if k and s["min_bits"])

    def edit(field, fn):
        s = [dict(x) for x in series]
        s[i][field] = fn(s[i][field])
        return s

    flip = lambda h: f"{int(h or '0', 16) ^ 1:08x}"
    yield "wrong run", edit("run", lambda v: v + "x"), stats
    yield "wrong tag", edit("tag", lambda v: v + "x"), stats
    for f in ("n", "first_step", "last_step"):
        yield f"wrong {f}", edit(f, lambda v: v + 1), stats
    for f in ("min_bits", "max_bits", "digest"):
        yield f"wrong {f}", edit(f, flip), stats
    yield "null min_bits", edit("min_bits", lambda _: None), stats
    yield "missing series", series[:i] + series[i + 1 :], stats
    yield "extra series", series + [{**series[-1], "tag": series[-1]["tag"] + "~"}], stats
    yield "duplicate series", series[: i + 1] + series[i:], stats
    yield "unsorted series", series[::-1], stats
    yield "corrupt_files is 1", series, {**stats, "corrupt_files": 1}
    yield "bad_lines is 1", series, {**stats, "bad_lines": 1}
    yield "purged off by one", series, {**stats, "purged": stats["purged"] + 1}


def check_mutations(ref, series, stats):
    missed = [name for name, s, st in mutations(series, stats) if not compare(ref, s, st)]
    return f"the parity checker accepted: {', '.join(missed)}" if missed else None


# -------------------------------------------------------------------- network gate


def network_symbols(binary):
    """Undefined symbols that look like networking. Raises when nm shows no symbols at all."""
    out = subprocess.run(["nm", "-u", binary], capture_output=True, text=True, check=True).stdout.splitlines()
    if not any(line.strip() and not line.endswith(":") for line in out):
        raise RuntimeError("nm -u printed no symbols, so the gate would prove nothing")
    return sorted({line.strip() for line in out if NETWORK_SYMBOLS.search(line)})


def manifest_grants_net(text):
    return re.search(r"\.Net\b", re.sub(r"//.*", "", text)) is not None


def network_gate(binary):
    try:
        found = network_symbols(binary)
    except (OSError, RuntimeError, subprocess.CalledProcessError) as e:
        return f"{type(e).__name__}: {e}"
    for pkg in ("core", "app"):
        with open(os.path.join(REPO, pkg, "package.blood")) as f:
            if manifest_grants_net(f.read()):
                found.append(f"{pkg}/package.blood grants .Net")
    return f"found {', '.join(found)}" if found else None


# --------------------------------------------- pure-Python stand-in for the binary
#
# Written from the design document, sharing no parsing code with TensorBoard. `fault` breaks it on purpose.


def _varint(b, i):
    r = shift = 0
    while True:
        c = b[i]
        i += 1
        r |= (c & 127) << shift
        if c < 128:
            return r & (2**64 - 1), i
        shift += 7


def _fields(b):
    i = 0
    while i < len(b):
        key, i = _varint(b, i)
        wire = key & 7
        if wire == 0:
            v, i = _varint(b, i)
        elif wire == 1:
            v, i = b[i : i + 8], i + 8
        elif wire == 5:
            v, i = b[i : i + 4], i + 4
        elif wire == 2:
            n, i = _varint(b, i)
            v, i = b[i : i + n], i + n
        else:
            raise ValueError(f"wire type {wire}")
        yield key >> 3, wire, v


def _signed(v):
    return v - 2**64 if v >= 2**63 else v


def _read_tensor(b):
    """The values of a TensorProto as float32, or None for a dtype we do not accept."""
    dtype, content, typed = 0, b"", {}
    for num, wire, v in _fields(b):
        if num == 1:
            dtype = v
        elif num == 4:
            content = v
        else:
            typed.setdefault(num, []).append((wire, v))
    # DataType: float 1, double 2, int32 3, int64 9, half 19. Then the numpy type and the typed field.
    spec = {1: ("<f4", 5), 2: ("<f8", 6), 3: ("<i4", 7), 9: ("<i8", 10), 19: ("<f2", 13)}.get(dtype)
    if spec is None:
        return None
    np_type, field = spec
    if content:
        arr = np.frombuffer(content, np_type)
    else:
        raw = []
        for wire, v in typed.get(field, ()):
            if wire == 0:
                raw.append(v)
            elif dtype in (1, 2):
                raw.extend(np.frombuffer(v, np_type).tolist())
            else:
                i = 0
                while i < len(v):
                    x, i = _varint(v, i)
                    raw.append(x)
        if dtype == 19:
            arr = np.array(raw, "<u2").view("<f2")
        elif dtype in (3, 9):
            arr = np.array([_signed(x) for x in raw], np_type)
        else:
            arr = np.array(raw, np_type)
    with np.errstate(over="ignore", invalid="ignore"):
        return arr.astype("<f4")


class StandinRun:
    def __init__(self, stats, fault):
        self.series, self.plugin, self.stats, self.fault = {}, {}, stats, fault
        self.version, self.recent = 0.0, -1

    def purge(self, step, tags):
        for t in tags:
            old = self.series.get(t, [])
            keep = [p for p in old if p[0] < step]
            self.stats["purged"] += len(old) - len(keep)
            if old:
                self.series[t] = keep

    def push(self, tag, step, wall, val):
        if self.fault == "zero-small" and abs(val) < 1e-5:
            val = np.float32(0)
        if self.fault == "lose-negative-zero" and val == 0:
            val = np.float32(0)
        if self.fault == "f32-wall":
            wall = float(np.float32(wall))
        self.series.setdefault(tag, []).append((step, wall, val))
        self.stats["scalars"] += 1

    def event(self, b):
        wall, step, summary, start = 0.0, 0, None, False
        for num, _, v in _fields(b):
            if num == 1:
                wall = struct.unpack("<d", v)[0]
            elif num == 2:
                step = _signed(v)
            elif num == 3:
                self.version = float(v.decode().split("brain.Event:")[-1])
            elif num == 5:
                summary = [self.value(x) for n, _, x in _fields(v) if n == 1]
            elif num == 7:
                start = any(n == 1 and x == 1 for n, _, x in _fields(v))
        if self.version >= 2:
            if start and self.fault != "ignore-restart":
                self.purge(step, list(self.series))
        elif step < self.recent and summary is not None:
            if self.fault != "ignore-old-restart":
                for tag, *_ in summary:
                    self.purge(step, [tag])
        else:
            self.recent = step
        for tag, simple, tens, plug in summary or ():
            if plug:
                self.plugin.setdefault(tag, plug)
            if simple is not None:
                self.push(tag, step, wall, np.frombuffer(simple, "<f4")[0])
            elif tens is not None:
                kind = self.plugin.get(tag, "")
                arr = _read_tensor(tens) if kind in ("", "scalars") else None
                if arr is None or len(arr) != 1:
                    self.stats["skipped_non_scalar"] += 1
                else:
                    self.push(tag, step, wall, arr[0])

    @staticmethod
    def value(b):
        tag, simple, tens, plug = "", None, None, ""
        for num, _, v in _fields(b):
            if num == 1:
                tag = v.decode()
            elif num == 2:
                simple = v
            elif num == 8:
                tens = v
            elif num == 9:
                for n, _, x in _fields(v):
                    if n == 1:
                        plug = next((y.decode() for m, _, y in _fields(x) if m == 1), "")
        return tag, simple, tens, plug

    def file(self, path):
        with open(path, "rb") as f:
            data = f.read()
        self.stats["bytes"] += len(data)
        at = 0
        while len(data) - at >= 12:
            n, head = struct.unpack_from("<QI", data, at)
            if masked(crc32c(data[at : at + 8])) != head:
                self.stats["corrupt_files"] += 1
                return
            if n > len(data) - at - 16:
                return
            payload = data[at + 12 : at + 12 + n]
            tail = struct.unpack_from("<I", data, at + 12 + n)[0]
            if self.fault != "ignore-crc" and masked(crc32c(payload)) != tail:
                self.stats["corrupt_files"] += self.fault != "hide-corruption"
                return
            try:
                self.event(payload)
            except (ValueError, IndexError, struct.error):
                self.stats["corrupt_files"] += 1
                return
            self.stats["records"] += 1
            at += 16 + n


def standin_load(root, fault):
    stats, runs = dict.fromkeys(STATS, 0), {}
    by_dir = collections.defaultdict(list)
    for f in event_files(root):
        by_dir[os.path.dirname(f)].append(f)
    for d in sorted(by_dir):
        run = StandinRun(stats, fault)
        for f in sorted(by_dir[d]):
            run.file(f)
        runs[os.path.relpath(d, root)] = {t: np.array(p, POINT) for t, p in run.series.items() if p}
    return dict(sorted(runs.items(), key=lambda kv: kv[0].encode())), stats


def standin_render(runs, png, fault, w=960, h=600):
    """One plot per tag, stacked beside a sidebar with a color swatch per run. Crude, but laid out like the app."""
    px = np.full((h, w, 3), 24, np.uint8)
    colors, left, right = palette(), 200, w - 20
    if fault == "paint-hidden" and not runs:
        px[h // 2, left:right] = colors[0]
    for r in range(len(runs)):
        px[20 + r * 16 : 28 + r * 16, 12:20] = colors[r % len(colors)]
    tags = sorted({t for ts in runs.values() for t in ts})
    for k, tag in enumerate(tags):
        top, bottom = 20 + k * (h - 20) // len(tags), (k + 1) * (h - 20) // len(tags)
        curves = []
        for r, ts in enumerate(runs.values()):
            if tag not in ts:
                continue
            vals, out, last = ts[tag]["val"].astype(float), [], 0.0
            if fault == "static-image":
                vals = np.linspace(0, 1, len(vals))
            for i, v in enumerate(vals):  # finite input only: the controls render nothing else
                last = last * 0.6 + 0.4 * v
                out.append(last / (1 - 0.6 ** (i + 1)))
            curves.append((r, np.array(out)))
        lo, hi = min(c.min() for _, c in curves), max(c.max() for _, c in curves)
        pad = (hi - lo) * 0.05 or 1.0
        lo, hi = lo - pad, hi + pad
        for r, c in curves:
            shift = 6 if fault == "misplace-flat" and np.ptp(c) < 1e-6 else 0
            cols = np.arange(right - left)
            y = lambda x: np.interp(x * (len(c) - 1) / len(cols), np.arange(len(c)), c)
            a, b = y(cols), y(cols + 1)
            row = lambda v: bottom - (v - lo) / (hi - lo) * (bottom - top) + shift
            y0, y1 = np.rint(row(np.maximum(a, b)) - 1).astype(int), np.rint(row(np.minimum(a, b)) + 1).astype(int)
            for x in cols:
                px[max(top, y0[x]) : min(bottom, y1[x]) + 1, left + x] = colors[r % len(colors)]
    Image.fromarray(px).save(png)
    return {"px_w": w, "px_h": h}


def standin_main(argv):
    fault, root, mode, *rest = argv
    runs, stats = standin_load(root, fault)
    if mode == "--dump-summary":
        for run, tags in runs.items():
            for tag in sorted(tags, key=str.encode):
                print(json.dumps(summarize(run, tag, tags[tag])))
        print(json.dumps({"stats": stats}))
    else:
        print(json.dumps(standin_render(runs, rest[0], fault)))


def standin(fault="none"):
    return Target(sys.executable, os.path.abspath(__file__), "--standin", fault)


# ---------------------------------------------------------------------- the checks


class Report:
    def __init__(self):
        self.checks = []

    def add(self, name, error):
        self.checks.append({"name": name, "pass": error is None, "detail": error})
        print(f"{'PASS' if error is None else 'FAIL'}  {name}{'' if error is None else ': ' + error}", flush=True)

    @property
    def ok(self):
        return bool(self.checks) and all(c["pass"] for c in self.checks)


def parity_error(target, root, ref, *extra):
    try:
        errors = compare(ref, *target.dump(root, *extra))
    except (RuntimeError, ValueError, subprocess.TimeoutExpired) as e:
        return f"{type(e).__name__}: {e}"
    return f"{len(errors)} differences, first: {errors[0]}" if errors else None


def quick_checks(rep, target, corpus, seed, notes, flags=()):
    """Parity and every negative control, in parallel. `flags` are extra argument lists that must not change parity."""
    import random

    ref, disagreements = reference(corpus)
    notes["quick_series"] = len(ref)
    notes["quick_points"] = sum(s["n"] for s in ref)
    notes["event_accumulator_kept_purged_tensors"] = disagreements
    with cf.ThreadPoolExecutor(4) as pool:
        jobs = [(" ".join(["parity: quick corpus", *f]), pool.submit(parity_error, target, corpus, ref, *f)) for f in ((), *flags)]
        one = os.path.join(corpus, "run_000_pytorch")  # a log directory that is itself a run, named "."
        jobs.append(("parity: a run directory opened directly", pool.submit(parity_error, target, one, reference(one)[0])))
        jobs += [
            (f"control: {n}", pool.submit(run_control, n, target, random.Random(f"{seed}/{n}"), corpus)) for n in CONTROLS
        ]
        for name, job in jobs:
            rep.add(name, job.result())
    try:
        rep.add("control: the parity checker rejects every wrong field", check_mutations(ref, *target.dump(corpus)))
    except (RuntimeError, ValueError) as e:
        rep.add("control: the parity checker rejects every wrong field", str(e))


FAULTS = {
    # stand-in fault: the check that must catch it
    "ignore-crc": "flipped payload byte",
    "hide-corruption": "flipped payload byte",
    "paint-hidden": "hidden runs leave no curve pixels",
    "static-image": "changed data changes the image",
    "misplace-flat": "flat line on its predicted row",
    "zero-small": "parity",
    "lose-negative-zero": "parity",
    "f32-wall": "parity",
    "ignore-restart": "parity",
    "ignore-old-restart": "parity",
}


def self_test(rep, corpus, seed, notes):
    import random

    from grpc._cython import cygrpc
    from tensorboard.compat.tensorflow_stub import pywrap_tensorflow as tb_crc

    blob = random.Random(seed).randbytes(997)
    good = crc32c(b"123456789") == 0xE3069283 and crc32c(blob) == tb_crc.crc32c(blob) and masked(crc32c(blob)) == tb_crc.masked_crc32c(blob)
    rep.add("CRC32C matches its published check value and TensorBoard", None if good else "mismatch")

    with tempfile.TemporaryDirectory(prefix="tensorblood-self-") as tmp:
        gold = os.path.join(tmp, "gold")
        os.makedirs(gold)
        with open(os.path.join(gold, "events.out.tfevents.1.gold"), "wb") as f:
            f.write(GOLDEN)
        ref = reference(gold)[0]
        want = {"run": ".", "tag": "l", "n": 1, "first_step": 0, "last_step": 0, "min_bits": "00000000", "max_bits": "00000000"}
        want["digest"] = f"{crc32c(struct.pack('<qdf', 0, 1000.0, 0.0)):08x}"
        rep.add("golden file from the design document", None if ref == [want] else f"got {ref}")
        rep.add("golden file: stand-in parity", parity_error(standin(), gold, ref))
        bulk = os.path.join(tmp, "bulk")
        os.makedirs(bulk)
        gen.make_bulk(bulk, 4, 200, gen.NOISE["noisy"], seed, 2)
        rep.add("bulk generator, small shape: stand-in parity", parity_error(standin(), bulk, reference(bulk)[0]))

    # The quick corpus must really hold the hard cases, or parity on it would prove little.
    ref = reference(corpus)[0]
    mix = next((s for s in ref if s["tag"] == "special/mixed"), None)
    has = {
        "TensorBoard loads all 5 runs and the hparams sub-run": len({s["run"] for s in ref}) == gen.QUICK_RUNS + 1,
        "all-NaN series": any(s["min_bits"] is None for s in ref),
        "-0.0": any(s["min_bits"] == s["max_bits"] == "80000000" for s in ref),
        "largest float32": mix is not None and mix["max_bits"] == "7f7fffff",
        "negative steps": any(s["first_step"] < 0 for s in ref),
        "values under 1e-5": any(s["tag"] == "train/lr" and s["max_bits"] < "3727c5ac" for s in ref),
        "purged points": any(s["n"] < gen.QUICK_STEPS for s in ref if s["tag"] == "old/m3")
        and all(s["n"] == gen.QUICK_STEPS for s in ref if s["tag"].startswith("restart/")),
        "no histogram or hparams series": not any(s["tag"] == "weights" or s["tag"].startswith("_hparams_") for s in ref),
    }
    absent = [k for k, v in has.items() if not v]
    rep.add("quick corpus covers the hard cases", f"missing: {', '.join(absent)}" if absent else None)

    quick_checks(rep, standin(), corpus, seed, notes)

    def fault_caught(fault, check):
        if check == "parity":
            return parity_error(standin(fault), corpus, ref)
        return run_control(check, standin(fault), random.Random(f"{seed}/{fault}"), corpus)

    with cf.ThreadPoolExecutor(4) as pool:
        jobs = [(f, c, pool.submit(fault_caught, f, c)) for f, c in FAULTS.items()]
        for fault, check, job in jobs:
            why = job.result()
            crashed = why is not None and why.split(":")[0].endswith("Error")
            error = "NOT caught" if why is None else f"the stand-in crashed instead: {why}" if crashed else None
            rep.add(f"broken stand-in '{fault}' is caught by '{check}'", error)
            notes.setdefault("fault_reasons", {})[fault] = why

    try:
        rep.add("network gate catches a program with sockets", None if network_symbols(cygrpc.__file__) else "NOT caught")
    except (OSError, RuntimeError, subprocess.CalledProcessError) as e:
        rep.add("network gate catches a program with sockets", str(e))
    fine = manifest_grants_net("caps: [.Fs, .Net]") and not manifest_grants_net("caps: [.Fs] // no .Net")
    rep.add("network gate reads .Net in a manifest", None if fine else "wrong answer")
    empty = markdown({"benchmarks": [row("cold start", "medium", "ms")], "checks": [], "environment": {}, "notes": {}})
    rep.add("an unmeasured number is printed as null", None if "| null | null |" in empty else empty)


# --------------------------------------------------------------------- benchmarks


def row(metric, corpus, unit):
    return {"metric": metric, "corpus": corpus, "unit": unit, "tensorblood": None, "tensorboard": None}


def stat(samples):
    """Median and range, or None when nothing was measured."""
    if not samples or any(s is None for s in samples):
        return None
    return {"median": statistics.median(samples), "min": min(samples), "max": max(samples), "samples": samples}


def timed(cmd, env=None):
    """(wall seconds, peak RSS bytes, stdout) of a command, measured by /usr/bin/time -l."""
    with tempfile.NamedTemporaryFile("r", prefix="tensorblood-time-") as log:
        t0 = time.perf_counter()
        p = subprocess.run(["/usr/bin/time", "-l", "-o", log.name, *cmd], capture_output=True, text=True, env=env)
        wall = time.perf_counter() - t0
        if p.returncode != 0:
            raise RuntimeError(f"exit {p.returncode}: {' '.join(cmd)}: {p.stderr[-400:]}")
        m = re.search(r"(\d+)\s+maximum resident set size", log.read())
    return wall, int(m.group(1)) if m else None, p.stdout


def tb_load_main(root):
    """Child process: load every run with EventAccumulator, one after another, keeping every point."""
    _quiet_tensorboard()
    from tensorboard.backend.event_processing import event_accumulator

    dirs = sorted({os.path.dirname(f) for f in event_files(root)})
    t0 = time.perf_counter()
    held = [event_accumulator.EventAccumulator(d, size_guidance=KEEP_ALL).Reload() for d in dirs]
    took = time.perf_counter() - t0
    points = sum(len(ea.Scalars(t)) for ea in held for t in ea.Tags()["scalars"])
    print(json.dumps({"points": points, "seconds": took}))


def tensorboard_cold_start(root, series, timeout=600):
    """Seconds from spawning TensorBoard until its HTTP API lists `series` run and tag pairs."""
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    exe = os.path.join(os.path.dirname(sys.executable), "tensorboard")
    cmd = [exe, "--logdir", root, "--host", "127.0.0.1", "--port", str(port)]
    t0 = time.perf_counter()
    p = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)
    try:
        while time.perf_counter() - t0 < timeout:
            if p.poll() is not None:
                raise RuntimeError(f"tensorboard exited with {p.returncode}")
            with contextlib.suppress(OSError, http.client.HTTPException, ValueError):
                c = http.client.HTTPConnection("127.0.0.1", port, timeout=30)
                try:
                    c.request("GET", "/data/plugin/scalars/tags")
                    r = c.getresponse()
                    body = r.read()
                finally:
                    c.close()
                if r.status == 200 and sum(map(len, json.loads(body).values())) == series:
                    return time.perf_counter() - t0
            # Back off as time passes: each poll takes the GIL from TensorBoard's loader. Costs 1% resolution.
            time.sleep(max(0.01, 0.01 * (time.perf_counter() - t0)))
        raise RuntimeError(f"tensorboard did not list {series} series in {timeout} s")
    finally:
        with contextlib.suppress(ProcessLookupError):
            os.killpg(p.pid, signal.SIGTERM)
        p.wait(30)


def venv_bytes():
    """Size of the installed packages, without __pycache__, which depends on what has been run."""
    site = os.path.dirname(os.path.dirname(np.__file__))
    return sum(
        os.lstat(os.path.join(d, f)).st_size for d, _, fs in os.walk(site) if os.path.basename(d) != "__pycache__" for f in fs
    )


def warm(root):
    for f in event_files(root):
        with open(f, "rb") as h:
            while h.read(1 << 22):
                pass


def bench_corpus(rows, rep, target, c, a):
    """Every number for one corpus. `target` is None when there is no binary, and its cells stay null."""
    root, name = c["path"], f"{c['profile']} {c['noise']}"
    if target:
        jobs = max(1, (os.cpu_count() or 2) - 1)
        rep.add(f"parity: {name}", parity_error(target, root, reference(root, check_ui=False, jobs=jobs)[0]))
    warm(root)
    ours, tb = collections.defaultdict(list), collections.defaultdict(list)
    png = os.path.join(a.results, "render.png")

    def run_ours():
        cmd = [*target.cmd, root]
        _, rss, out = timed([*cmd, "--bench"], target.env)
        b = json.loads(out)
        if b["scalars"] != c["points"] or b["corrupt_files"] != 0 or b["crc"] in (False, "skip", "Skip"):
            raise RuntimeError(f"--bench did not load the whole corpus with CRC checks: {b}")
        ours["rate"].append(b["scalars"] / (b["load_us"] / 1e6))
        ours["load_ms"].append(b["load_us"] / 1e3)
        ours["load_rss"].append(rss)
        time.sleep(a.pause)
        t0 = time.perf_counter()
        target.run(root, "--render-png", png)
        ours["cold"].append((time.perf_counter() - t0) * 1e3)
        time.sleep(a.pause)
        _, rss, out = timed([*cmd, "--render-png", png, "--render-frames", str(a.frames), "--sweep"], target.env)
        r = json.loads(out)
        if r["frames"] != a.frames:
            raise RuntimeError(f"rendered {r['frames']} of {a.frames} frames")
        ours["render_rss"].append(rss)
        for q in ("p50", "p95", "p99", "max"):
            ours[q].append(r["frame_us"][q] / 1e3)
        for q in ("raster", "upload", "present"):
            ours[q].append(r["stage_us"][q] / 1e3)

    def run_tb():
        _, rss, out = timed([sys.executable, os.path.abspath(__file__), "--tb-load", root])
        b = json.loads(out)
        if b["points"] != c["points"]:
            raise RuntimeError(f"TensorBoard kept {b['points']} of {c['points']} points")
        tb["rate"].append(b["points"] / b["seconds"])
        tb["load_ms"].append(b["seconds"] * 1e3)
        tb["load_rss"].append(rss)
        time.sleep(a.pause)
        tb["cold"].append(tensorboard_cold_start(root, c["series"]) * 1e3)

    def attempt(who, fn):
        try:
            fn()
            return True
        except (RuntimeError, ValueError, KeyError, OSError, subprocess.TimeoutExpired) as e:
            rep.add(f"benchmark: {who} on {name}", f"{type(e).__name__}: {e}")
            return False

    live = [("TensorBoard", run_tb, tb, a.tb_repeats)] + ([("tensorblood", run_ours, ours, a.repeats)] if target else [])
    for i in range(max(a.repeats, a.tb_repeats)):
        for who, fn, store, repeats in live[:: 1 if i % 2 else -1]:  # alternate the order
            if i >= repeats:
                continue
            time.sleep(a.pause)
            print(f"  {name}: {who}, repeat {i + 1} of {repeats}, load {os.getloadavg()[0]:.1f}", file=sys.stderr, flush=True)
            if not attempt(who, fn):
                store.clear()  # a partial set of samples is not a measurement
                live = [x for x in live if x[0] != who]

    for metric, key, unit in (
        ("ingestion", "rate", "points/s"),
        ("load time", "load_ms", "ms"),
        ("peak memory, load only", "load_rss", "bytes"),
        ("peak memory, load and render", "render_rss", "bytes"),
        ("cold start", "cold", "ms"),
        ("sweep frame time p50", "p50", "ms"),
        ("sweep frame time p95", "p95", "ms"),
        ("sweep frame time p99", "p99", "ms"),
        ("sweep frame time max", "max", "ms"),
        ("sweep stage p50: raster", "raster", "ms"),
        ("sweep stage p50: upload", "upload", "ms"),
        ("sweep stage p50: present", "present", "ms"),
    ):
        rows.append({**row(metric, name, unit), "tensorblood": stat(ours[key]), "tensorboard": stat(tb[key])})


def speed_gate(rows):
    """Section 7 item 10. `pass` is null when a number is missing."""

    def limit(metric, corpus, top):
        r = next((r for r in rows if r["metric"] == metric and r["corpus"] == corpus), None)
        got = r and r["tensorblood"] and r["tensorblood"]["median"]
        return {"metric": metric, "corpus": corpus, "limit": top, "median": got, "pass": None if got is None else got <= top}

    gates = []
    for noise in gen.NOISE:
        gates += [limit("load time", f"stress {noise}", 250), limit("peak memory, load only", f"stress {noise}", 300_000_000)]
    return gates + [limit("sweep frame time p99", "medium noisy", 8.3)]


NOTES = (
    "Files are read once before timing, so every number uses a warm file cache.",
    "TensorBoard runs its Python loader. The macOS arm64 package has no fast Rust loader; on Linux x86_64 it does.",
    "Ingestion uses size_guidance={'scalars': 0, 'tensors': 0}, so TensorBoard keeps every point. Its default keeps a "
    "sample and stores less.",
    "TensorBoard loads runs one after another in one process. tensorblood uses every core.",
    "Cold start for tensorblood is spawn to --render-png exit, with every run loaded. For TensorBoard it is spawn until "
    "the HTTP API lists every run and tag, which can come before every point is loaded. Browser time is excluded.",
    "Frame time is offscreen production time. It says nothing about display refresh.",
    "Install size is the bytes of the TensorBoard packages and their dependencies, without Python itself or __pycache__.",
)


def markdown(res):
    def num(v, unit):
        if v is None:
            return "null"
        if unit == "bytes":
            return f"{v / 1e6:,.2f} MB"
        return f"{v:,.0f} {unit}" if v >= 1000 else f"{v:,.2f} {unit}"

    def cell(s, unit):
        if s is None:
            return "null"
        return num(s["median"], unit) + (f" ({num(s['min'], unit)} to {num(s['max'], unit)})" if len(s["samples"]) > 1 else "")

    out = ["# tensorblood against TensorBoard", "", "Written by `bench/bench_vs_tensorboard.py`. Do not edit.", ""]
    out += [f"- {k}: {v}" for k, v in res["environment"].items()]
    if res["benchmarks"]:
        out += ["", "| Metric | Corpus | tensorblood, median (range) | TensorBoard, median (range) |", "|---|---|---|---|"]
        for r in res["benchmarks"]:
            out.append(f"| {r['metric']} | {r['corpus']} | {cell(r['tensorblood'], r['unit'])} | {cell(r['tensorboard'], r['unit'])} |")
        out += ["", *(f"- {n}" for n in NOTES)]
    if res.get("speed_gate"):
        out += ["", "| Speed gate | Corpus | Limit | Median | Pass |", "|---|---|---|---|---|"]
        for g in res["speed_gate"]:
            unit = "bytes" if "memory" in g["metric"] else "ms"
            word = {None: "null", True: "yes", False: "NO"}[g["pass"]]
            out.append(f"| {g['metric']} | {g['corpus']} | {num(g['limit'], unit)} | {num(g['median'], unit)} | {word} |")
    out += ["", "| Check | Result |", "|---|---|"]
    out += [f"| {c['name']} | {'pass' if c['pass'] else 'FAIL: ' + c['detail'].replace('|', '/')} |" for c in res["checks"]]
    return "\n".join(out) + "\n"


def environment(a, seed, binary):
    def out(*cmd):
        with contextlib.suppress(OSError):
            return subprocess.run(cmd, capture_output=True, text=True).stdout.strip() or None

    import tensorboard

    return {
        "mode": a.mode,
        "seed": seed,
        "repeats": a.repeats if a.mode == "full" else None,
        "TensorBoard repeats": a.tb_repeats if a.mode == "full" else None,
        "frames per sweep": a.frames if a.mode == "full" else None,
        "pause before each timed run, s": a.pause if a.mode == "full" else None,
        "time": time.strftime("%Y-%m-%d %H:%M:%S %z"),
        "cpu": out("sysctl", "-n", "machdep.cpu.brand_string") or platform.processor(),
        "cores": os.cpu_count(),
        "os": platform.platform(),
        "load average at start": round(os.getloadavg()[0], 2),
        "python": platform.python_version(),
        "tensorboard": tensorboard.__version__,
        "commit": out("git", "-C", REPO, "rev-parse", "HEAD"),
        "uncommitted changes": bool(out("git", "-C", REPO, "status", "--porcelain")),
        "binary": binary,
    }


def main():
    if sys.argv[1:2] == ["--standin"]:
        return standin_main(sys.argv[2:])
    if sys.argv[1:2] == ["--tb-load"]:
        return tb_load_main(sys.argv[2])
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    m = p.add_mutually_exclusive_group(required=True)
    for name in ("quick", "full", "self-test"):
        m.add_argument(f"--{name}", dest="mode", action="store_const", const=name)
    corpora = [f"{prof}-{noise}" for prof in gen.BULK for noise in gen.NOISE]
    p.add_argument("--binary", default=os.path.join(REPO, "tensorblood"))
    p.add_argument("--seed", type=int, help="default: random. A given seed reuses and keeps its corpora")
    p.add_argument("--out", default=gen.DEFAULT_OUT, help="where corpora go")
    p.add_argument("--results", default=os.path.join(HERE, "data"))
    p.add_argument("--corpora", nargs="+", choices=corpora, default=corpora, help="for --full")
    p.add_argument("--repeats", type=int, default=5, help="for --full")
    p.add_argument("--tb-repeats", type=int, help="for --full: TensorBoard repeats. Default: --repeats. 0 skips it")
    p.add_argument("--pause", type=float, default=0, help="for --full: idle seconds before each timed run, to cool down")
    p.add_argument("--frames", type=int, default=300, help="for --full: frames per sweep")
    p.add_argument("--keep", action="store_true", help="keep corpora made from a random seed")
    a = p.parse_args()
    if a.tb_repeats is None:
        a.tb_repeats = a.repeats
    if a.repeats < 1 or a.frames < 1 or min(a.tb_repeats, a.pause, a.seed or 0) < 0:
        p.error("--repeats and --frames must be at least 1, and --tb-repeats, --pause, and --seed at least 0")
    seed = gen.secrets.randbelow(2**31) if a.seed is None else a.seed
    binary = os.path.abspath(a.binary) if os.path.isfile(a.binary) else None
    if a.mode == "quick" and not binary:
        p.error(f"no binary at {a.binary}; build it, or run --self-test")
    print(f"seed: {seed}", flush=True)
    os.makedirs(a.results, exist_ok=True)

    rep, notes, rows = Report(), {}, []
    res = {"environment": environment(a, seed, binary), "notes": notes, "benchmarks": rows, "checks": rep.checks}
    made = []

    def corpus(profile, noise="noisy"):
        c = gen.generate(profile, seed, noise, a.out)
        if not c["cached"] and a.seed is None and not a.keep:
            made.append(c["path"])
        return c

    try:
        quick = corpus("quick")["path"]
        if a.mode == "self-test":
            self_test(rep, quick, seed, notes)
        else:
            target = Target(binary) if binary else None
            if target:
                quick_checks(rep, target, quick, seed, notes, flags=(("--workers", "1"), ("--no-crc",)))
                rep.add("no network symbols, and no .Net in the manifests", network_gate(binary))
            else:
                rep.add("tensorblood binary", f"not found at {a.binary}; its numbers are null")
            if a.mode == "full":
                size = row("install size", "none", "bytes")
                size["tensorblood"] = stat([os.path.getsize(binary)]) if binary else None
                size["tensorboard"] = stat([venv_bytes()])
                rows.append(size)
                for name in a.corpora:
                    c = corpus(*name.split("-"))
                    bench_corpus(rows, rep, target, c, a)
                    if c["path"] in made:  # stress corpora are large, so drop each one as soon as it is done
                        made.remove(c["path"])
                        discard(c["path"])
                res["speed_gate"] = speed_gate(rows)
                for g in res["speed_gate"]:
                    if g["pass"] is False:
                        rep.add(f"speed gate: {g['metric']} on {g['corpus']}", f"{g['median']} is over {g['limit']}")
    finally:
        for path in made:
            discard(path)
    res["environment"]["load average at end"] = round(os.getloadavg()[0], 2)
    res["ok"] = rep.ok and all(r["tensorboard"] or r["tensorblood"] for r in rows)
    base = os.path.join(a.results, a.mode)
    with open(base + ".json", "w") as f:
        json.dump(res, f, indent=1)
    with open(base + ".md", "w") as f:
        f.write(markdown(res))
    print(f"{'ALL PASSED' if res['ok'] else 'FAILED'}: {sum(c['pass'] for c in rep.checks)} of {len(rep.checks)} checks")
    print(f"wrote {base}.json and {base}.md")
    return 0 if res["ok"] else 1


def discard(path):
    shutil.rmtree(path, ignore_errors=True)
    with contextlib.suppress(FileNotFoundError):
        os.remove(path + ".json")


if __name__ == "__main__":
    sys.exit(main())
