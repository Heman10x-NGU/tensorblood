#!/usr/bin/env python3
"""Generate tfevents corpora with TensorBoard's own protos and RecordWriter.

    .bench-venv/bin/python bench/gen_tfevents.py --profile quick
    .bench-venv/bin/python bench/gen_tfevents.py --profile medium --noise noisy --seed 7

The seed is random unless --seed is given, and it is always printed. The same seed gives the same bytes.
Each corpus gets a manifest next to it (`<corpus>.json`), outside the log directory.
"""

import argparse
import json
import math
import multiprocessing as mp
import os
import random
import secrets
import shutil
import struct
import sys

import numpy as np
from tensorboard.compat.proto import event_pb2, summary_pb2, tensor_pb2, tensor_shape_pb2, types_pb2
from tensorboard.plugins.hparams import api_pb2 as hp_api, plugin_data_pb2 as hp
from tensorboard.summary.writer.record_writer import RecordWriter

DEFAULT_OUT = "/tmp/tensorblood-corpora"
BULK = {"medium": (100, 10_000), "stress": (200, 25_000)}
NOISE = {"smooth": 0.002, "noisy": 0.15}
QUICK_RUNS, QUICK_STEPS = 5, 500
BULK_TAGS = ("train/loss", "train/acc", "train/lr", "train/grad_norm")
WALL_BASE = 1_798_558_000.0

Event = event_pb2.Event
Summary = summary_pb2.Summary
Value = summary_pb2.Summary.Value
Metadata = summary_pb2.SummaryMetadata


class EventFile:
    """One event file. `version` None leaves out the file_version record."""

    def __init__(self, run_dir, stamp, wall, version="brain.Event:2", suffix="gen"):
        os.makedirs(run_dir, exist_ok=True)
        self.path = os.path.join(run_dir, f"events.out.tfevents.{stamp}.{suffix}")
        self._f = open(self.path, "xb", 1 << 20)
        self._w = RecordWriter(self._f)
        if version is not None:
            self.event(wall_time=wall, file_version=version)

    def event(self, **fields):
        self._w.write(Event(**fields).SerializeToString(deterministic=True))

    def values(self, step, wall, values):
        self.event(wall_time=wall, step=step, summary=Summary(value=values))

    def scalar(self, tag, step, wall, val):
        self.values(step, wall, [Value(tag=tag, simple_value=val)])

    def start(self, step, wall):
        self.event(wall_time=wall, step=step, session_log=event_pb2.SessionLog(status=event_pb2.SessionLog.START))

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self._f.close()


def plugin(name, content=b""):
    return Metadata(plugin_data=Metadata.PluginData(plugin_name=name, content=content))


_DTYPES = {
    "float": (types_pb2.DT_FLOAT, "<f4", "float_val"),
    "double": (types_pb2.DT_DOUBLE, "<f8", "double_val"),
    "int32": (types_pb2.DT_INT32, "<i4", "int_val"),
    "int64": (types_pb2.DT_INT64, "<i8", "int64_val"),
    "half": (types_pb2.DT_HALF, "<f2", "half_val"),
}


def tensor(kind, val, content):
    """A rank-0 TensorProto, holding its value in `tensor_content` or in the typed field."""
    dtype, np_dtype, field = _DTYPES[kind]
    arr = np.array(val, dtype=np_dtype)
    t = tensor_pb2.TensorProto(dtype=dtype, tensor_shape=tensor_shape_pb2.TensorShapeProto())
    if content:
        t.tensor_content = arr.tobytes()
    else:
        getattr(t, field).append(int(arr.view("<u2")) if kind == "half" else arr.item())
    return t


class Clock:
    """Wall times like time.time(): irregular, increasing, exact multiples of 2^-22 s near the present."""

    def __init__(self, rng, start):
        self.rng, self.t = rng, start

    def __call__(self):
        self.t += self.rng.uniform(1e-5, 4e-3)
        return self.t


def curve(rng):
    """A random decaying curve, as a function of (progress in 0..1, noise)."""
    k, a, b, s = rng.uniform(2, 6), rng.uniform(1, 4), rng.uniform(0.05, 0.4), rng.uniform(0.01, 0.2)
    return lambda t: a * math.exp(-k * t) + b + s * rng.gauss(0, 1)


# ---------------------------------------------------------------- quick corpus


def _pytorch_run(root, rng, steps, wall):
    """Version 1 scalars, one event each as in SummaryWriter.add_scalar, plus an add_hparams sub-run."""
    d = os.path.join(root, "run_000_pytorch")
    clock, every = Clock(rng, wall), rng.choice([1, 5, 10, 50])
    fs = [curve(rng) for _ in range(3)]
    lr = 10 ** rng.uniform(-7, -5)  # small enough that a loose tolerance would accept 0
    with EventFile(d, int(wall), wall) as f:
        for i in range(steps):
            t = i / steps
            vals = [fn(t) for fn in fs] + [lr * (1 - t)]
            for tag, v in zip(BULK_TAGS[:2] + ("train/grad_norm", "train/lr"), vals):
                f.scalar(tag, i * every, clock(), v)
    sub = os.path.join(d, str(clock()))
    info = hp.SessionStartInfo()
    info.hparams["lr"].number_value = lr
    info.hparams["optimizer"].string_value = rng.choice(["adam", "sgd", "lion"])
    info.hparams["amp"].bool_value = rng.random() < 0.5
    exp = hp_api.Experiment(
        hparam_infos=[hp_api.HParamInfo(name=n) for n in ("lr", "optimizer", "amp")],
        metric_infos=[hp_api.MetricInfo(name=hp_api.MetricName(tag="hparam/loss"))],
    )
    records = (
        ("_hparams_/experiment", hp.HParamsPluginData(experiment=exp, version=0)),
        ("_hparams_/session_start_info", hp.HParamsPluginData(session_start_info=info, version=0)),
        ("_hparams_/session_end_info", hp.HParamsPluginData(session_end_info=hp.SessionEndInfo(status=hp_api.STATUS_SUCCESS), version=0)),
    )
    with EventFile(sub, int(wall) + 1, clock()) as f:
        for tag, data in records:
            content = data.SerializeToString(deterministic=True)
            f.values(0, clock(), [Value(tag=tag, metadata=plugin("hparams", content))])
        f.scalar("hparam/loss", 0, clock(), rng.random())


def _tensor_run(root, rng, steps, wall):
    """Version 2 tensor scalars in every accepted dtype. Metadata comes only with a tag's first value."""
    clock = Clock(rng, wall)
    f1, f2 = curve(rng), curve(rng)
    big = rng.randrange(2**40, 2**53)
    series = (
        ("epoch/loss", "float", f1),
        ("epoch/f64", "double", lambda t: f2(t) * 1e-7),
        ("epoch/tokens", "int64", lambda t: int(big * (t + 0.01)) | 1),
        ("epoch/half", "half", f2),
        ("epoch/count_i32", "int32", lambda t: rng.randrange(-(2**31), 2**31)),
        ('odd/"quoted" \\ précision', "float", f1),
        ("no_metadata", "float", f1),
    )
    with EventFile(os.path.join(root, "run_001_tensor"), int(wall), wall) as f:
        for i in range(steps):
            for tag, kind, fn in series:
                md = plugin("scalars") if i == 0 and tag != "no_metadata" else None
                f.values(i, clock(), [Value(tag=tag, metadata=md, tensor=tensor(kind, fn(i / steps), rng.random() < 0.5))])
            if i % 50 == 0:  # must be skipped and counted, never charted
                hist = tensor_pb2.TensorProto(
                    dtype=types_pb2.DT_DOUBLE,
                    tensor_shape=tensor_shape_pb2.TensorShapeProto(
                        dim=[tensor_shape_pb2.TensorShapeProto.Dim(size=n) for n in (2, 3)]
                    ),
                    tensor_content=np.arange(6, dtype="<f8").tobytes(),
                )
                f.values(i, clock(), [Value(tag="weights", metadata=plugin("histograms") if i == 0 else None, tensor=hist)])


def _special_run(root, rng, steps, wall):
    """NaN payloads, infinities, -0.0, denormals, wall times off the 2^-22 grid, and irregular steps.

    Version 2 without START keeps out-of-order steps. No series has both 0.0 and -0.0 as an extreme,
    because the contract does not say which one min_bits would hold.
    """
    clock = Clock(rng, wall)
    bits = lambda b: struct.unpack("<f", struct.pack("<I", b))[0]
    specials = [math.nan, bits(0xFFC00001), math.inf, -math.inf, -0.0, bits(1), bits(0x80000001), bits(0x7F7FFFFF)]
    fn, step = curve(rng), -rng.randrange(1, 1000)
    with EventFile(os.path.join(root, "run_002_special"), int(wall), wall) as f:
        for i in range(steps):
            mixed = specials[i] if i < len(specials) else rng.choice(specials) if rng.random() < 0.1 else rng.gauss(0, 1)
            coarse = 1000.0 + i * 0.1  # not a multiple of 2^-22: exercises the raw f64 wall column
            f.scalar("special/mixed", step, clock(), mixed)
            f.scalar("special/all_nan", step, clock(), math.nan)
            f.scalar("special/neg_zero", step, clock(), -0.0)
            f.scalar("special/irregular", step, coarse, fn(i / steps))
            r = rng.random()
            step += rng.randrange(2**33) if r < 0.02 else -rng.randrange(1, 50) if r < 0.1 else 0 if r < 0.15 else rng.randrange(1, 40)


def _restart_run(root, rng, steps, wall):
    """Version 2 restart: a second file opens with SessionLog.START and purges every tag from that step on."""
    d = os.path.join(root, "run_003_restart")
    clock = Clock(rng, wall)
    fns = [curve(rng) for _ in range(4)]
    crash = rng.randrange(steps // 2, steps * 3 // 4)
    resume = crash - rng.randrange(20, 100)

    def write(f, lo, hi, first):
        for i in range(lo, hi):
            for n, fn in enumerate(fns):
                if n < 3:
                    f.scalar(f"restart/v1_{n}", i, clock(), fn(i / steps))
                else:
                    md = plugin("scalars") if first and i == lo else None
                    f.values(i, clock(), [Value(tag="restart/v2", metadata=md, tensor=tensor("float", fn(i / steps), True))])

    with EventFile(d, int(wall), wall) as f:
        f.start(0, clock())
        write(f, 0, crash, True)
    with EventFile(d, int(wall) + 60, clock()) as f:
        f.start(resume, clock())
        write(f, resume, steps, False)


def _version1_run(root, rng, steps, wall):
    """Version 1 restart: no START record, so an out-of-order step purges only the tags in that event."""
    clock = Clock(rng, wall)
    fns = [curve(rng) for _ in range(4)]
    crash = rng.randrange(steps // 2, steps * 3 // 4)
    resume = crash - rng.randrange(20, 100)
    order = list(range(crash)) + list(range(resume, steps))
    with EventFile(os.path.join(root, "run_004_version1"), int(wall), wall, version="brain.Event:1") as f:
        for n, i in enumerate(order):
            vals = [Value(tag=f"old/m{k}", simple_value=fns[k](i / steps)) for k in range(4)]
            f.values(i, clock(), vals[:2])  # two tags in one event
            f.values(i, clock(), vals[2:3])
            if n < crash:  # this tag stops at the crash, so nothing purges it
                f.values(i, clock(), vals[3:])


def make_quick(root, seed):
    rng = random.Random(seed)
    makers = (_pytorch_run, _tensor_run, _special_run, _restart_run, _version1_run)
    assert len(makers) == QUICK_RUNS
    for n, make in enumerate(makers):
        make(root, random.Random(rng.getrandbits(64)), QUICK_STEPS, WALL_BASE + n * 1000 + rng.random())


# ----------------------------------------------------------------- bulk corpora


def _bulk_run(job):
    root, r, steps, noise, seed = job
    rng = random.Random(f"{seed}/{r}")
    g = np.random.default_rng([seed, r])
    n = g.standard_normal((steps, 3)).tolist()
    wall = WALL_BASE + r * 100 + rng.random()
    walls = (wall + np.cumsum(g.uniform(1e-5, 4e-3, steps * 4))).tolist()
    lr0, k = 10 ** rng.uniform(-4, -2), rng.uniform(2, 6)
    with EventFile(os.path.join(root, f"run_{r:03d}"), int(wall), wall) as f:
        at = 0
        for i in range(steps):
            t = i / steps
            b, (n0, n1, n2) = math.exp(-k * t), n[i]
            vals = (2.5 * b + 0.1 + noise * n0, 1 - 0.9 * b + noise * 0.3 * n1, lr0 * (1 - t), 1 + abs(noise * 3 * n2))
            for tag, v in zip(BULK_TAGS, vals):
                f.scalar(tag, i * 10, walls[at], v)
                at += 1


def make_bulk(root, runs, steps, noise, seed, jobs):
    work = [(root, r, steps, noise, seed) for r in range(runs)]
    with mp.get_context("spawn").Pool(min(jobs, runs)) as pool:
        for _ in pool.imap_unordered(_bulk_run, work):
            pass


# ------------------------------------------------------------------ entry point


def generate(profile, seed=None, noise="noisy", out=DEFAULT_OUT, jobs=None):
    """Return the manifest of a corpus, writing it first unless the same seed is already cached."""
    seed = secrets.randbelow(2**31) if seed is None else seed
    print(f"seed: {seed} (profile {profile})", file=sys.stderr, flush=True)
    name = f"quick-s{seed}" if profile == "quick" else f"{profile}-{noise}-s{seed}"
    path = os.path.join(os.path.abspath(out), name)
    side = path + ".json"
    if os.path.exists(side) and os.path.isdir(path):
        with open(side) as f:
            return {**json.load(f), "cached": True}
    tmp = f"{path}.partial-{os.getpid()}"
    os.makedirs(tmp)
    try:
        if profile == "quick":
            make_quick(tmp, seed)
            shape = {}
        else:
            runs, steps = BULK[profile]
            make_bulk(tmp, runs, steps, NOISE[noise], seed, jobs or max(1, (os.cpu_count() or 2) - 1))
            shape = {"noise": noise, "runs": runs, "steps": steps, "series": runs * len(BULK_TAGS), "points": runs * steps * len(BULK_TAGS)}
        files = [os.path.join(d, f) for d, _, fs in os.walk(tmp) for f in fs]
        info = {"path": path, "profile": profile, "seed": seed, **shape, "files": len(files), "bytes": sum(map(os.path.getsize, files))}
        if os.path.isdir(path):  # an earlier attempt that died before writing its manifest
            shutil.rmtree(path)
        os.rename(tmp, path)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    with open(side, "w") as f:
        json.dump(info, f, indent=1)
    return {**info, "cached": False}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--profile", choices=["quick", *BULK], default="quick")
    p.add_argument("--noise", choices=list(NOISE), default="noisy", help="medium and stress only")
    p.add_argument("--seed", type=int, help="default: random, and printed")
    p.add_argument("--out", default=DEFAULT_OUT)
    p.add_argument("--jobs", type=int, help="writer processes for medium and stress")
    a = p.parse_args()
    if a.seed is not None and a.seed < 0:
        p.error("--seed must be 0 or more")
    print(json.dumps(generate(a.profile, a.seed, a.noise, a.out, a.jobs), indent=1))


if __name__ == "__main__":
    main()
