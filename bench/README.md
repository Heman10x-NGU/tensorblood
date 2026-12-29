# Benchmark and parity suite

This folder checks `tensorblood` against TensorBoard bit for bit, and produces every number the project may publish. This file holds no results on purpose. Read them in the files the scripts write.

## Set up

Run every command from the repository root.

```sh
uv venv --python 3.12 .bench-venv
uv pip install --python .bench-venv/bin/python tensorboard==2.22.0
~/.blood/toolchains/v0.0.25/blood build tensorblood.main --opt 3 --lto thin -o tensorblood
```

Install only TensorBoard in `.bench-venv`, because the install size is measured from it.

## Run

```sh
.bench-venv/bin/python bench/bench_vs_tensorboard.py --self-test   # no Blood binary needed
.bench-venv/bin/python bench/bench_vs_tensorboard.py --quick       # parity, negative controls, network gate
.bench-venv/bin/python bench/bench_vs_tensorboard.py --full        # --quick, then the benchmark table
```

Each run writes `bench/data/<mode>.json` and `bench/data/<mode>.md`. A number that was not measured is `null`. The exit code is 0 when everything passed, 1 when a check failed or a number is missing, and 2 for bad arguments.

`--full` takes long, because TensorBoard loads the largest corpora many times. To measure one corpus, name it:

```sh
.bench-venv/bin/python bench/bench_vs_tensorboard.py --full --corpora medium-noisy
```

To save time, run TensorBoard fewer times with `--tb-repeats 2`, or skip it with `--tb-repeats 0`. Its cells are then `null`. On a computer without a fan, `--pause 10` rests before each timed run, because heat slows both programs. `--frames` sets the length of the panning sweep.

Run `--full` alone on an idle machine. The report records the load average at the start and at the end, so a busy machine is visible in the results.

## Corpora

`gen_tfevents.py` writes event files with TensorBoard's own `RecordWriter`:

```sh
.bench-venv/bin/python bench/gen_tfevents.py --profile quick
.bench-venv/bin/python bench/gen_tfevents.py --profile medium --noise smooth
.bench-venv/bin/python bench/gen_tfevents.py --profile stress --noise noisy --seed 7
```

The seed is random by default and always printed, so no expected value can be written into the product. The same seed gives the same bytes. To repeat a run, pass its printed seed with `--seed`. Corpora go to `/tmp/tensorblood-corpora`, or to `--out`.

The benchmark deletes corpora it made from a random seed. It keeps them when you pass `--seed` or `--keep`.

## What the parity check compares

The reference is TensorBoard's `EventAccumulator` with `size_guidance={'scalars': 0, 'tensors': 0}`, which keeps every point. The script builds the digest from section 5.1 of the design document and compares every field of every series with `tensorblood --dump-summary`. There is no tolerance.

`EventAccumulator` does not purge version 2 tensor points after a restart. The accumulator behind TensorBoard's own UI does, and so does the design. For tensor series in the quick corpus the script reads both, uses the UI's answer, and lists each disagreement in the JSON under `event_accumulator_kept_purged_tensors`.

## Negative controls

A check that cannot fail proves nothing, so `--quick` also requires these:

- A flipped payload byte changes a digest and sets `corrupt_files` to 1.
- A one-bit change to a value, with a valid checksum, changes that run's digest only.
- With no runs to show, no curve-colored pixel remains.
- Changed data changes the image, and unchanged data does not.
- A flat line lands within 2 pixels of its predicted row.
- The parity checker rejects a summary with any single field, series, or counter changed.

`--self-test` runs the same checks on a pure-Python stand-in for the binary. It then breaks the stand-in on purpose, one fault at a time, and requires the matching check to catch it.

## Limits

- The command line has no switch that hides runs. The hidden-runs control renames the event files so that no run is found. The checkbox in the window needs its own test.
- Parsed hyperparameters are not part of `--dump-summary`, so parity does not cover them.
- Series with no points are ignored on both sides, because the contract does not say whether to list them.
- Peak memory needs macOS, because it comes from `/usr/bin/time -l`.
