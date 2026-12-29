# Review #3: final audit and benchmarks

**Reviewer:** Opus 5.6 High. **Date:** 2026-12-29 IST. **Scope:** commit `b517403` on `build/mvp`, plus the uncommitted fixes listed below.

**Verdict:** the code is honest, and it matches TensorBoard bit for bit on every corpus tested. Loading, memory, and idle use pass their gates. The frame-time gate passed in the official run (p99 of 7.96 ms against 8.3 ms), but **that pass is fragile**: across all 15 runs of the same 120-frame test on the final build, the median p99 was 8.46 ms and 6 of 15 runs were under the limit. The slow frames happen at startup. Over 1,500 frames, p99 was 6.5 to 6.8 ms in 3 of 3 runs.

p50 is the typical frame. p99 is the frame time that 99% of frames stay under.

---

## 1. Audit

| Check | Result |
|---|---|
| Stubs, TODOs, fake returns, skipped tests | None found |
| Seeds, corpus names, or expected outputs in product code | None found |
| Copies of large objects (`App`, `RunStore`, `RunData`, `Series`, file buffers) | None. Only short strings, tag names, hyperparameter values, and directory lists are cloned |
| `.Net` in a manifest | None |
| `nm -u` network gate | Prints nothing, out of 391 undefined symbols. The benchmark's self-test proves that the gate catches a program that has sockets |
| Linked libraries (`otool -L`) | Apple system frameworks only, without CFNetwork |
| `blood test --release`, whole workspace | picked=171 passed=171 failed=0 skipped=0 refused=0 |
| Benchmark `--self-test` | 26 of 26 |
| `--quick`, fresh seed 892065355 | 11 of 11 |
| `--full`, fresh seed 393019387 | 14 of 14, including bit-exact parity on 4 million smooth, 4 million noisy, and 20 million noisy points |
| 400 damaged event files with valid checksums | 0 crashes |
| JSONL, CSV, and `trainer_state.json` against Python's parsers | 9 series, 0 differences |

The last two rows come from one-off scripts that are not in the repository. They ran on the `b517403` build. The loading code has not changed since.

## 2. What was fixed

1. **Hidden backgrounds cost GPU time.** The page, the chart grid, and each card painted full-size backgrounds that the charts then covered. The UI library runs its full shader on every covered pixel. `app/view.blood` now paints only the visible strips. Before the label fixes below, 7 command-line renders were pixel-identical. So were 12 comparisons of screens the command line cannot reach: hyperparameters, an expanded chart, the last scrolled row, hover, the zoom box, and wall time with a log scale.
2. **Narrow charts could show a single x label, "0".** They now get at least two, and labels that would overlap are left out.
3. **The header showed "0.0 MS" before any frame was measured.** It now stays empty until there is a number.
4. **Two tests were added** in `app/state_tests.blood`: the OPEN button opens and closes a chart, and the narrowest default chart has more than one x label.
5. **The benchmark script gained** `--tb-repeats`, `--pause`, per-stage rows, and the load average at the end. No check, limit, or metric was relaxed. The default options measure what they measured before.

An attempt to speed up the curve code gained about 1.5%, so it was reverted.

## 3. Benchmark table

Every number in this table was written by this command, on a fanless MacBook Air M4 with 10 cores and 16 GB, macOS 27.3.1:

```sh
.bench-venv/bin/python bench/bench_vs_tensorboard.py --full --binary ./tensorblood \
  --corpora medium-smooth medium-noisy stress-noisy --repeats 5 --tb-repeats 2 --pause 8 --frames 120
```

Cells hold the median and the range. tensorblood ran 5 times and TensorBoard 2.22.0 ran 2 times. `null` means not measured.

| Metric | Corpus | tensorblood | TensorBoard |
|---|---|---|---|
| Install size | none | 3.11 MB | 92.99 MB |
| Ingestion, points/s | 4M smooth | 121,135,035 (106,216,310 to 126,079,556) | 119,716 (119,011 to 120,422) |
| Ingestion, points/s | 4M noisy | 120,940,920 (116,026,106 to 122,590,334) | 120,118 (120,085 to 120,150) |
| Ingestion, points/s | 20M noisy | 153,158,120 (151,847,606 to 154,160,404) | 110,267 (107,033 to 113,502) |
| Load time | 4M smooth | 33.02 ms (31.73 to 37.66) | 33,414 ms (33,217 to 33,610) |
| Load time | 4M noisy | 33.07 ms (32.63 to 34.48) | 33,301 ms (33,292 to 33,310) |
| Load time | 20M noisy | 130.58 ms (129.74 to 131.71) | 181,533 ms (176,209 to 186,858) |
| Cold start | 4M smooth | 155.13 ms (154.46 to 157.08) | 85,006 ms (84,860 to 85,152) |
| Cold start | 4M noisy | 149.15 ms (145.91 to 151.73) | 86,792 ms (85,364 to 88,220) |
| Cold start | 20M noisy | 261.05 ms (259.43 to 267.84) | 457,920 ms (457,359 to 458,481) |
| Peak memory, load only | 4M smooth | 82.05 MB (81.08 to 84.23) | 861.74 MB (861.72 to 861.77) |
| Peak memory, load only | 4M noisy | 83.54 MB (80.23 to 83.95) | 861.81 MB (861.80 to 861.81) |
| Peak memory, load only | 20M noisy | 249.64 MB (248.48 to 251.04) | 3,941.54 MB (3,844.00 to 4,039.08) |
| Peak memory, load and render | 4M smooth | 219.64 MB (219.05 to 219.92) | null |
| Peak memory, load and render | 4M noisy | 218.66 MB (217.61 to 222.15) | null |
| Peak memory, load and render | 20M noisy | 481.25 MB (480.51 to 483.69) | null |

Panning sweep, 120 frames at 2880x1800, 4 charts, offscreen. All times are in ms:

| Corpus | p50 | p95 | p99 | max | raster p50 | upload p50 | present p50 |
|---|---|---|---|---|---|---|---|
| 4M smooth, 100 runs | 5.82 (5.78 to 5.90) | 7.17 (6.90 to 7.45) | 9.26 (7.59 to 11.01) | 24.27 (21.89 to 27.20) | 2.52 | 1.28 | 1.98 |
| 4M noisy, 100 runs | 5.44 (5.37 to 5.67) | 6.64 (6.46 to 6.97) | 7.96 (7.87 to 8.57) | 26.21 (23.38 to 27.96) | 2.12 | 1.32 | 1.92 |
| 20M noisy, 200 runs | 8.02 (8.02 to 8.14) | 9.73 (9.64 to 9.93) | 11.74 (10.62 to 13.90) | 29.62 (28.32 to 29.80) | 4.31 | 1.30 | 2.38 |

### Speed gate, design section 7

| Gate | Limit | Measured | Result |
|---|---|---|---|
| Load time, 20M noisy | 250 ms | 130.58 ms | pass |
| Peak memory after loading, 20M noisy | 300 MB | 249.64 MB | pass |
| Sweep p99, 4M noisy | 8.3 ms | 7.96 ms | pass in this run, fragile (section 4) |
| Load time and memory, 20M smooth | 250 ms, 300 MB | null | not measured |

### How to read these numbers

- On arm64 macOS, TensorBoard runs its Python loader. On Linux x86_64 it can use a much faster Rust loader, so the ingestion ratio applies to this Mac only.
- `size_guidance={'scalars': 0, 'tensors': 0}` makes TensorBoard keep every point in the ingestion and memory rows. By default it keeps a sample and stores less.
- TensorBoard loads runs one after another. tensorblood uses all 10 cores. With `--workers 1`, tensorblood loaded a 4 million point noisy corpus (seed 41) in 154.4 ms (median of 5), about 25.9 million points/s.
- Cold start for tensorblood is process start to a saved PNG with every run loaded. For TensorBoard it is process start until its HTTP API lists every run and tag. Browser time is excluded.
- Every file was already in the file cache.
- Frame times are offscreen production times. They say nothing about display refresh, so they do not support a "120 FPS" claim.
- Design section 7 asks for at least 5 runs per number. TensorBoard had 2, to keep the benchmark under an hour. Its two samples differ by about 6% at most.
- The machine was quiet but not idle: an animated wallpaper kept the GPU slightly busy. The load average was 2.2 at the start and 2.5 at the end.

## 4. Why the frame gate is fragile

No stage misses the budget. On 4 million noisy points, raster, upload, and present together take about 5.4 ms.

In a 120-frame sweep, p99 is the second-slowest frame. The slowest is the first, at about 22 to 28 ms, because it smooths every curve and creates every texture and glyph. One more slow frame therefore decides the result. Per-frame traces show the other slow frames mostly in the first 24, with the extra time spent waiting for the GPU. The likely cause is the GPU raising its clock speed from idle, but the clock was not measured.

| Sweep on 4M noisy, final build | Runs | p99, median (range) | Runs under 8.3 ms |
|---|---|---|---|
| 120 frames, official run | 5 | 7.96 ms (7.87 to 8.57) | 3 of 5 |
| 120 frames, all sessions | 15 | 8.46 ms (6.96 to 11.22) | 6 of 15 |
| 300 frames | 4 | 8.21 ms (7.02 to 8.91) | 2 of 4 |
| 1,500 frames | 3 | 6.61 ms (6.48 to 6.76) | 3 of 3 |

The GPU fix does not explain the pass. In 6 alternating runs of each build, it lowered p50 from 6.63 to 5.34 ms and present from 3.10 to 1.91 ms. p99 stayed the same within noise, 9.43 ms before and 9.34 ms after.

The gate and its 120-frame sweep were left as they are. Warm-up frames are still counted.

At 20 million points, p99 is 11.74 ms. That case misses 8.3 ms, and the design does not gate it.

## 5. Binary

| File | Bytes |
|---|---|
| `tensorblood`, `--opt 3 --lto thin` | 3,108,872 |
| The same after `strip -x` | 3,108,904 |

The build is already stripped. `strip -x` adds 32 bytes when it signs the file again. The stripped copy runs and draws an identical image, so ship the plain build. The design's 1.50 MB figure was for a probe with only the chart pipeline.

## 6. Idle check

The window stayed open on a static directory (100 runs, 4 million points) for 60 s, sampled every 5 s.

| Measure | Start | End |
|---|---|---|
| Resident memory | 204,320 KB | 204,048 KB |
| Heap allocations | 54,614 | 54,558 |
| CPU time used | 0.54 s | 1.00 s |

Memory did not grow, and idle CPU was about 0.8% of one core.

## 7. Preview image

`docs/preview.png` is 2880x1800 and shows the generated 4 million point smooth corpus. It was inspected by eye. To make it again:

```sh
.bench-venv/bin/python bench/gen_tfevents.py --profile medium --noise smooth --seed 7
./tensorblood /tmp/tensorblood-corpora/medium-smooth-s7 --render-png docs/preview.png --render-frames 3
```

## 8. What was not tested

- On-screen frame pacing, dropped frames, and input delay. Every frame time is offscreen.
- The 20 million point smooth corpus.
- A cold file cache, a network drive, or an external disk.
- TensorBoard on Linux, or with its Rust loader.
- Any Mac other than this one, and any macOS version other than 27.3.1.
- Memory during hours of live tailing while files grow. Tailing has unit tests, and the 60 s check used files that did not change.
- Real mouse and keyboard input in the window. Hover, zoom, and clicks were tested through the app's state and offscreen renders.
- Logs from real training jobs. Every corpus was generated, mostly with TensorBoard's own writer.
- Signing and notarizing the binary for download.
