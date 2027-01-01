<div align="center">

# tensorblood

**Native macOS AI training log viewer written in [Blood `0.0.25`](https://github.com/anomalyco/blood)**

**3.11 MB** single binary · **20M points in 0.26 s** on Apple M4 (**1,754× faster** than TensorBoard) · **153M pts/s** across 10 cores · **250 MB** load RAM · Zero Python, zero browser, zero `.Net`

<p>
  <a href="https://github.com/Heman10x-NGU/tensorblood/stargazers"><img src="https://img.shields.io/github/stars/Heman10x-NGU/tensorblood?style=flat-square&color=E81728" alt="GitHub stars"></a>
  <img src="https://img.shields.io/badge/Blood-0.0.25-E81728?style=flat-square" alt="Blood 0.0.25">
  <img src="https://img.shields.io/badge/Apple_Silicon-macOS-111111?style=flat-square" alt="Apple Silicon macOS">
  <img src="https://img.shields.io/badge/binary-3.11_MB-E81728?style=flat-square" alt="3.11 MB binary">
  <img src="https://img.shields.io/badge/20M_points-0.26_s_(M4)-E81728?style=flat-square" alt="20M points in 0.26 s on M4">
  <img src="https://img.shields.io/badge/ingest-153M_pts%2Fs-E81728?style=flat-square" alt="153M points per second">
  <img src="https://img.shields.io/badge/network-zero_.Net_cap-111111?style=flat-square" alt="Zero network capability">
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-blue?style=flat-square" alt="MIT License"></a>
</p>

<p>
  <a href="#quick-start"><b>Quick Start</b></a> ·
  <a href="#benchmarks"><b>Benchmarks</b></a> ·
  <a href="#how-it-works"><b>How It Works</b></a> ·
  <a href="#accuracy--zero-network"><b>Accuracy &amp; Privacy</b></a> ·
  <a href="#what-it-reads"><b>Formats</b></a> ·
  <a href="#controls"><b>Controls</b></a> ·
  <a href="#blood-stack"><b>Blood Stack</b></a>
</p>

<p>
  <b>Star the repo if you found it useful ⭐</b><br>
  PRs welcome for <b>Linux / Windows builds</b>, <b>binary <code>.wandb</code> files</b>, <b>histograms &amp; images</b>, and <b>real training log benchmarks</b>.
</p>

<p>
  <img src="assets/launch_preview.gif" alt="tensorblood launch video preview" width="720">
</p>

</div>

---

`tensorblood` is a small native macOS app that opens a folder of AI training logs (`*tfevents*`, `*.jsonl`, `trainer_state.json`, `*.csv`) and renders interactive loss and metric curves directly on disk. It needs no Python, no local web server, and no browser, and its binary contains no network code.

<p align="center">
  <img src="docs/preview.png" alt="100 generated runs with 4 million points in 4 charts" width="760"><br>
  <em>100 generated runs, 4 million points, 4 charts (2880×1800).</em>
</p>

---

## Quick start

Requires an Apple Silicon Mac and Blood `0.0.25`.

```sh
git clone https://github.com/Heman10x-NGU/tensorblood && cd tensorblood
blood build tensorblood.main --opt 3 --lto thin -o tensorblood
./tensorblood path/to/logs
```

### CLI options

| Command | What it does |
|---|---|
| `tensorblood DIR` | Opens the window and live-tails new data. Add `--size WxH` to set window size |
| `tensorblood DIR --render-png OUT.png` | Saves the charts as a PNG without opening a window |
| `tensorblood DIR --bench` | Prints load time, ingestion speed, and peak memory as JSON |
| `tensorblood DIR --dump-summary` | Prints a checksum for every scalar series |

`--workers N` limits the number of CPU workers. `--no-crc` skips `tfevents` CRC32C checksum verification.

---

## Benchmarks

Measured on a fanless **MacBook Air M4 (10 cores, 16 GB, macOS 27.3.1)** against **TensorBoard 2.22.0** on generated noisy corpora: **100 runs with 4 million points** and **200 runs with 20 million points**. Numbers are medians of 5 runs for `tensorblood` and 2 runs for TensorBoard. Full tables, ranges, and methodology live in [Review #3 (`docs/REVIEWS/03_OPUS_5_6_HIGH_FINAL_AUDIT_AND_BENCHMARKS.md`)](docs/REVIEWS/03_OPUS_5_6_HIGH_FINAL_AUDIT_AND_BENCHMARKS.md).

| Metric | **tensorblood** | TensorBoard 2.22 | Ratio |
|---|---:|---:|---:|
| **Install size** | **3.11 MB** | 92.99 MB (+ Python) | **30× smaller** |
| **Start to charts ready, 4M points** | **0.15 s** | 86.8 s | **579× faster** |
| **Start to charts ready, 20M points** | **0.26 s** | 457.9 s (7.6 min) | **1,754× faster** |
| **Load time, 4M points** | **33 ms** (`121M pts/s`) | 33.3 s (`120K pts/s`) | **1,007× faster** |
| **Load time, 20M points** | **131 ms** (`153M pts/s`) | 181.5 s (`110K pts/s`) | **1,386× faster** |
| **Peak memory after loading, 4M points** | **84 MB** | 862 MB | **10.3× less** |
| **Peak memory after loading, 20M points** | **250 MB** | 3,942 MB (`3.94 GB`) | **15.8× less** |
| **Peak memory, loading + rendering, 20M points** | **481 MB** | not measured | |

### Drawing speed (offscreen)

Panning 4 charts at `2880×1800` with **4 million noisy points** takes **5.44 ms** for a typical frame (p50). The slowest 1% of frames (p99) took **7.96 ms** in the official 120-frame run (`7.0 to 11.2 ms` across 15 short runs because startup frames warm up textures and GPU clocks; `6.5 to 6.8 ms` over 1,500 frames). With **20 million noisy points**, a typical frame takes **8.02 ms** and p99 takes **11.74 ms**.

These are offscreen frame production times; on-screen smoothness has not been measured (so this README makes no "120 FPS" claim).

### Honest benchmark caveats

- **TensorBoard is on its slow path here.** On Apple Silicon macOS, TensorBoard falls back to its single-threaded Python loader. On Linux `x86_64` it can use a much faster Rust loader, which was not tested.
- **Two TensorBoard settings were used.** For load time and peak memory, TensorBoard was set to `size_guidance=0` so both tools kept every point (by default TensorBoard keeps a sample). Startup times ran TensorBoard with its default settings (`tensorboard --logdir DIR`).
- **Core count.** `tensorblood` uses all 10 cores by default. With `--workers 1`, it still loads 4 million noisy points in **154 ms** (`25.9M pts/s`) vs TensorBoard's `33.3 s`.
- **Two finish lines.** "Charts ready" means all runs loaded and a chart image saved for `tensorblood`. For TensorBoard it means its HTTP API lists every run, before any browser draw time.
- **Warm file cache & generated logs.** Every corpus was already in the OS file cache and generated with TensorBoard's own writer. Real training logs and cold disk reads were not benchmarked.

---

## How it works

1. **10-core parallel byte scanner:** Runs are split across worker threads (largest first), reading `1 MiB` chunks and verifying every `tfevents` CRC32C checksum as it scans without building temporary protobuf objects. Finished runs move straight into the store.
2. **Packed point storage (~8 bytes/point vs 20 bytes plain):**

| Field | Plain | Packed | How |
|---|---:|---:|---|
| Step | 8 bytes | ~0 bytes | Regular schedules (`start + k * stride`) store one rule instead of every integer |
| Timestamp | 8 bytes | 4 bytes | Exact offset from the run's start time (falls back to full 8 bytes if needed) |
| Value | 4 bytes | 4 bytes | Stored unmodified as `f32` |

3. **Exact min/max per pixel column (spikes never vanish):** Rather than downsampling curves (which can erase a single-step loss spike), `tensorblood` scans every visible point and keeps both the lowest and highest value for each pixel column.
4. **CPU strip raster + overlapped GPU upload:** The CPU paints curves in 16-pixel-wide cache-friendly strips, front to back, skipping already-covered pixels, uploading each finished chart texture while rasterizing the next. Only visible background strips are painted (removing hidden card/grid overdraw dropped the GPU present step from `3.10 ms` to `1.91 ms`).

See [docs/SYSTEM_DESIGN.md](docs/SYSTEM_DESIGN.md) for the full architecture.

---

## Accuracy & zero-network

- **Bit-exact scalar parity:** Step, timestamp, and scalar value match TensorBoard bit for bit on every generated corpus tested, up to **20 million points**.
- **Test suite & fuzzing:** `171 / 171` unit and integration tests pass (`blood test --release`). A one-off fuzz pass over `400` damaged `tfevents` files with valid checksums produced `0` crashes.
- **Zero network code, verifiable on the binary:**
  - Blood capability manifest declares only `.Clock, .Env, .Fs, .Stdio, .Scheduler` (`.Net` is absent).
  - `nm -u tensorblood` reports `0` network symbols under the benchmark's network-symbol gate out of `391` undefined symbols (the binary references `NSURL` only for `fileURLWithPath:` on local files).
  - `otool -L tensorblood` links only Apple system frameworks, without `CFNetwork`.

---

## What it reads

| Supported | Not supported yet |
|---|---|
| TensorBoard event files (`*tfevents*`): scalars and hyperparameters | Binary `.wandb` run files |
| `*.jsonl` (including older `wandb-history.jsonl` exports) | Histograms, images, audio, text |
| Hugging Face Trainer `trainer_state.json` | Computation graphs |
| `metrics.csv` and other `.csv` files | Remote / SSH / cloud folders |
| `config.yaml`, `hparams.yaml`, `hparams.json` | Linux / Windows builds |

---

## Controls

| Input | Action |
|---|---|
| Drag | Zoom to a box |
| Shift + drag | Pan |
| Scroll wheel over a chart | Zoom |
| Double-click | Reset zoom |
| `/` | Filter runs with a regular expression |
| Page Up / Page Down | Move through the charts |
| Escape | Cancel a drag or close an expanded chart |

---

## Blood stack

Part of the zero-Python native AI tooling stack written in Blood:

- **[`tensorblood`](https://github.com/Heman10x-NGU/tensorblood)** (Training logs): `3.11 MB` native macOS viewer, `20M` points in `0.26 s` on M4, zero `.Net`
- **[`silero.blood`](https://github.com/Heman10x-NGU/silero.blood)** (VAD): `1.2 MB` binary, `15,000×` real-time on M4, `caps: []`
- **[`whisper.blood`](https://github.com/Heman10x-NGU/whisper.blood)** (STT): `453 KB` binary, `432×` real-time on Apple Metal, zero `.Net`
- **[`llama.blood`](https://github.com/Heman10x-NGU/llama.blood)** (LLM): Metal + CUDA inference engine with up to 64 shared-prefix agents

---

## Test & reproduce

```sh
blood test --release
.bench-venv/bin/python bench/bench_vs_tensorboard.py --quick
```

[bench/README.md](bench/README.md) explains how to set up `.bench-venv` and reproduce the full TensorBoard comparison.

---

<div align="center">
  <b>Found <code>tensorblood</code> useful? <a href="https://github.com/Heman10x-NGU/tensorblood">Star the repo ⭐</a></b>
</div>
