# tensorblood

A small native macOS app that opens a folder of training logs and shows its charts. It needs no Python, browser, or server, and it contains no network code. It is written in Blood 0.0.25.

![100 generated runs with 4 million points in 4 charts](docs/preview.png)

*100 generated runs, 4 million points.*

## Compared with TensorBoard

Measured on a MacBook Air M4 (10 cores, 16 GB) with TensorBoard 2.22.0. The logs hold 100 runs with 4 million noisy points, and 200 runs with 20 million.

| | tensorblood | TensorBoard |
|---|---|---|
| Install size | 3.11 MB | 92.99 MB |
| Start to charts ready, 4M points | 0.15 s | 86.8 s |
| Start to charts ready, 20M points | 0.26 s | 457.9 s |
| Load time, 4M points | 33 ms | 33.3 s |
| Load time, 20M points | 131 ms | 181.5 s |
| Peak memory after loading, 4M points | 84 MB | 862 MB |
| Peak memory after loading, 20M points | 250 MB | 3,942 MB |

Read the table with these limits in mind:

- **TensorBoard is at its slowest here.** On Apple silicon it uses its Python loader. On Linux x86_64 it can use a much faster one.
- For load time and memory, TensorBoard was set to keep every point. By default it keeps a sample and does less work.
- tensorblood uses all 10 cores. On one core it loads 4 million points in 154 ms.
- "Charts ready" means a saved image for tensorblood. For TensorBoard it means that its API lists every run, before any browser time.
- Files were already in the file cache. Numbers are medians of 5 runs for tensorblood and 2 for TensorBoard.

### Drawing speed

Panning 4 charts at 2880x1800 with 4 million noisy points takes 5.4 ms for a typical frame. The slowest 1% of frames took 8.0 ms in the benchmark run and 7.0 to 11.2 ms across all runs of that short test, because the first frames after launch are slower. With 20 million points, a typical frame takes 8.0 ms and the slowest 1% take 11.7 ms.

These are offscreen times. On-screen smoothness has not been measured.

### Accuracy

Every scalar series matches TensorBoard bit for bit on every generated corpus tested, up to 20 million points. The [audit](docs/REVIEWS/03_OPUS_5_6_HIGH_FINAL_AUDIT_AND_BENCHMARKS.md) has the full table, the method, and what was not tested.

## Build and run

You need an Apple silicon Mac and Blood 0.0.25.

```sh
blood build tensorblood.main --opt 3 --lto thin -o tensorblood
./tensorblood path/to/logs
```

| Command | What it does |
|---|---|
| `tensorblood DIR` | Opens the window and follows new data. Add `--size WxH` to set its size |
| `tensorblood DIR --render-png OUT.png` | Saves the charts as an image, without a window |
| `tensorblood DIR --bench` | Prints load time and memory as JSON |
| `tensorblood DIR --dump-summary` | Prints a checksum for every series |

`--workers N` limits the number of cores. `--no-crc` skips the file checksums.

## What it reads

- TensorBoard event files (`*tfevents*`): scalars and hyperparameters
- `*.jsonl`, including the older `wandb-history.jsonl` export
- `trainer_state.json` from Hugging Face Trainer
- `metrics.csv` and other `.csv` files
- `config.yaml`, `hparams.yaml`, and `hparams.json`

It does not read `.wandb` files, histograms, images, text, graphs, or remote folders.

## Controls

| Input | Action |
|---|---|
| Drag | Zoom to a box |
| Shift and drag | Pan |
| Scroll wheel over a chart | Zoom |
| Double-click | Reset the zoom |
| `/` | Filter runs with a regular expression |
| Page Up, Page Down | Move through the charts |
| Escape | Cancel a drag, or close the opened chart |

## Test

```sh
blood test --release
.bench-venv/bin/python bench/bench_vs_tensorboard.py --quick
```

[bench/README.md](bench/README.md) explains how to set up `.bench-venv` and repeat the benchmarks. [docs/SYSTEM_DESIGN.md](docs/SYSTEM_DESIGN.md) explains how the app works.
