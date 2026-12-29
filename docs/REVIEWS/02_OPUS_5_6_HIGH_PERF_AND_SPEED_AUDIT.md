# Review #2: performance and build speed

**Reviewer:** Opus 5.6 High. **Date:** 2026-12-29 IST. **Scope:** design v2 and wave plan v2.

**Verdict:** ready for Wave 0.5. In a prototype, 100 noisy runs in 4 charts draw a whole frame in 3.7 ms (p50) and 4.8 ms (p99), including upload and present. The v2 method took 14.9 ms to rasterize alone. All tickets can now start in one wave. The ASUS TUF is not needed.

**One conflict to know about:** the brief enables local merges, and the founder's global rules ban every merge by an agent. The plan now integrates by committing patches to `build/mvp`, so no merge is needed until the founder lands it on `main`.

**How it was measured:** prototypes on Blood 0.0.25 with `--opt 3`, on this M4 Mac, with other apps running. The corpora came from TensorBoard's and PyTorch's own writers: 4 million points (203 MB) and 20 million points (995 MB), with a warm file cache. The prototypes are in `docs/probes/`. Nothing was committed, and no product code was written.

---

## Results

| Metric | Before | Now (prototype) | Change |
|---|---|---|---|
| Rasterize 100 noisy runs x 4 charts, 120 px spans | 14.9 ms | 2.5 ms | 6x |
| Whole frame, same load, 4 million points | about 18 ms | 3.7 ms p50, 4.8 ms p99 | about 5x |
| Slider drag over 4 million points | unknown | 4.4 ms p50, 5.9 ms p99 | fits one frame |
| Peak memory after loading 20 million points | 538 MB | 244 MB | 2.2x less |
| Load 20 million points, every CRC checked | unknown | 0.11 to 0.13 s | about 160 million points/s |
| TensorBoard's Python loader, 200,000 points | | 1.84 s | 109,000 points/s |
| Spawn to first presented frame, no data | unknown | 0.02 s | |
| Binary with the full chart pipeline | 1.7 MB | 1.50 MB | |

"About 18 ms" is Review #1's 14.9 ms plus its 3.1 ms for upload and present. Our loader uses 10 workers against TensorBoard's one thread. On one core ours reads about 37 million points/s.

---

## 1. Noisy curves
**Why it was slow:** a vertical line jumps to a new row, and so to a new cache line, for every pixel. Every hidden pixel was also painted and then covered.

Three changes, all in design section 4.5:
1. Paint 16 columns at a time in a small column-by-column buffer, then transpose. This took 120 px spans to 2.1 ms.
2. Draw front to back with one "already covered" bit per pixel. Tall spans stop costing more: at 400 px, 4.8 ms became about 2.4 ms. The output matched back-to-front painting **byte for byte** in all 8 cases.
3. Paint blocks in parallel, so one large chart uses every core: 2560x1600 went from 11.4 ms to 1.5 ms at 400 px.

Faint ghost lines use a running count per column, so their cost does not depend on noise height.

**The rasterizer alone was not enough.** The first full pipeline still took 9.3 ms, because its stages ran one after another. Uploading finished charts while the next ones draw, and updating all curves in one parallel pass, brought realistic plot sizes to 3.7 ms.

## 2. Memory: the shared timeline does not work
PyTorch stamps each tag separately. In a real log, **0 of 10,000** wall times matched between two tags. A shared `(step, wall)` table would save nothing, and sharing only steps gives 14 bytes per point.

Compact columns inside each series give **8 bytes per point**, bit-exact, at the same loading speed:

| Column | Flat | Compact | Why it is lossless |
|---|---|---|---|
| Step | 8 | about 0 | Regular logging is one start and one stride |
| Wall time | 8 | 4 | `time.time()` is always a multiple of 2^-22 s |
| Value | 4 | 4 | Unchanged |

Awkward input falls back to plain values. `core/types.blood` passes `blood check` and 4 tests against the flat layout, covering random steps, hostile bit patterns, and clocks that go backwards.

## 3. Loading
- **Scanner:** the hand-written one took 0.53 s on one core against 0.67 s for `pkg/proto`, and the binary is 16 KB smaller. `pkg/proto` is dropped.
- **CRC:** checking costs about half the load time (144 ms with, 77 ms without, at 256 KiB reads). Keep it on, since TensorBoard checks too.
- **Read size:** 1 MiB. 64 KiB was 42% slower, and 4 MiB was 9% faster for 26 MB more memory.
- **Flags:** `--lto thin` saves 37 KB. `BLOOD_CPU=apple-m4` showed no difference beyond noise, so the portable default stays. `--opt s` would save 265 KB more, and its speed was not measured.

## 4. Slider drag
One EMA step depends on the previous one, so a single curve cannot use the whole core. Running four curves at once fixes that. Smoothing and column extents for 4 million points take about 1.0 ms on 10 threads. At 20 million visible points they take 5.0 ms, and the frame takes 11 ms, so that case misses 120 FPS.

**The min/max pyramid is removed.** Reading every visible point costs 0.4 ms for 4 million points and 1.3 ms for 20 million. That deletes a whole subsystem and its update bugs.

## 5. Upload and present
The macOS host creates a new texture and copies every pixel on each upload, and it has no partial upload. The cost follows the byte count, about 0.16 ms per MB. The savings come from uploading only the plot area, only changed charts, and overlapping uploads with drawing. The offscreen present waits for the GPU, so on-screen timing still needs its own measurement.

---

## Build speed
1. **One wave replaces three.** Moving `RunStore` into the core contract lets the app contract compile from the first commit. The full stub skeleton in `docs/wave05/` checks, tests, and builds.
2. **Python work starts at once,** since it needs no Blood code.
3. **No cache sharing is needed.** Packages are already cached globally. A new worktree checks in 2.6 s, a repeat takes 0.05 s, and four parallel first builds took 22 s.
4. **A trap that would have broken integration:** private names are shared by the whole package, and test names count too. Two tickets that each define `fn skip` pass alone and fail together. Every file now has a name prefix.
5. **Hidden tests are written during Wave 1,** from the design doc only, so builders do not wait for them. All of Review #1's gates remain.
6. **Speed is judged only on an idle machine.** With builders running, the same load took up to twice as long.

## ASUS TUF
**Not needed.** See the end of the wave plan. It is linked and reachable, and an optional Windows check can run after the Mac audit.

## Not verified
- On-screen frame pacing, Windows, Linux, and a cold file cache.
- The prototype scanner's values against TensorBoard. Counts and checksums matched; the parity script must check values.
- Tail latency on an idle machine. Two of the twelve pipeline cases had p99 above 40 ms.
- Tensors, hparams, restarts, irregular steps, and log axes at full speed. The prototypes cover plain scalars with regular steps.
- How long the build takes in total. No ticket has been run yet.
