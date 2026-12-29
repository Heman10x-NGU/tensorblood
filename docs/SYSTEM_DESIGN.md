# `tensorblood`: system design (v3, locked after Review #2)

**Date:** 2026-12-29 IST
**Toolchain:** Blood `0.0.25`, called by full path: `~/.blood/toolchains/v0.0.25/blood` (the default `blood` on this Mac is `0.0.22`).
**Repository:** `Heman10x-NGU/tensorblood` (private until launch).
**Review log:** [Review #1](REVIEWS/01_OPUS_5_6_HIGH_ARCH_REVIEW.md), [Review #2](REVIEWS/02_OPUS_5_6_HIGH_PERF_AND_SPEED_AUDIT.md)
**Ready to paste:** `docs/wave05/` holds the compiled contracts and stubs. `docs/probes/` holds the measured prototype kernels.

Words marked **target** are goals nobody has measured yet. Words marked **probe** were measured on a prototype, on this M4 Mac. Neither may appear in public text until Wave 2 measures the shipped binary.

---

## 1. Goal and claims

One small native binary opens a local training log directory and shows its scalar charts, with no Python, browser, or Electron.

| Claim | Status | Wording allowed at launch |
|---|---|---|
| Binary size | **Probe:** 1.19 MB for a window with one texture, 1.50 MB with the full chart pipeline (`--opt 3 --lto thin`) | Size of the shipped `--opt 3` binary, from `ls -l` |
| TensorBoard install size | Measured: **93 MB** for `tensorboard` 2.22.0 and its dependencies; 668 MB only when PyTorch is in the same venv | 93 MB. The draft's 400 to 600 MB is false for TensorBoard alone |
| TensorBoard cold start | Measured: **0.79 to 0.94 s** to visible tags (3 runs, small directory, warm file cache) | The number measured on the benchmark corpus. The draft's 5 to 10 s is false here |
| Our cold start | **Probe:** spawn to first presented frame in 0.02 s, without data. Loading 20 million points adds about 0.11 s | The number measured on the benchmark corpus |
| Loading speed | **Probe:** 20 million points (995 MB) in 0.11 to 0.13 s with 10 workers and every CRC checked, warm file cache. TensorBoard's Python loader: 109,000 points/s | Both numbers, the corpus, and the warm cache |
| Memory | **Probe:** 244 MB peak after loading 20 million points; the v2 layout needed 538 MB | Measured peak of the shipped binary in window mode |
| Frame rate | **Probe:** 100 noisy runs in 4 charts, whole frame p50 3.7 ms and p99 4.8 ms, offscreen. **Target:** p99 under 8.3 ms in the shipped app | "Frame production time" plus the corpus. Offscreen timing says nothing about display refresh, so "120 FPS" needs an on-screen measurement |
| No network | The manifests grant no `.Net`, and the probe binary imports no socket symbols | "No network code": the capability list covers Blood code, and the `nm` gate in section 7 covers the native UI host |
| W&B | Only the legacy `wandb-history.jsonl` export | "Reads W&B JSONL exports". Current W&B writes a binary `run-<id>.wandb` log, which is backlog, so "W&B drop-in" is false |

**Inputs in the MVP:** `*tfevents*` files (v1 `simple_value`, v2 tensor scalars, and the hparams plugin), `*.jsonl`, `trainer_state.json`, `metrics.csv` and other `.csv`, `config.yaml` or `hparams.yaml`, `hparams.json`.

**Outside the MVP:** `.wandb` binary logs, histograms, images, text, graphs, remote directories, and editing or deleting runs.

---

## 2. Verified platform constraints

Each item was compiled and run on this M4 Mac, or read in the `v0.0.25` source at the commit in `package.lock`.

### 2.1 Textures and frames
1. `v.canvas` keeps at most 256 strokes and 128 triangles per canvas and counts the rest in `Ctx.dropped()`. Curves go through textures. The crosshair, hover dots, and zoom box go through `v.canvas`.
2. `ui.MAX_EXTERNAL` is 64 slots, numbered from 1. **Decision: one `ExternalSlot` per visible chart, at most 12.** Upload plus full frame, 1440x900 pt at 2x, two passes:

   | Case | Upload p50 | Upload and frame p50 | p95 |
   |---|---|---|---|
   | One full-window texture | 1.9 to 2.0 ms | 3.3 to 3.4 ms | 3.8 to 5.3 ms |
   | 6 charts, all changed | 1.8 ms | 3.1 ms | 3.4 ms |
   | 6 charts, 1 changed | 0.3 ms | 1.2 ms | 1.3 ms |
   | 6 charts, none changed | 0 | 0.8 ms | 0.9 to 1.0 ms |
   | 12 charts, all changed | 1.9 ms | 3.2 ms | 3.5 ms |

3. `upload_external` wants tightly packed rows (`w * 4` bytes) and returns `false` when the host has no `ui.CAP_EXTERNAL_TEX`. An upload alone does not repaint: call `w.invalidate()` after it.
4. The fallback `sh.upload_image` takes **RGBA**, while tiles are BGRA. The MVP requires `CAP_EXTERNAL_TEX` and exits with code 4 when it is missing.
5. `ui.app.run`, `ui.run`, and `Window.run_with` never expose the window to the caller, so they cannot upload textures. The app owns its loop (section 6). The `ui.app` dependency is removed.

### 2.2 Headless rendering
1. `ui.Window.headless(...)` has no GPU: uploads and pixel reads do nothing. Use `ui.Window.open(w, h, title, .Dark, ui.SurfaceMode.Headless {})`.
2. `present_offscreen` waits for the GPU and returns 0 on failure or a 2 s timeout. Any 0 fails the run and is never counted as a frame.
3. `sh.screenshot(path)` writes a PNG. No PNG writer is needed.
4. The native host reads the process arguments itself. `--headless-render`, `--headless-daemon`, and `--frames` change its behavior, and `BLOOD_UI_HEADLESS_SCRIPT` replays fake input. The CLI uses other names, rejects those three flags, and refuses to render or benchmark when that variable is set.

### 2.3 Input
1. `v.on_input(...)` is attached **after** the container it covers closes. It delivers `Down` (with button and click count), `Move`, `Up`, `Cancel`, `Leave`, and `Wheel`. `x` and `y` are relative to that container.
2. Returning `.Send` from `Down` captures the pointer until `Up` or `Cancel`. `Cancel` must clear the drag.
3. Right click has no separate API. Read it from `Down { button: .Right }`. Double click is `clicks == 2`.
4. A focused text field consumes plain typing before `v.key`, so `/` focuses the filter only when no field has focus.

### 2.4 Language rules the builders will hit
1. Only `main` or a `test` may `provide { std.sys.Host, ... }`. Helpers declare `needs { std.sys.Fs }` and so on.
2. A trailing closure is `f(args) { i => ... }`. The form `i => { ... }` is a syntax error.
3. `fork` returns a linear `Task`, so bind it and `join` or `cancel` it. A `Channel` must be `release`d.
4. `@derive(Clone)` is refused, because non-linear types get `Clone` from their fields. `fails` takes a declared type, so `fails { str }` is refused.
5. Integer overflow traps. Parser arithmetic on untrusted lengths must compare by subtraction: `len > remaining - 16`. `@overflow(wrap)` is allowed only on pixel blending and CRC masking.
6. A syntax error in **any** file of the workspace makes `blood test` refuse **every** test. Parallel agents must use separate worktrees.
   **Private names are shared by the whole package.** Two files that both define `fn skip` compile alone and fail together with `duplicate_definition`. A test name counts too: `test "ping"` collides with `fn ping`. Every private function, struct, constant, and test starts with its file's prefix (section 3).
7. `blood test core/foo.blood` runs `foo_tests.blood`. Zero matching tests exits 2. `blood fmt` does not exist in 0.0.25.
8. `std.json` rejects bare `NaN` and `Infinity`, which Python's `json` writes. The JSONL parser handles those tokens itself.
9. `fork` cannot capture an owned `Vec`. Send it through a `Channel`. Struct field defaults must be closed values, so `-std.f32.INFINITY` is refused.
10. There is no SIMD shuffle. Build vectors with `from_array` and `lane`, which LLVM turns into the right instructions.
11. `mut c[0].a` beside `c[0].b` is refused as a live view. Pass `mut c[0]` to a helper and split the fields there.

### 2.5 Files
`mmap_ro_fd` is only for files that nobody writes, and `mmap_shm_ro_fd` gives no slice. **Decision: no mmap.** Read with `Fs.read_at(fd, offset, len, mut bytes)` everywhere. `pkg/watch` is dropped in favor of `stat` polling, which needs no extra FFI.

---

## 3. Modules and ownership

```text
core/  package tb_core, caps: []; deps: regex, csv, yaml      private-name prefix
  types.blood        frozen contract (section 4), coordinator       ty_
  tfevents.blood     TFRecord framing and Event scanner             tf_
  formats.blood      classify, JSONL, CSV, trainer_state, hparams   fm_
  store.blood        runs, tags, regex filter, hparam diff          st_
  curves.blood       EMA, column extents, y fit, ticks, nearest     cv_
  raster.blood       column extents to BGRA pixels                  rs_
app/   package tensorblood, caps: [.Clock, .Env, .Fs, .Stdio, .Scheduler]; deps: tb_core, ui
  types.blood        frozen contract (section 5), coordinator       at_
  cli.blood          arguments, --bench, --dump-summary             cl_
  loader.blood       discovery and first load                       ld_
  watcher.blood      live tailing                                   wt_
  state.blood        apply(Msg), layout, viewports (pure)           ss_
  view.blood         pkg/ui drawing                                 vw_
  chart.blood        curves, parallel drawing, streaming upload     ch_
  main.blood         window loop and --render-png                   mn_
bench/ gen_tfevents.py, bench_vs_tensorboard.py, README.md
```

`core/crc32c.blood` is removed: `std.hash.crc32c` already exists. The coordinator owns both `types.blood` files, `core/lib.blood`, every `package.blood`, `workspace.blood`, and `package.lock`.

The manifests in `docs/wave05/` add `csv` and `yaml`, remove `proto` and `ui.app`, and add `test_caps`. `blood pkg lock` and `blood check` pass.

**Build command:** `blood build tensorblood.main --opt 3 --lto thin -o tensorblood`. Keep the default CPU: `BLOOD_CPU=apple-m4` made no measurable difference, and the default also runs on older Macs.

---

## 4. Frozen core contract: `core/types.blood`

This is `docs/wave05/core/types.blood`, copied verbatim. It passes `blood check` and 4 tests that compare it with a flat 20-byte layout, bit for bit, on regular, irregular, and hostile input.

**Why the columns are per series.** PyTorch stamps every `add_scalar` call with its own `time.time()`. In a real log, 0 of 10,000 wall times matched between two tags, so a step and time table shared between tags would save nothing on the wall column. Instead:
- A regular step sequence is stored as one `(first, stride)` run: 0 bytes per point. The worst case, fully random steps, costs 12 bytes per point.
- `time.time()` values are exact multiples of 2^-22 s, so a `u32` offset is lossless: 4 bytes per point. Any value that does not fit switches that series to plain `f64`.
- A point costs 8 bytes in place of 20, and loading speed is the same.

```blood
/// Wave 0.5 frozen contract. Owned by the coordinator; no ticket may edit this file.
namespace tb_core

/// Dense indices into `RunStore.runs` and `RunStore.tags`; never reused within a session.
@derive(Copy, Eq, Hash, Show)
pub struct RunId { pub ix: u32 }
@derive(Copy, Eq, Hash, Show)
pub struct TagId { pub ix: u32 }

@derive(Copy, Eq, Show)
pub enum XAxis { Step, Relative, Wall }
@derive(Copy, Eq, Show)
pub enum YScale { Linear, Log10 }
@derive(Copy, Eq, Show)
pub enum FileKind { TfEvents, Jsonl, Csv, TrainerState, ConfigYaml, HparamsJson }

/// Points `at..` (up to the next run) have step `first + (i - at) * stride`. Regular logging needs one of these per series.
@derive(Copy, Eq, Show)
pub struct StepRun { pub at: u64, pub first: i64, pub stride: i64 }
/// Points `at..` have wall time `(base + ticks[i]) / WALL_HZ`.
@derive(Copy, Eq, Show)
pub struct WallRun { pub at: u64, pub base: i64 }

/// Epoch seconds near 1.7e9 are exact multiples of 2^-22 s as `f64`, so a `u32` tick offset is lossless.
pub const WALL_HZ: f64 = 4194304.0

/// One scalar curve. Append-only through `push`; read through `step`, `wall`, `x_at` and `decode_x`.
/// Every step and wall time reads back bit for bit. Only this file touches the column fields.
pub struct Series {
    pub vals: Vec<f32> = []
    pub step_runs: Vec<StepRun> = []
    pub wall_runs: Vec<WallRun> = []
    pub wall_ticks: Vec<u32> = []
    /// Used instead of `wall_runs` and `wall_ticks` once any wall time cannot be a tick.
    pub wall_raw: Vec<f64> = []
    pub next_step: i64 = 0
    pub last_step: i64 = 0
    pub last_wall: f64 = 0.0
    /// Non-decreasing so far. When false for the chosen axis, binary search is illegal.
    pub steps_sorted: bool = true
    pub walls_sorted: bool = true
    /// Bumped on every append or purge; caches key on it.
    pub rev: u64 = 0
}

pub fn Series.len(s: Series) -> u64 { s.vals.len() }

@inline @overflow(wrap)
pub fn Series.push(mut s: Series, step: i64, wall: f64, val: f32) {
    let n = s.vals.len()
    let m = s.step_runs.len()
    if m > 0 && step == s.next_step && n - s.step_runs[m - 1].at > 1 {
        s.next_step = step + s.step_runs[m - 1].stride
    } else { s.push_step_slow(n, step) }
    if n > 0 {
        if step < s.last_step { s.steps_sorted = false }
        if !(wall >= s.last_wall) { s.walls_sorted = false }
    }
    s.last_step = step
    s.last_wall = wall
    s.push_wall(n, wall)
    s.vals.push(val)
    s.rev += 1
}

@inline(never) @overflow(wrap)
priv fn Series.push_step_slow(mut s: Series, n: u64, step: i64) {
    let m = s.step_runs.len()
    if m > 0 && n - s.step_runs[m - 1].at == 1 {
        let stride = step - s.step_runs[m - 1].first
        s.step_runs[m - 1].stride = stride
        s.next_step = step + stride
    } else {
        s.step_runs.push(StepRun { at: n, first: step, stride: 0 })
        s.next_step = step
    }
}

@inline @overflow(wrap)
priv fn Series.push_wall(mut s: Series, n: u64, wall: f64) {
    if s.wall_raw.len() > 0 { s.wall_raw.push(wall); return }
    let t = (wall * WALL_HZ).to_i64()
    let m = s.wall_runs.len()
    let exact = std.f64.to_bits(t.to_f64() / WALL_HZ) == std.f64.to_bits(wall)
    if exact && m > 0 && t >= s.wall_runs[m - 1].base && t - s.wall_runs[m - 1].base <= 4294967295 {
        s.wall_ticks.push((t - s.wall_runs[m - 1].base).to_u32())
    } else if exact && m * 4 <= n + 64 {
        s.wall_runs.push(WallRun { at: n, base: t })
        s.wall_ticks.push(0u32)
    } else {
        let raw: Vec<f64> = Vec.with_capacity(n + 1)
        for i in 0..n { raw.push(s.wall(i)) }
        raw.push(wall)
        s.wall_raw = move raw
        s.wall_runs = []
        s.wall_ticks = []
    }
}

/// O(log runs); one run for regular logs. For a scan use `decode_x`.
@overflow(wrap)
pub fn Series.step(s: Series, i: u64) -> i64 {
    let lo: u64 = 0
    let hi = s.step_runs.len()
    while hi - lo > 1 { let mid = (lo + hi) / 2; if s.step_runs[mid].at <= i { lo = mid } else { hi = mid } }
    s.step_runs[lo].first + (i - s.step_runs[lo].at).to_i64() * s.step_runs[lo].stride
}

@overflow(wrap)
pub fn Series.wall(s: Series, i: u64) -> f64 {
    if s.wall_raw.len() > 0 { return s.wall_raw[i] }
    let lo: u64 = 0
    let hi = s.wall_runs.len()
    while hi - lo > 1 { let mid = (lo + hi) / 2; if s.wall_runs[mid].at <= i { lo = mid } else { hi = mid } }
    (s.wall_runs[lo].base + s.wall_ticks[i].to_i64()).to_f64() / WALL_HZ
}

/// X in axis units: step, hours since this series' first point (TensorBoard's rule), or epoch seconds.
pub fn Series.x_at(s: Series, i: u64, axis: XAxis) -> f64 {
    match axis {
        .Step => s.step(i).to_f64()
        .Relative => (s.wall(i) - s.wall(0)) / 3600.0
        .Wall => s.wall(i)
    }
}

/// Replaces `out` with `x_at(i, axis)` for `i` in `[lo, hi)`, in one linear pass.
@overflow(wrap)
pub fn Series.decode_x(s: Series, axis: XAxis, lo: u64, hi: u64, mut out: Vec<f64>) {
    out.clear()
    if hi <= lo { return }
    if axis is .Step {
        let k: u64 = 0
        for i in lo..hi {
            while k + 1 < s.step_runs.len() && s.step_runs[k + 1].at <= i { k += 1 }
            out.push((s.step_runs[k].first + (i - s.step_runs[k].at).to_i64() * s.step_runs[k].stride).to_f64())
        }
        return
    }
    let w0 = s.wall(0)
    let rel = axis is .Relative
    let raw = s.wall_raw.len() > 0
    let k: u64 = 0
    for i in lo..hi {
        let w = if raw { s.wall_raw[i] } else {
            while k + 1 < s.wall_runs.len() && s.wall_runs[k + 1].at <= i { k += 1 }
            (s.wall_runs[k].base + s.wall_ticks[i].to_i64()).to_f64() / WALL_HZ
        }
        out.push(if rel { (w - w0) / 3600.0 } else { w })
    }
}

pub fn Series.sorted_on(s: Series, axis: XAxis) -> bool {
    if axis is .Step { s.steps_sorted } else { s.walls_sorted }
}

/// The single stride when the whole series is one regular run, else `.None`. Enables the O(1) column lookup.
pub fn Series.stride(s: Series) -> Option<StepRun> {
    if s.step_runs.len() == 1 && s.step_runs[0].stride > 0 { .Some(s.step_runs[0]) } else { .None }
}

@derive(Eq, Show)
pub enum HVal { Null, Num { v: f64 }, Flag { v: bool }, Text { v: str } }
pub struct HParam { pub key: str, pub val: HVal }

/// Why input was not turned into points. Shown in the UI and in `--dump-summary`; never dropped silently.
@derive(Copy, Eq, Show)
pub struct ParseStats {
    pub bytes: u64 = 0
    pub records: u64 = 0
    pub scalars: u64 = 0
    pub skipped_non_scalar: u64 = 0
    pub bad_lines: u64 = 0
    pub corrupt_files: u64 = 0
    pub purged: u64 = 0
}

/// Everything parsed from one run directory. One loader task owns it, then moves it to the UI thread.
pub struct RunData {
    pub tag_ix: Map<Vec<u8>, u32> = Map.new()
    pub tags: Vec<Vec<u8>> = []
    pub series: Vec<Series> = []
    pub hparams: Vec<HParam> = []
    pub stats: ParseStats = ParseStats {}
    /// TensorBoard restart rules, carried across the run's event files in name order.
    pub tf_version: f64 = 0.0
    pub tf_recent_step: i64 = -1
    /// Per local tag: 0 unknown, 1 scalars plugin, 2 other plugin (first metadata seen wins).
    pub tf_plugin: Vec<u8> = []
    /// `follow[t]` is the tag that came after `t` last time. Logs repeat, so this skips the hash.
    pub follow: Vec<u32> = []
    pub prev_tag: u32 = 0u32
}

pub fn RunData.new() -> RunData { RunData {} }

/// Local index of `name`, interning it on first sight. Allocates only for a new tag.
pub fn RunData.tag(mut d: RunData, name: [u8]) -> u32 {
    if d.tag_ix.index_of_slice_opt(name) is .Some(slot) { return d.tag_ix.values_view()[slot] }
    let ix = d.tags.len().to_u32()
    d.tags.push(name.to_vec())
    d.tag_ix.insert(name.to_vec(), ix)
    d.series.push(Series {})
    d.tf_plugin.push(0u8)
    d.follow.push(0u32)
    ix
}

/// Same result as `tag`, faster when tags repeat in the same order.
@inline
pub fn RunData.tag_next(mut d: RunData, name: [u8]) -> u32 {
    if d.tags.len() > 0 {
        let g = d.follow[d.prev_tag.to_u64()]
        if d.tags[g.to_u64()].view_of() == name { d.prev_tag = g; return g }
    }
    let t = d.tag(name)
    d.follow[d.prev_tag.to_u64()] = t
    d.prev_tag = t
    t
}

@inline
pub fn RunData.push(mut d: RunData, tag: u32, step: i64, wall: f64, val: f32) {
    d.series[tag.to_u64()].push(step, wall, val)
    d.stats.scalars += 1
}

/// Sets `key`; a repeated key keeps its position and takes the last value.
pub fn RunData.hparam(mut d: RunData, key: str, move val: HVal) {
    for i in 0..d.hparams.len() {
        if d.hparams[i].key == key {
            d.hparams[i].val = move val
            return
        }
    }
    d.hparams.push(HParam { key: key.clone(), val: move val })
}

/// Removes every point with `step >= from`, in one series or (`.None`) all of them. Rare, so it rebuilds.
pub fn RunData.purge_from(mut d: RunData, from: i64, only: Option<u32>) {
    for t in 0..d.series.len() {
        if only is .Some(o) && o.to_u64() != t { continue }
        let n = d.series[t].len()
        let keep = Series {}
        for i in 0..n {
            let st = d.series[t].step(i)
            if st < from { keep.push(st, d.series[t].wall(i), d.series[t].vals[i]) }
        }
        if keep.len() < n {
            d.stats.purged += n - keep.len()
            keep.rev = d.series[t].rev + 1
            d.series[t] = move keep
        }
    }
}

@derive(Copy, Eq, Show)
pub enum Crc { Verify, Skip }

/// Carried between feeds of one JSONL or CSV file.
pub struct LineState { pub line: u64 = 0, pub header: Vec<Vec<u8>> = [] }

/// `consumed` bytes of the fed slice are finished; the caller re-feeds from there.
@derive(Copy, Eq, Show)
pub enum FeedStatus { Done, NeedMore, Corrupt }
@derive(Copy, Eq, Show)
pub struct Feed { pub consumed: u64, pub status: FeedStatus }

/// Data window of one chart, in axis units. `y0`/`y1` are raw values, also when `yscale` is `Log10`.
@derive(Copy, Eq, Show)
pub struct Viewport {
    pub x0: f64
    pub x1: f64
    pub y0: f64
    pub y1: f64
    pub xaxis: XAxis = .Step
    pub yscale: YScale = .Linear
}

/// Pixel position in a plot; y grows downward.
@derive(Copy, Eq, Show)
pub struct Px { pub x: f32, pub y: f32 }

/// The curve's vertical extent inside each pixel column, in y-axis units (`log10` already applied on a log axis).
/// `span[2 * x]` is the lowest value and `span[2 * x + 1]` the highest; an empty column has lowest > highest.
pub struct Env {
    pub span: Vec<f32> = []
    /// Columns holding a NaN or infinity, ascending.
    pub bad_x: Vec<u32> = []
    /// Extremes over all columns; `lo > hi` when nothing is visible.
    pub lo: f32 = 3.4e38
    pub hi: f32 = -3.4e38
}

/// One chart: which tag, which window, how many device pixels.
@derive(Copy, Eq, Show)
pub struct Plot { pub tag: TagId, pub vp: Viewport, pub w: u32, pub h: u32 }

/// One run on one chart, with its cached smoothing.
pub struct Curve {
    pub plot: u32
    pub run: RunId
    pub rgb: u32
    pub smooth: Vec<f32> = []
    /// `smooth` is valid for this series `rev` and weight; `rev == 0` means never computed.
    pub smooth_rev: u64 = 0
    pub smooth_w: f64 = 0.0
    pub line: Env = Env {}
    /// The raw values, drawn faintly behind `line`. Empty when ghosts are off.
    pub ghost: Env = Env {}
}

/// An anti-aliased pixel waiting to be blended after the opaque spans.
@derive(Copy)
pub struct Edge { pub at: u32, pub rgb: u32, pub a: u32 }

/// 16 pixel columns stored column by column, plus the scratch of the one task that paints them.
pub struct Block {
    pub px: Vec<u8> = []
    pub cov: Vec<u64> = []
    pub edges: Vec<Edge> = []
    pub acc: Vec<u32> = []
    pub near: Vec<f32> = []
}

/// `px` is `w * h * 4` BGRA8 bytes, opaque (`A = 255`), row 0 at the top. `blocks` is private to the rasterizer.
pub struct Tile { pub px: Vec<u8> = [], pub w: u32 = 0u32, pub h: u32 = 0u32, pub blocks: Vec<Block> = [], pub ghost_lut: Vec<f32> = [] }

/// How to draw one chart. Colors are `0xRRGGBB`. `y_top` and `y_per_px` are in `Env` units.
pub struct Paint {
    pub bg: u32
    pub grid: u32
    pub grid_x: Vec<f32> = []
    pub grid_y: Vec<f32> = []
    pub y_top: f64
    pub y_per_px: f64
    pub half_width: f32 = 1.0
    pub ghosts: bool = true
}

pub struct Run {
    pub name: str
    pub data: RunData = RunData {}
    pub loaded: bool = false
    /// The user's checkbox.
    pub visible: bool = true
    /// The regex filter.
    pub matched: bool = true
    /// Global tag index to local index + 1; 0 means absent.
    pub tag_local: Vec<u32> = []
}
pub struct RunStore {
    pub runs: Vec<Run> = []
    pub tags: Vec<Vec<u8>> = []
    pub tag_ix: Map<Vec<u8>, u32> = Map.new()
    pub rev: u64 = 0
}
pub fn RunStore.new() -> RunStore { RunStore {} }

pub const PALETTE: [u32; 16] = [
    0x4C9AFFu32, 0xFF8F3Du32, 0x3DDC97u32, 0xFF5C7Au32, 0xB18CFFu32, 0xFFD23Fu32, 0x2BD4E8u32, 0xFF7BD5u32,
    0x9BE15Du32, 0xF2A65Au32, 0x7AA2F7u32, 0xE0626Eu32, 0x5EEAD4u32, 0xD9A8FFu32, 0xC4B454u32, 0xA0AEC0u32,
]
```

### 4.1 Function signatures

Each ticket implements exactly these public functions, replacing the stub bodies. Private helpers are free, with the file's prefix.

```blood
// core/tfevents.blood
pub fn tf_mask(crc: u32) -> u32
pub fn tfevents_feed(mut d: RunData, buf: [u8], crc: Crc) -> Feed

// core/formats.blood
pub fn classify(name: str) -> Option<FileKind>
pub fn jsonl_feed(mut d: RunData, mut st: LineState, buf: [u8], eof: bool) -> Feed
pub fn csv_feed(mut d: RunData, mut st: LineState, buf: [u8], eof: bool) -> Feed
pub fn trainer_state_load(mut d: RunData, doc: [u8]) -> bool
pub fn hparams_json_load(mut d: RunData, doc: [u8]) -> bool
pub fn config_yaml_load(mut d: RunData, doc: [u8]) -> bool

// core/store.blood
pub fn RunStore.reserve_run(mut s: RunStore, name: str) -> RunId
pub fn RunStore.fill(mut s: RunStore, run: RunId, move d: RunData)
/// Call after tailing added local tags.
pub fn RunStore.sync_tags(mut s: RunStore, run: RunId)
pub fn RunStore.series_ix(s: RunStore, run: RunId, tag: TagId) -> Option<u64>
/// False: bad regex, old filter kept.
pub fn RunStore.filter(mut s: RunStore, pattern: str) -> bool
/// loaded && visible && matched
pub fn RunStore.shown(s: RunStore, run: RunId) -> bool
/// Keys whose value differs, or is missing somewhere, across shown runs.
pub fn RunStore.hparam_diff(s: RunStore) -> Vec<str>
/// Smallest and largest x over the shown runs that have `tag`.
pub fn RunStore.x_extent(s: RunStore, tag: TagId, axis: XAxis) -> Option<(f64, f64)>

// core/curves.blood
/// One curve, the reference implementation of section 4.4 rule 2.
pub fn ema(vals: [f32], w: f64, mut out: Vec<f32>)
/// Extents of the polyline through (x_at(i), vals[i]) inside each of `w` columns.
pub fn envelope(s: Series, vals: [f32], vp: Viewport, w: u32, mut out: Env)
/// Refreshes smoothing (when stale), `line`, and `ghost` for every curve, in one parallel pass.
pub fn curves_update(mut cs: [Curve], s: RunStore, plots: [Plot], smooth: f64, ghosts: bool) needs { std.tasks.Tasks }
/// Y range that fits every curve of plot `plot`, with 5% padding; raw values, also on a log axis.
pub fn fit_y(cs: [Curve], plot: u32, scale: YScale) -> (f64, f64)
pub fn to_px(vp: Viewport, w: u32, h: u32, x: f64, y: f64) -> Option<Px>
pub fn from_px(vp: Viewport, w: u32, h: u32, p: Px) -> (f64, f64)
pub fn nearest(s: Series, axis: XAxis, x: f64) -> Option<u64>
pub fn ticks(lo: f64, hi: f64, max_n: u64, scale: YScale, mut out: Vec<f64>)

// core/raster.blood
/// Reallocates only when the size or the run count grows.
pub fn Tile.resize(mut t: Tile, w: u32, h: u32, max_runs: u64)
/// Draws the whole chart. `front` lists indices into `cs`, topmost first.
pub fn Tile.draw(mut t: Tile, cs: [Curve], front: [u32], p: Paint) needs { std.tasks.Tasks }
```

`regex` is called as `regex.Matcher.compile(p, regex.CompileOptions { budget: .Runtime })` and `regex.is_match(m, s)`. The method form `m.is_match(s)` is refused.

### 4.2 Semantics: tfevents
**Scanner:** a hand-written, allocation-free field scanner, with no `pkg/proto`. The prototype is in `docs/probes/ingest.blood.txt`. It is 1.27 times as fast per core as `proto.Reader` and makes the binary 16 KB smaller. The prototype reads only `simple_value`, so T1A adds tensors, metadata, hparams, and restarts. Start from its `varint` and `skip` helpers, compare lengths by subtraction, and call `tag_next` for the tag lookup.

Reference: TensorBoard 2.22.0 `EventAccumulator`, by reading and by running it.

**Framing.** `len: u64 LE`, `mask(crc32c(len bytes)): u32 LE`, payload, `mask(crc32c(payload)): u32 LE`.
1. Fewer than 12 bytes left: `NeedMore`.
2. The length CRC is wrong: `Corrupt`. This check runs in both `Crc` modes and before `len` is used.
3. Payload or trailer incomplete: `NeedMore`, with `consumed` at the start of the record.
4. The payload CRC is wrong (`Crc.Verify` only): `Corrupt`. **Stop at that record**, as TensorBoard does. The loader sets `FileCursor.corrupt`, adds one to `corrupt_files`, and the UI shows it.

**Event fields:** `wall_time` 1 (f64), `step` 2 (i64, absent means 0), `file_version` 3, `summary` 5, `session_log` 7 (`status` 1, `START` is 1). Skip unknown fields. Fields can come in any order, so scan the whole event before acting on it.

**Restart rules,** applied before the event's points are pushed:
1. `file_version` is text like `brain.Event:2`. Store its number in `tf_version`.
2. When `tf_version >= 2` and the event carries `SessionLog.START`: `purge_from(step, .None)`, every tag. Otherwise out-of-order steps are **kept**, and the series becomes unsorted.
3. When `tf_version < 2` or is unknown: if `step < tf_recent_step` and the event has a summary, call `purge_from(step, .Some(tag))` for each tag in it and leave `tf_recent_step` alone. In every other case set `tf_recent_step = step`.

These fields live in `RunData`, so they carry across the files of one run, which are read in byte order of file name.

**Summary.Value:** `tag` 1, `simple_value` 2, `tensor` 8, `metadata` 9 (`plugin_data` 1: `plugin_name` 1, `content` 2).
1. `simple_value` present, including an explicit 0.0: a scalar.
2. `tensor` present: writers send metadata only with the first value of a tag, so remember it in `tf_plugin`. Plugin `scalars` decodes. Any other plugin counts in `skipped_non_scalar`. Unknown plugin: accept only one numeric element.
3. `TensorProto`: `dtype` 1, `tensor_content` 4 (wins over typed fields), `float_val` 5, `double_val` 6, `int_val` 7, `int64_val` 10, `half_val` 13. Accept packed and unpacked forms. Decode float, double, int32, int64, and half. Other dtypes count in `skipped_non_scalar`.
4. Convert to `f32`, nearest. NaN and infinity stay as they are.

**HParams.** PyTorch's `add_hparams` writes a sub-run with the tag `_hparams_/session_start_info` and plugin `hparams`. Its `content` is `HParamsPluginData`: `session_start_info` 3, `hparams` 1 (a map of string to `google.protobuf.Value`: null 1, number 2, string 3, bool 4). Feed `RunData.hparam`. These tags never become charts.

**Golden file** (77 bytes: tag `l`, step 0, value 0.0, wall 1000.0; the first length mask is `0x224b7fa3`):

```text
1800000000000000a37f4b22090000000000408f401a0d627261696e2e4576656e743a3273ae6b56
1500000000000000d6ab6b2b090000000000408f402a0a0a080a016c1500000000fc3efd9f
```

### 4.3 Semantics: text formats
1. A line is complete at `\n`. An unterminated tail returns `NeedMore` when `eof` is false. When `eof` is true, parse it. The loader passes `eof = true` for one-shot modes, and in the window once a file has been unchanged for 2 s.
2. JSONL step key: the first present of `_step`, `step`, `global_step`, `iteration`, `iter`, `epoch`; otherwise the 0-based line number. Wall key: `_timestamp`, `timestamp`, `time`; otherwise 0.0. Every other finite or non-finite number becomes a tag. Nested objects join with `/`. Strings, booleans, nulls, and arrays are skipped. Accept bare `NaN`, `Infinity`, and `-Infinity`.
3. A broken line adds one to `bad_lines`, and parsing continues.
4. CSV: the first row is the header, with the same step and wall names. An empty cell means "no point", because Lightning leaves most cells empty.
5. `trainer_state.json`: each `log_history` entry is one row, with `step` as the step. Hugging Face rewrites this file, so a change means reload the run.
6. `config.yaml`: W&B wraps values as `{desc, value}`, so unwrap `value` and skip `_wandb`. Nested keys join with `.`.
7. A run directory holding several formats merges them into one `RunData`. If a tfevents file and a text file define the same tag, tfevents wins and the text column is dropped.

### 4.4 Semantics: smoothing and column extents
1. **Smooth first, then reduce.** EMA runs over every raw point in file order.
2. EMA is TensorBoard's: `last = 0; k = 0`. For each finite `y`: `last = last * w + (1 - w) * y; k += 1; out = last / (w == 1 ? 1 : 1 - w^k)`. Non-finite values pass through and leave the state alone. A constant series returns unchanged. State is `f64`, output is `f32`.
3. **Four curves at once.** Each EMA step waits for the previous one, so one curve cannot use the full core. `curves_update` takes curves four at a time and runs the EMA in two `f64x2` lanes when the four have equal length and are all finite. Otherwise it calls `ema`. Both must agree within a relative 1e-6.
4. **No pyramid.** Scanning every visible point costs 0.4 ms for 4 million points and 1.3 ms for 20 million, on 10 threads. The min/max pyramid is removed, along with its append and purge logic.
5. **Extents.** For column `x`, `envelope` returns the lowest and highest value the straight-line curve reaches inside `[x, x + 1)`, in y-axis units. That covers every point in the column and the interpolated values at both column borders, so neighboring columns always connect. On a log axis, take `log10` first.
6. **Two code paths, one answer.** When `Series.stride()` is `.Some` on the step axis, compute each column's index range directly and use `f32x4` min and max. Otherwise walk the segments in file order, which also handles unsorted series. A test must show that both paths agree.
7. NaN, infinity, and values at or below 0 on a log axis break the line. NaN and infinity also go in `bad_x`.
8. When exactly one point is visible, widen it to 7 columns, so it shows as a dot.
9. `smooth` is recomputed only when the series `rev` or the weight changed. A weight of 0 uses `vals` directly.
10. Claim allowed: "keeps every per-column minimum and maximum".
11. Relative time is hours since the series' first point. If every wall time is equal, the UI disables Relative and Wall.

### 4.5 Semantics: raster
The prototype is `docs/probes/pipeline.blood.txt` (`paint`, `rows`, `Tile.draw`, `fill`, `edge`, `mix`). Its output is byte-identical to drawing the runs back to front.

1. **Blocks.** The tile is split into blocks of 16 columns. Each block is stored column by column, so a vertical span is contiguous memory and stays in the L1 cache. One task paints one block. A second parallel pass copies the blocks to row order in 4x4 groups.
2. **Pixel span.** `top = (y_top - highest) / y_per_px - half_width` and `bottom = (y_top - lowest) / y_per_px + half_width`, clamped to the tile. Copy the 16 columns of every run into `Block.near` first, so the loop reads memory in order.
3. **Opaque lines, front to back.** `cov` has one bit per pixel in the column. A span fills only its uncovered pixels, so a hidden span costs a few word tests. This is why tall noise costs no more than flat curves.
4. **Soft ends.** The top and bottom pixel of a span is partly covered. Push it to `edges` if it is still uncovered, and blend the list in reverse order at the end.
5. **Ghosts.** Add `(b, g, r, 1)` at a span's top row in `acc` and subtract it below its bottom row. One running sum down the column then gives, at each pixel, how many ghosts cover it and their average color. Opacity is `1 - 0.78^n`. The cost does not depend on span height. One ghost looks exactly like a 22% blend; several blend by average color, in no particular order.
6. Order inside a column: opaque spans, then background, grid, and ghosts on uncovered pixels, then edges.
7. `bad_x` columns get an opaque mark 3 columns wide in the bottom 8 rows.
8. After `resize`, `draw` allocates nothing.
9. There is no text, crosshair, hover dot, or zoom box here. The UI draws them, so hovering never rasterizes.
10. Known limit: a steep line is about 1 pixel wide and gets stair steps, because only vertical ends are softened.

---

## 5. Frozen app contract: `app/types.blood`

This is `docs/wave05/app/types.blood`, copied verbatim. `RunStore` moved to the core contract, so this file compiles from the first commit.

```blood
/// Wave 0.5 frozen app contract. Owned by the coordinator; no ticket may edit this file.
namespace tensorblood

@derive(Eq, Show)
pub enum Mode { Window, Render { png: str, frames: u64, sweep: bool }, Bench, DumpSummary }

@derive(Eq, Show)
pub struct Opts { pub dir: str, pub mode: Mode = .Window, pub crc: tb_core.Crc = .Verify, pub width: f32 = 1440.0, pub height: f32 = 900.0, pub workers: u64 = 0 }

@derive(Eq, Show)
pub struct Usage { pub msg: str }

/// One run directory: its display name relative to the root, and its files in byte order of name.
pub struct RunDir { pub name: str, pub path: str, pub files: Vec<str> = [] }

/// How far one file has been read. `ino`, `dev` and `len` detect replacement and truncation.
pub struct FileCursor {
    pub path: str
    pub kind: tb_core.FileKind
    pub off: u64 = 0
    pub len: u64 = 0
    pub ino: u64 = 0
    pub dev: u64 = 0
    pub mtime_ns: i64 = 0
    pub corrupt: bool = false
    pub line: tb_core.LineState = tb_core.LineState {}
}

/// What a loader task moves to the UI thread.
pub struct RunLoad { pub run: tb_core.RunId, pub data: tb_core.RunData, pub files: Vec<FileCursor> = [] }

@derive(Copy, Eq, Show)
pub enum Tab { Scalars, HParams }

@derive(Eq)
pub enum Msg {
    Filter { text: str }
    FilterFocus
    ToggleRun { run: tb_core.RunId }
    SoloRun { run: tb_core.RunId }
    AllRuns { on: bool }
    Smooth { w: f32 }
    SetX { axis: tb_core.XAxis }
    SetY { scale: tb_core.YScale }
    SetTab { tab: Tab }
    Expand { tag: Option<tb_core.TagId> }
    ScrollTiles { rows: i64 }
    Hover { tile: u32, x: f32, y: f32 }
    HoverEnd
    DragStart { tile: u32, x: f32, y: f32, pan: bool }
    DragMove { tile: u32, x: f32, y: f32 }
    DragEnd { tile: u32, x: f32, y: f32 }
    DragCancel
    ZoomAt { tile: u32, x: f32, y: f32, dy: f32 }
    ResetZoom
    Quit
}

/// A plot rectangle in points, relative to the window. `slot` is 1-based and names the `ui.ExternalSlot`.
@derive(Copy, Eq, Show)
pub struct TileRect { pub x: f32, pub y: f32, pub w: f32, pub h: f32, pub slot: u32 }

/// Pointer position inside plot `tile` (an index into `App.tiles`), in points from its top left.
@derive(Copy, Eq, Show)
pub struct Hover { pub tile: u32, pub x: f32, pub y: f32 }
@derive(Copy, Eq, Show)
pub struct Drag { pub tile: u32, pub x0: f32, pub y0: f32, pub x1: f32, pub y1: f32, pub pan: bool }
@derive(Copy, Eq, Show)
pub struct Span { pub lo: f64, pub hi: f64 }

/// All UI state. `state.blood` is the only writer, except `store`, `files`, `loading`,
/// `uploaded`, `frame_us` and fitted `tile_views` y ranges, written between poll and step.
pub struct App {
    pub store: tb_core.RunStore = tb_core.RunStore.new()
    /// Indexed by `RunId.ix`.
    pub files: Vec<Vec<FileCursor>> = []
    pub win_w: f32 = 1440.0
    pub win_h: f32 = 900.0
    pub tab: Tab = .Scalars
    pub smooth: f32 = 0.6
    pub xaxis: tb_core.XAxis = .Step
    pub yscale: tb_core.YScale = .Linear
    pub filter: str = ""
    pub filter_ok: bool = true
    pub expanded: Option<tb_core.TagId> = .None
    pub first_row: u64 = 0
    /// Shared by every tile; `.None` fits the data.
    pub zoom_x: Option<Span> = .None
    /// Applies to `zoom_y_tag` only; other tiles fit y to the visible x range.
    pub zoom_y: Option<Span> = .None
    pub zoom_y_tag: tb_core.TagId = tb_core.TagId { ix: 0u32 }
    pub hover: Option<Hover> = .None
    pub drag: Option<Drag> = .None
    /// Written by `App.relayout`; equal lengths, one entry per visible tile, at most 12.
    pub tiles: Vec<TileRect> = []
    pub tile_tags: Vec<tb_core.TagId> = []
    /// `y0 > y1` asks for a fit to the visible data; `chart.blood` replaces it with the fitted range before `draw`.
    pub tile_views: Vec<tb_core.Viewport> = []
    /// Slots `1..=uploaded` hold pixels; `draw` shows a placeholder for the rest.
    pub uploaded: u32 = 0u32
    pub loading: u64 = 0
    pub frame_us: u64 = 0
    pub quit: bool = false
}
```

```blood
// app/cli.blood
pub fn parse_args(args: [str]) -> Opts fails { Usage }
pub fn dump_summary(s: tb_core.RunStore) needs { std.sys.Stdio }
pub fn bench(o: Opts) -> u8 needs { std.sys.Fs, std.sys.Stdio, std.tasks.Tasks }

// app/loader.blood
pub fn discover(root: str) -> Vec<RunDir> needs { std.sys.Fs } fails { std.sys.IoError }
pub fn load_run(run: tb_core.RunId, dir: RunDir, crc: tb_core.Crc) -> RunLoad needs { std.sys.Fs }
pub fn load_all(ch: std.sync.Channel<RunLoad>, dirs: Vec<RunDir>, crc: tb_core.Crc, workers: u64) needs { std.sys.Fs, std.tasks.Tasks }
pub fn load_sync(dirs: Vec<RunDir>, crc: tb_core.Crc, workers: u64) -> Vec<RunLoad> needs { std.sys.Fs, std.tasks.Tasks }

// app/watcher.blood
pub struct Tailed { pub bytes: u64, pub reset: bool, pub more: bool }
pub fn tail_run(mut files: Vec<FileCursor>, mut d: tb_core.RunData, crc: tb_core.Crc, budget: u64) -> Tailed needs { std.sys.Fs }

// app/state.blood
/// True: chart pixels are out of date.
pub fn App.apply(mut a: App, move m: Msg) -> bool
/// Fills `tiles`, `tile_tags` and `tile_views`.
pub fn App.relayout(mut a: App)
pub fn layout(w: f32, h: f32, tab: Tab, expanded: bool, tags: u64, first_row: u64) -> Vec<TileRect>

// app/view.blood
pub fn draw(a: App, mut v: ui.View<Msg>)
```

`chart.blood` and `main.blood` belong to one ticket, so their functions are not frozen.

### 5.1 Command line

```text
tensorblood [DIR] [--size WxH] [--workers N] [--no-crc]
tensorblood DIR --render-png OUT.png [--render-frames N] [--sweep]
tensorblood DIR --bench
tensorblood DIR --dump-summary
```

`--workers` defaults to 0, which means `Tasks.width()`.

Exit codes: 0 success, 2 bad arguments, 3 unreadable directory, 4 no usable GPU window, 5 a failed frame or upload. Results go to stdout, messages to stderr. Numbers that were not measured are `null`.

- `--dump-summary` prints one JSON object per series, sorted by run name bytes and then tag bytes: `{"run","tag","n","first_step","last_step","min_bits","max_bits","digest"}`. `min_bits` and `max_bits` are the `f32` bits of the finite extremes as 8 hex digits, or `null`. `digest` is the CRC32C, as 8 hex digits, over each point's `step` (i64 LE), `wall` (f64 LE), and `value` (f32 LE, every NaN written as `0x7fc00000`). A last line holds `{"stats":{...}}` with every `ParseStats` field.
- `--bench` prints one object: `{"runs","files","bytes","records","scalars","corrupt_files","crc","workers","discover_us","load_us","peak_rss_bytes"}`.
- `--render-png` prints one object: `{"px_w","px_h","charts","curves","points","frames","frame_us":{"p50","p95","p99","max"},"stage_us":{"raster","upload","present"}}`. With `--sweep`, every frame changes the x range, so every chart rasterizes and uploads. Timing starts before `apply` and ends after `present_offscreen`.
- The run name is the path relative to `DIR`, or `.` for `DIR` itself, as in TensorBoard.

---

## 6. Runtime design

### 6.1 Loading
1. `discover` walks the tree, sorts runs by name, and guards against symlink loops by `(dev, inode)`. `main` calls `reserve_run` for each, so `RunId` and color are the same on every launch, whatever order loading finishes in.
2. The unit of work is **one run directory**. The restart rules need a run's files in order, so a run is never split across tasks.
3. Start the largest runs first, so no long run finishes alone. Tasks read 1 MiB chunks and re-feed the unconsumed tail. (64 KiB was 40% slower; 4 MiB was 9% faster and used 26 MB more.) When a full buffer yields no complete record, double it, up to 1 GiB, then mark the file corrupt.
4. `load_all` moves each `RunLoad` through a bounded `Channel` to the window, which opens at once and fills in as runs arrive.
5. On quit: `ch.close()`, `Task.cancel(move t)`, then `Channel.release(move ch)`. Closing first releases any task waiting on a full channel. This was tested with the window quitting before it received anything.

### 6.2 Window loop

```blood
let ev = std.buf.filled<ui.engine.HostEvent>(32, ui.engine.HostEvent { kind: 0u32, mods: 0u32, a: 0, b: 0, t_ns: 0u64 })
while open && !a.quit {
    open = { let into: [ui.engine.HostEvent] = std.buf.slice_mut<ui.engine.HostEvent>(mut ev, 0u64, 32u64)
             sh.poll_inputs_with(wait_ms, mut into, mut w, mut a, ui.OutlineText {}, draw, on) }
    // 1. drain the channel: store.fill, files[run] = ..., loading -= 1
    // 2. tail live files within the time budget
    // 3. a.relayout(), then render_charts for charts whose inputs changed
    // 4. upload only those charts, set a.uploaded, w.invalidate()
    let kind = w.step_host_with(a, mut sh, draw)
    if !(kind is ui.engine.FrameKind.Idle) { sh.present(mut w, kind, w.wants_frame()) }
}
```

- `wait_ms` is 1 when there is work or `w.wants_frame_now()`, otherwise up to 100. An idle window must stay under 2% CPU (**target**).
- `on` is `fn(mut a: App, move m: Msg, move cmds: ui.Cmds<Msg>) -> ui.Cmds<Msg>` and returns `move cmds`.
- `draw` is pure. It never uploads, reads files, or rasterizes.
- `App` is large. Pass it by borrow. A `.clone()` of `App`, `RunStore`, `RunData`, or `Series` anywhere is a review failure.

### 6.3 Drawing a frame
A chart is dirty when its tag, size, scale, viewport, smoothing, visible runs, or any series `rev` changed. Hover and tooltips never make it dirty. For dirty charts:

1. `curves_update` runs once, over every curve of every dirty chart. One pass balances better than one pass per chart.
2. `fit_y` fills in any automatic y range.
3. **Stream the uploads.** A forked task draws the charts one after another, each across all cores, and sends each finished `Tile` through a `Channel`. The main thread uploads a chart while the workers draw the next one, then takes the tile back. Only the main thread may touch the window. The working loop is in `docs/probes/pipeline.blood.txt`.
4. **Ghosts off while moving.** During a pan or slider drag, draw lines only. Redraw once with ghosts 150 ms after the last change. Never apply this in `--render-png` without `--sweep`.

**Probe results,** whole frame including upload and a GPU-completed offscreen present, 100 frames, with other apps running:

| Charts (device pixels) | Runs x points | Pan, noisy lines, p50 / p99 | Slider drag, p50 / p99 | Lines and all ghosts, p50 / p99 |
|---|---|---|---|---|
| 4 x 1040x732 | 100 x 10,000 (4M) | **3.7 / 4.8 ms** | **4.4 / 5.9 ms** | 6.8 / 12.1 ms |
| 4 x 1040x732 | 200 x 25,000 (20M) | 7.0 / 10.1 ms | 11.0 / 16.9 ms | 14.5 / 77 ms |
| 1 x 2200x1560 | 100 x 10,000 (1M) | 6.2 / 27.3 ms | 5.6 / 9.9 ms | 7.0 / 9.5 ms |
| 12 x 480x420 | 100 x 10,000 (12M) | 5.9 / 9.4 ms | 7.9 / 41.4 ms | 9.4 / 12.4 ms |

The 4 million point case fits in 8.3 ms with margin. The other rows meet it at p50 only while panning, and their p99 needs a re-measurement on an idle machine. Do not claim 120 FPS for 20 million visible points.

### 6.4 Live tailing
1. `stat` each file every 250 ms and re-discover the tree every 2 s. New runs load through the same path.
2. Read at most 256 KiB per frame, so parsing never blocks input. `Tailed.more` asks for another turn on the next frame.
3. A changed `(dev, ino)`, or `len < off`, resets the **whole run**: clear its `RunData` and every cursor, then read again. A changed `trainer_state.json` does the same.
4. A corrupt file is retried from the same offset only when its size or mtime changes.
5. After tailing, call `sync_tags`. The changed `rev` makes the affected curves recompute.

### 6.5 Interaction
- Drag zooms to a box, Shift-drag pans, wheel zooms x at the pointer, and double click resets.
- The x range is shared by every chart. Y fits the visible range, unless a box zoom set it for that chart.
- The tooltip lists at most 12 runs, nearest to the pointer first, and says how many more there are. Hover dots follow the same limit, which stays under the 256-stroke cap.
- More than 12 tags scroll by row. Slots belong to screen positions, so scrolling makes the visible charts dirty.
- The palette has 16 colors, so color alone cannot identify 100 runs. The hovered run draws last, at full opacity, and is named.

### 6.6 Memory
| 20 million points | Bytes per point | Peak memory after loading |
|---|---|---|
| v2: flat step, wall, value columns | 20 | 538 MB |
| Steps and walls shared between tags | 14 on PyTorch logs with 4 tags (walls differ, so only steps are shared) | not built |
| **v3: compact columns per series** | **8** | **244 MB** |

The window also keeps smoothed values for visible curves (4 bytes per point) and the chart pixels. Do not claim "lower memory than TensorBoard" until both are measured. TensorBoard keeps only a sample by default.

---

## 7. Benchmarks, parity, and proof

One command, `python bench/bench_vs_tensorboard.py`, produces every public number.

1. **Corpora:** medium, 100 runs x 10,000 steps x 4 tags (4 million points); stress, 200 x 25,000 x 4 (20 million). Written by TensorBoard's own writer classes. Report smooth and noisy variants separately.
2. **TensorBoard must keep every point.** `EventAccumulator` samples down to 10,000 scalars and 10 tensors per tag by default. Use `size_guidance={'scalars': 0, 'tensors': 0}`, and state that the default does less work.
3. **Fast loader.** On Linux x86_64, TensorBoard can use a Rust loader that its docs call far faster. The arm64 macOS package has no such binary, so this Mac runs the Python path. Say so beside every ingestion number.
4. **Cold start:** ours is spawn to `--render-png` exit, all runs loaded. TensorBoard's is spawn to its HTTP API returning every run and tag. A browser adds more, and the table must say it is excluded.
5. **Method:** at least 5 runs per number, report median and range, alternate the order, and state that the file cache is warm. Memory from `/usr/bin/time -l` for both.
6. **Parity is bit-exact.** Python computes the section 5.1 digest from TensorBoard's data and compares every field of every series. A tolerance of `1e-5` would accept a learning rate of `1e-6` read as 0.
7. **The corpus seed is random at verification time** and is printed, so no expected value can be written into the code.
8. **Negative controls, all required:** flip one payload byte and the digest must change with `corrupt_files` at 1; hide all runs and no curve-colored pixel remains; change the data and the image changes; a known flat line appears within 2 px of its predicted row.
9. **Network gate:** `nm -u tensorblood | grep -Ei 'socket|connect|getaddrinfo|CFNetwork|NSURLSession|nw_'` prints nothing, and both manifests lack `.Net`.
10. **Speed gate,** run alone on an idle machine: loading the stress corpus takes at most 250 ms and 300 MB, and `--sweep` on the noisy medium corpus has p99 under 8.3 ms.
11. **Idle and leak check:** 60 s of tailing with no change adds no heap growth.

---

## 8. Answers to the draft's open questions

1. **One texture or many?** One per visible chart. With every chart changed the cost is about the same. With one chart changed the frame takes 1.2 ms instead of 3.1 ms.
2. **Input and polling?** `on_input` plus the owned loop in section 6.2.
3. **tfevents edge cases?** Section 4.2.
4. **Ownership and traps?** Sections 2.4, 2.5, and 6.2. Tags stay raw bytes in the store, and `std.text.from_utf8_lossy` runs only for display and JSON.
5. **Capabilities?** The list compiles with parallel loading, files, textures, and headless rendering, without `.Net`.

## 9. Not verified yet
- On-screen frame pacing. Every measurement so far is offscreen.
- Windows and Linux builds, uploads, and headless mode.
- The probe scanner's values against TensorBoard. It matched on point counts and checksums only. The parity script covers values.
- Speeds with a cold file cache, and TensorBoard's start time on a large directory.
