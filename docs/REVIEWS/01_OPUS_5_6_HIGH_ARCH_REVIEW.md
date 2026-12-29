# Review #1: architecture, APIs, and correctness

**Reviewer:** Opus 5.6 High. **Date:** 2026-12-29 IST. **Scope:** `docs/SYSTEM_DESIGN.md` and `docs/WAVE_PLAN.md`, draft v1.

**Verdict:** the idea works on Blood 0.0.25, and the draft would have failed in several places. Both documents are fixed. Two decisions remain before Wave 1: who merges (the founder's rule says only the founder), and whether `Series` should share step and time columns (Review #2).

**How it was checked:** probes compiled with `--opt 3` and run on an M4 Mac, the `v0.0.25` source at the locked commit, and TensorBoard 2.22.0 run on generated files. No product code was written, and nothing was committed.

---

## Blockers fixed

| # | Draft said | What is true | Fix |
|---|---|---|---|
| 1 | Run the UI through `ui.app.run` and upload textures | `ui.app.run` never exposes the window, so uploading is impossible | The app owns its loop; `ui.app` removed |
| 2 | Render headless with `ui.Window.headless` | It has no GPU, and uploads and reads silently do nothing | `ui.SurfaceMode.Headless {}` |
| 3 | Flags `--headless-render` and `--frames` | The native UI host reads those same flags from the process and changes behavior | Renamed to `--render-png` and `--render-frames`; host flags rejected |
| 4 | Parity within `1e-5` | A learning rate of `1e-6` read as 0 would pass | Bit-exact digest over every point |
| 5 | Compare with `EventAccumulator` | It samples to 10,000 scalars and 10 tensors per tag by default | `size_guidance` of 0 |
| 6 | Load files in parallel | Restart rules need one run's files in order | One task per run |
| 7 | T1A owns `types.blood`, which is also frozen | One builder could change everyone's contract | Coordinator owns it |
| 8 | Builders work side by side | One syntax error stops every test in the workspace | One worktree per ticket |
| 9 | Coordinator integrates each wave | The founder's rule bans that, and the repository has no first commit | Raised as a founder decision |

## Correctness flaws fixed

1. **Restarts were missing.** Version 2 files keep out-of-order steps, `SessionLog.START` purges every tag, and older files purge per tag. All three were reproduced in TensorBoard.
2. **Series can be unsorted,** which breaks binary search. Added sorted flags and a scan path.
3. **Smoothing order was unspecified.** Smoothing after downsampling gives wrong curves. EMA now runs first.
4. **Metadata comes only with a tag's first value.** Without remembering it, histograms could be read as scalars.
5. **A corrupt record** stops TensorBoard at that point. We now match that and show it.
6. **The length CRC** is checked before the length is used, and the bounds check cannot overflow.
7. **PyTorch hparams** live inside tfevents files. The draft read only YAML and JSON.
8. **Relative time** is hours since the series' first point. The draft used seconds since the run's start.
9. **Python writes bare `NaN`** in JSON, which `std.json` rejects.
10. **Translucent lines** darkened at every joint. Each pixel now blends once per stroke.
11. **The crosshair was in the texture,** so every mouse move would rasterize. It is now a UI overlay.
12. **`upload_image` is RGBA** and tiles are BGRA, so the draft's fallback would swap red and blue.

## Claims corrected

| Draft | Measured or checked |
|---|---|
| TensorBoard is 400 to 600 MB | 93 MB alone; 668 MB with PyTorch |
| 5 to 10 s cold start | 0.79 to 0.94 s on a small directory |
| W&B drop-in | Current W&B writes a binary `.wandb` file, which the MVP does not read |
| 100+ runs at 120 FPS | Possible for smooth curves. A spike took 15 ms for very noisy ones, before upload |
| Frame time under 1 ms at any size | True of panning at best. A slider change is O(points) |
| Pixel-identical downsampling | Unproven for anti-aliased lines. Per-column extremes are kept |
| Network forbidden by the compiler | True of Blood code. The UI host is native code, so a symbol check was added |

## Sabotage paths closed

- **Stubs and skipped tests:** a grep gate, and `picked > 0`, `skipped=0`, `refused=0`.
- **Hardcoded results:** a random corpus seed at verification time.
- **Tests written to match wrong code:** hidden tests, plus breaking a line to see whether tests notice.
- **Fake frames:** a failed present returns 0 and fails the run, and pixels are checked against a predicted position.
- **A parity check that cannot fail:** negative controls that must fail.
- **Typed-in benchmark numbers:** the script writes the table, and unmeasured values are `null`.

---

## Verified API signatures (Blood 0.0.25)

```blood
// Window and frames
ui.Window.open(w, h, title: str, theme, mode)                 // .Dark; ui.SurfaceMode.Standard {} or .Headless {}
Window.is_open() -> bool;  Window.close();  Window.has_cap(ui.CAP_EXTERNAL_TEX) -> bool
Window.poll_inputs_with(wait_ms: u64, mut [ui.engine.HostEvent], mut scene, mut app, ui.OutlineText {}, draw, on) -> bool
ui.Scene.open<Msg>(cap: u64, w, h)
Scene.step_host_with(app, mut window, draw) -> ui.engine.FrameKind
Scene.invalidate();  Scene.wants_frame() -> bool;  Scene.wants_frame_now() -> bool
Window.present(mut scene, kind, active: bool)
Window.present_offscreen(mut scene, kind, active: bool) -> u64      // 0 means failed
Window.pixel_size() -> ui.PixelSize;  Window.read_pixels(mut [u8]) -> u64;  Window.screenshot(path: str) -> bool

// Textures
ui.MAX_EXTERNAL = 64;  ui.ExternalSlot.new(n: u32) -> Option<ui.ExternalSlot>   // from 1
Window.upload_external(slot, pixels: [u8], w: u64, h: u64, .Bgra8) -> bool
ui.ImageId.external(slot) -> ui.ImageId;  View.image(key, ui.Size { w, h }, image)

// Input
View.on_input(send: |move ui.InputEvent| -> ui.Reply<Msg>)          // after the container closes
View.canvas(key, ui.Size { w, h }) { mut c, _ => ... }              // 256 strokes, 128 triangles

// Data
std.hash.crc32c(d: [u8]) -> u32
std.sys.Fs.open(path, .Read) -> std.os.Fd;  Fs.read_at(fd, at, len, mut bytes) -> u64
Fs.stat(path) -> std.sys.Stat;  Fs.list(dir) -> Vec<std.sys.DirEntry>;  Fs.close(move fd)
regex.Matcher.compile(p: str, regex.CompileOptions { budget: .Runtime });  regex.is_match(m, s: str) -> bool
yaml.parse_bytes(input: [u8]) -> yaml.Doc fails { yaml.Error }
csv.Cursor.next_row(mut c, data: [u8], opts, mut spans) -> Option<csv.Row> fails { csv.Error }
std.text.from_utf8_lossy(bytes: [u8]) -> str

// Tasks
std.tasks.for_n_unordered(n, max_concurrency, f: u64 -> ()) needs { Tasks }
std.tasks.for_n_bounded(n, max_concurrency, f: u64 -> T) -> Vec<T> needs { Tasks }
std.tasks.par_for_chunks_mut(mut items: [T], chunk_len, f: (u64, mut [T]) -> ()) needs { Tasks }
std.tasks.Task.cancel(move t) needs { Tasks }
std.sync.Channel.new(cap);  .send(move x) -> Result;  .try_recv() -> Result;  .close();  Channel.release(move ch)
std.perf.now_ns() -> u64;  std.perf.peak_rss_bytes() -> Option<u64>
```

## Not verified
- On-screen frame pacing, and anything on Windows or Linux.
- Parser speed, memory, and timings on the 4 and 20 million point corpora.
- TensorBoard's start time with a cold file cache or a large directory.
- `.wandb` support, which was researched in W&B's documentation only.
