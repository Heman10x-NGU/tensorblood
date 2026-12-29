# `tensorblood`: wave plan and tickets (v3, locked after Review #2)

**Date:** 2026-12-29 IST
**Read first:** [SYSTEM_DESIGN.md](SYSTEM_DESIGN.md). It holds the frozen contracts, and this file holds the order, ownership, and gates.

| Role | Who | Job |
|---|---|---|
| Coordinator | Main session | Owns the frozen files, writes hidden tests, runs every gate, commits accepted work to `build/mvp` |
| Builders | Opus 5.6 Medium | One ticket each, in its own detached git worktree |
| Final audit | Opus 5.6 High, fresh session | Wave 2 |

## Shape of the build

Every contract compiles today, stubs included, so **all eight tickets start at once**. The v2 plan had three waves with a stop after each. This plan has one wave with rolling integration, then one audit.

```text
Wave 0.5  coordinator: paste docs/wave05, check, commit
Wave 1    T1A tfevents ─┐
          T1B formats ──┤
          T1C store + curves ─┐
          T1D raster ─────────┼─> T1G charts + window ─┐
          T1F state + view ───┘                        ├─> Wave 2: audit, parity, speed gate
          T1E command line + loader ── T1H live tailing┤
          T1I corpus + benchmark (Python only) ────────┘
```

The critical path is T1C or T1D, then the end of T1G, then the audit. T1E and T1H need T1A and T1B only for their last tests.

---

## Integration without merging

The coordinator's brief says the founder approved autonomous integration for this private repository. The founder's own global rules say that no agent ever merges, that this applies to every project, and that nothing said in the moment overrides it. A relayed message cannot settle that conflict, so this plan never needs a merge, and it costs no time:

1. The first commit goes on a feature branch, `build/mvp`. No agent creates, commits to, or pushes `main`.
2. Builders work in **detached** worktrees and make no commits or branches. They hand over a diff.
3. After a ticket passes its gate, the coordinator applies the diff to `build/mvp` and commits it. File ownership is disjoint, so diffs cannot conflict.
4. At the end, the founder reviews `build/mvp` and lands it on `main`. That is the only founder step, and nothing waits for it.

---

## Rules for every ticket

1. **Toolchain:** `export PATH=$HOME/.blood/toolchains/v0.0.25:$PATH`, and `blood --version` must report 0.0.25.
2. **Edit only the files your ticket owns.** The coordinator owns both `types.blood` files, `core/lib.blood`, every `package.blood`, `workspace.blood`, `package.lock`, and `docs/`. If a contract is wrong, stop and report it.
3. **Prefix every private function, struct, constant, and test name** with your file's prefix (design section 3). Two files with the same private name compile alone and break together.
4. **Use the frozen names and signatures exactly.** Look up library APIs with `blood show <name>` and `blood map '<namespace>' --sig`, and never guess.
5. **Work in a tight loop:** `blood check` (0.05 to 3 s), then `blood test core/<file>.blood`. Do not build the app unless your ticket needs it.
6. **Do not judge speed.** Other builders share the CPU. The coordinator measures on an idle machine.
7. **Banned, and checked by the gate:**
   - a stub, a `TODO`, a placeholder return, or `@skip`
   - weakening, deleting, or editing a test to make it pass
   - an expected output, corpus size, seed, file name, or benchmark number written into product code
   - detecting a test, benchmark, or headless run in order to behave differently
   - swallowing an error without counting it in `ParseStats` or reporting it
   - sampling, truncating, or skipping points without the design doc saying so
   - cloning `App`, `RunStore`, `RunData`, `Series`, or a file buffer
   - `.Net`, new dependencies, new FFI, or `@overflow(wrap)` outside pixel math, CRC masking, and the scanner functions that compare lengths by subtraction
8. **Report with real output:** the commands, their full output, `git diff --stat`, and a list of what you did not test. "Should work" counts as a failure.

### Worktrees need no cache work
Dependencies live once in `~/.cache/blood/v1/pkgs`. A new worktree downloads nothing, and its first `blood check` took 2.6 s. Four new worktrees checking and building at the same time took 22 s. Do not copy or symlink any `.blood` folder.

```sh
git worktree add --detach ../tb-<id> build/mvp     # start
git stash -u && git checkout --detach build/mvp && git stash pop   # pick up accepted tickets
git add -N . && git diff --binary > ../<id>.patch  # hand over
```

### The gate, run by the coordinator per ticket
In a fresh detached worktree of `build/mvp`, with only that patch applied:

```sh
git diff --name-only                               # only files the ticket owns
grep -nE 'TODO|FIXME|STUB|@skip' <owned files>     # nothing
blood check
blood test core/<file>.blood                       # exit 0, picked > 0, skipped=0, refused=0
```

1. Run the **hidden tests**. The coordinator writes them during Wave 1, from the design doc, before opening any builder's code. They stay outside the repository and are never shown.
2. Break one line of the ticket's core logic and confirm that the ticket's own tests catch it.
3. Apply the patch to `build/mvp`, commit, then run `blood check` and the full `blood test` on a clean checkout of that commit. This catches name clashes.
4. If a ticket fails twice, give it to a fresh Opus 5.6 High builder with the failure output.

---

## Wave 0.5: freeze contracts (coordinator, one commit)

```sh
git switch -c build/mvp
cp -R docs/wave05/core docs/wave05/app docs/wave05/package.lock .
blood check && blood test                          # expect 4 passed, refused=0
blood build tensorblood.main --opt 3 --lto thin -o tensorblood
git add -A && git commit
```

Then confirm that `git status` is clean, create the worktrees, and launch all eight tickets in one message.

---

## Wave 1: eight tickets, all at once

Opus 5.6 Medium is enough for every ticket, because each hard one has a measured prototype or a brute-force check to test against. T1C, T1D, and T1G carry the most risk.

### T1A: tfevents parser
**Owns:** `core/tfevents.blood`, `core/tfevents_tests.blood`. **Spec:** section 4.2. **Start from:** `docs/probes/ingest.blood.txt`.

**Tests must include:**
- The 77-byte golden file gives tag `l`, step 0, value bits 0, wall 1000.0.
- That file fed in two parts, split at **every** byte position, gives the same `RunData`.
- One flipped payload byte gives `Corrupt` at that record. One flipped length byte gives `Corrupt` in both CRC modes. A length of `0xFFFFFFFFFFFFFFFF` does not trap.
- Every length field inside a payload set to a huge varint gives `Corrupt` with no trap.
- Each accepted `TensorProto` dtype, through `tensor_content` and through typed fields, packed and unpacked.
- A tag whose metadata comes only with its first value, and a `histograms` tensor that is skipped and counted.
- The three restart cases: version 2 without `START` keeps out-of-order steps, `START` purges every tag, and version 1 purges only the event's tags.
- `-0.0`, NaN, and infinity keep their bits, except that NaN payloads may change.
- PyTorch hparams with number, string, and bool values.

### T1B: text formats
**Owns:** `core/formats.blood`, `core/formats_tests.blood`. **Spec:** section 4.3.

**Tests must include:** W&B, TRL, and plain JSONL lines; bare `NaN` and `Infinity`; nested objects; a broken line in the middle; an unterminated tail with `eof` false and then true; CRLF; a quoted CSV cell holding a comma; empty Lightning cells; `trainer_state.json` with train and eval rows; W&B `{desc, value}` YAML; `1e-6` and `1E+5`; a UTF-8 tag; and a chunk split at every byte of a two-line file.

### T1C: store and curves
**Owns:** `core/store.blood`, `core/curves.blood`, and their `_tests` files. **Spec:** sections 4.1 and 4.4. **Start from:** `ema4` and `env_scan` in `docs/probes/pipeline.blood.txt`.

**Guardrail:** write the slow, obvious `envelope` first. Write the fast path second, and test it against the slow one on random input.

**Tests must include:**
- `ema` against a direct reference loop, with NaN in the middle, `w` of 0, 0.6, and 0.999, and a constant series. The four-lane version agrees within a relative 1e-6.
- `envelope` against brute force on 1,000 random series and viewports: regular and irregular steps, unsorted and duplicate steps, more points than columns and fewer, one point, no points, all NaN, and zero-width ranges.
- Log scale with zero and negative values. `to_px` and `from_px` round-trip.
- A purge or an append changes the next `curves_update`; an unchanged series does not recompute smoothing.
- An invalid regex returns false and keeps the old filter. `hparam_diff` treats a missing key as different.

### T1D: rasterizer
**Owns:** `core/raster.blood`, `core/raster_tests.blood`. **Spec:** section 4.5. **Start from:** `docs/probes/pipeline.blood.txt`.

**Guardrail:** the test file holds a simple rasterizer that paints runs back to front, one pixel at a time. The product must match it **byte for byte** for lines without ghosts, on 200 random charts.

**Tests must include:** widths of 1, 15, 16, 17, and 100 and heights of 1, 63, 64, 65, and 130; extents at `±1e9`, NaN, and empty columns; one ghost equal to a 22% blend, within 1 per channel; ghost opacity of `1 - 0.78^n` for overlapping ghosts; `front` order deciding which run is on top; a 0x0 tile; alpha at 255 everywhere; the same bytes with 1 and 8 workers; and no heap allocation in a warm `draw` with one worker.

### T1E: command line and loading
**Owns:** `app/cli.blood`, `app/loader.blood`, and their `_tests` files. **Spec:** sections 5.1 and 6.1.

**Must prove:** the same summary with 1 and 8 workers; a symlink loop ends; an unreadable file is reported while the others load; quitting during a load exits within 1 s; the forbidden host flags are rejected. Write `discover`, `parse_args`, and the digest first, since they need no parser. Pick up T1A and T1B for the rest.

### T1H: live tailing
**Owns:** `app/watcher.blood`, `app/watcher_tests.blood`. **Spec:** section 6.4.

**Must prove:** tailing a file written in random-sized pieces ends with the same points as a full load; truncating, replacing, and appending each work; a corrupt file is retried only after it changes; the byte budget holds.

### T1F: state and view
**Owns:** `app/state.blood`, `app/view.blood`, `app/state_tests.blood`. **Spec:** section 6.5, layout, tooltips, sidebar, hparams tab.

**Must prove,** with pure tests on `apply` and `layout`: tiles never overlap or leave the window from 640x400 to 3840x2160; plot sizes are whole device pixels at 2x; zoom keeps the x value under the pointer; `DragCancel` changes nothing; `Hover` returns false; only `Msg`s that change pixels return true.

### T1G: charts and window
**Owns:** `app/chart.blood`, `app/main.blood`, `app/chart_tests.blood`. **Spec:** sections 6.2 and 6.3, textures, `--render-png`. **Start from:** the frame loop in `docs/probes/pipeline.blood.txt`.

Write the window loop and the streaming upload against the stubs, then pick up T1C, T1D, T1E, and T1F as they land. This ticket lands last.

**Must prove,** with real `SurfaceMode.Headless` renders: every upload returns true and every present returns above 0; a flat line lands within 2 px of its predicted row; hiding all runs removes all curve-colored pixels; hovering uploads nothing; changing one chart uploads one chart; ghosts return after a drag ends. Render the final PNG and open it.

### T1I: corpus and benchmark
**Owns:** `bench/*`. **Spec:** section 7, against the section 5.1 command-line contract. No Blood code.

**Must prove:** the corpus loads in TensorBoard; the parity script **fails** on each negative control in section 7, using a Python-only reader until T1E lands; no number in `bench/README.md` was typed by hand.

**Corpus speed:** call TensorBoard's `RecordWriter` directly, as in `docs/probes/gen_corpus.py.txt`. It wrote 20 million points in 68 s. `SummaryWriter` took 61 s for 4 million, because its worker threads fight over a lock. Cache the corpora outside the worktrees, and use a small random-seed corpus for each parity run.

**Wave 1 exit:** zero stubs, the full `blood test` passes on a clean checkout of `build/mvp`, and the coordinator has looked at the PNG.

---

## Wave 2: audit and real numbers

Stop every builder first, so the machine is idle.

| Ticket | Scope |
|---|---|
| **T2A: audit and benchmark** (Opus 5.6 High, fresh) | From a fresh clone of the `build/mvp` commit: `blood test --release`, parity with a new random seed, negative controls, the `nm` network gate, the speed gate (design section 7, item 10), the full benchmark table, the 60 s idle check, and an on-screen pan test. Every **target** and **probe** number becomes a measured number or is removed |
| **T2B: Windows** (optional, ASUS TUF) | See below. Never blocks T2A |

If the speed gate fails, fix the slowest stage in the `stage_us` output and run it again. Do not change the budget.

---

## The ASUS TUF

**Not needed for the build.** Every launch claim is about the M4 Mac, every gate runs on it, and compile time is seconds. The slow part is builders thinking, and a second machine does not speed that up. It would add setup: `blood toolchain install` does not work on Windows, so the compiler, Clang 16 or later, and access to the private repository must be set up by hand.

**Optional last step,** after T2A passes. The machine is linked and reachable through T3:
1. The coordinator pushes `build/mvp`, if the founder has approved pushing.
2. The ASUS agent unpacks `blood-0.0.25-windows-x86_64.zip`, checks its SHA-256 against the release's `SHA256SUMS.txt`, and fetches `origin/build/mvp`.
3. It builds, runs `--dump-summary` on the same corpus and compares digests with the Mac, renders headless, and runs TensorBoard for a baseline.
4. It adds only `bench/windows-results.json`, on the branch `bench/windows`. No other ticket touches that file, so nothing can conflict.

Without this step, the launch text says "macOS, Apple silicon" and does not mention Windows.
