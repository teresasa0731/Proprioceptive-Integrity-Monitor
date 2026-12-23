# ver3.1 core cleanup report

Status: **CORE PASS — gates 1--5 passed.  Tool migration is deliberately
separated from this core commit; no stage-2 evaluation was performed.**

## Stage 0 — PASS

- Nested-repository annotated tag `ver3-asrun` points to commit
  `393b543eb86ed54fadfeafdc29903c78158f38df`.
- The committed as-run package and byte-identical ignored frozen artifacts are
  archived at `archive/ours_history/ours_ver3_asrun/`.
- Reapplying the archived alarm implementation to frozen score caches produced
  threshold `10.04458194014507`, Normal-Test 5 events in
  3.999666666673618 h, and 629/745 injection detections.
- The prospective uncommitted touchdown-reset code was deliberately excluded
  from the as-run tag.  Recoverable worktree remnants were moved to
  `archive/ours_history/ours_ver3_prefreeze_worktree_extras/` rather than
  deleted.

## Stage 1 work completed before the failed gate

The live package was reorganized into `config`, `model`, `relations`,
`contact`, `scoring`, `decision`, `pipeline`, `checks`, and `docs`.  The old
tracked implementation was removed from the live package after its archive was
created.  The prospective artifacts use the registered P5-only soft refit and
tail rebuild, with public component names `p1.*` through `p6.*`.

Numerical gates executed before stopping:

| Gate | Result |
|---|---|
| Three Normal-Train replay episodes | PASS: mode posterior and P1--P5 agree at atol 1e-12; P6 hashes exactly match the frozen closure overlays |
| P5 corrected reference | PASS: raw P5 agrees with the registered corrected train banks |
| Soft/tail parameters | PASS: non-P5 parameters equal as-run; P5 equals the registered candidate; non-P5 tail references are bitwise unchanged |
| Calibration | PASS: threshold 10.044581940145083, 10 events / 3.999666666673618 h |
| Registered positive controls | PASS: tau-knee 6/6; q-ankle 0/6 |
| `checks/equivalence.py` | PASS for seeds 4200, 4201, 4202 |
| `checks/preflight.py` | PASS: artifact hashes, 100-Hz grids, zero-phase scan, replay equivalence |
| Main-package forbidden-content scan | PASS for source files |
| External script migration | Deferred to a separate, source-driven tools commit |

The complete failing-file list was produced by scanning Python sources for
retired imports, retired bank/overlay paths, and pre-ver3.1 component labels.

The failures include active entry points such as `tools/run_ours_ver3_scoring.py`,
`tools/evaluate_sensitivity_study.py`, `tools/evaluate_robustness_backfill.py`,
`tools/analyze_ours_ver3_transfer.py`,
`tools/build_transfer_recovery_curve_far.py`, and
`tools/run_baseline_lomo_far.py`, as well as historical diagnostic scripts.
Mechanical import substitution would not be a valid fix because many scripts
also depend on the removed bank schema and private detector methods.

## Commit boundary

The core package is committed separately from tool migration.  The 83-file
scan is an inventory input, not a core numerical failure: scripts not required
by thesis-number provenance will be archived, while retained entry points will
be replaced by the small `tools/v31/` interface.  No `PREREG_VER3_1.md` was
created, no ver3.1 test/injection result was read or generated, no
`report_thesis/test_ver3_1/` panel was run, and
`thesis/ntu-thesis/numbers/numbers.csv` was not changed.
