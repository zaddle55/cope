# cope/

Research code for bidirectional context decisions between an agent Harness and an
inference Engine. The design is `outputs/Harness-Engine-Context-Proposal.md` (v0.3), and the
experiment plan is `outputs/Harness-Engine-Experiment-Outline.md`.

- **H2E**: the Harness reports branch events and, when a branch starts waiting for a tool, its
  replaceable spans and return forecast. The Engine uses these to choose what to evict and
  when to admit new sessions.
- **E2H**: after a tool returns and before the next submit, the Engine reports the reusable
  prefix `h` and a block budget `b`. The Harness uses these to choose the next history under
  `d_a >= h`.

Code conventions follow `hear/STYLE.md` (frozen dataclasses, pure logic separate from the
engine, units in names, provenance rules for runs). Run everything from the workspace root.

## Layout

| Path | Holds | Owner |
|---|---|---|
| `cope/protocol.py` | H2E / E2H / base message dataclasses (proposal §2) | Rei |
| `cope/kv.py` | Block arithmetic and the segment model of a history | Rei |
| `cope/policy/harness.py` | Candidate enumeration under `d_a >= h`, estimate `H_a, U_a, N_a, J(a)` (§3.1) | Rei |
| `cope/policy/engine.py` | LRU and informed eviction, reserve, budget, admission (§3.2) | Rei |
| `cope/sim/replay.py` | Stage-A controlled event replay with capacity and prefix checks (§4.2); `Flags.plan` selects the single-plan comparator | Rei |
| `cope/sim/scenarios.py` | Hand-checkable scenarios; `section1_example()` is the §1 example | Rei |
| `cope/tests/` | pytest tests for the pure logic | Rei |
| `cope/bench/` | Token replay, vLLM 0.11.2 V1 adapter (`v1.py`), live runs, goodput / JCT / CRR; see `cope/bench/README.md` | Asuka |
| `cope/data/` | SWE-bench Verified and HotpotQA inputs (ignored by git) | Asuka |

## Checks

```bash
cope/.venv/bin/python -m pytest -q cope/tests cope/bench
cope/.venv/bin/python -m compileall -q cope/protocol.py cope/kv.py cope/policy cope/sim cope/bench
```

`cope/tests/test_replay.py` reproduces the proposal's §1 four-group table: recomputed old
history is 2,000 / 2,000 / 2,000 / 500 tokens for groups 00 / 10 / 01 / 11.

It also checks the single-plan comparator (simulation only; the GPU batch keeps four
groups). The plan is fixed before `h` is known and the Engine applies it only if
`h <= d_a`, otherwise the original is submitted. With H2E, A's recomputed tokens are:

| A returns to | plan {X, Y} (`all`) | plan {Y} (`last`) | E2H (11) |
|---|---|---|---|
| h = 10,000 (demand 2,000) | 2,000 (plan dropped) | 500 | 500 |
| h = 8,000 (demand 4,000) | 1,000 | 2,500 | 1,000 |

## Known simplifications

- Single-round `J(a)`: the future-rounds term is omitted until the development set can
  estimate it (proposal §3.1 allows reporting the single-round version first).
- The return forecast is a uniform window; `P(still needs)` is 1 if any further LLM call is
  predicted, else 0. The reserve counts a branch in full once its return probability within
  the window reaches 0.5, instead of a sampled quantile.
- The replay keeps segment-granular KV, uses the free pool as `b`, and does not model
  admission or stale-feedback renegotiation (§3.3) yet.
