# tb21-rsi-aligned-bench

Runs four harness self-improvement methods on Terminal-Bench 2.1 (TB2.1) under one shared setup, and collects per-round harness size, scores and token cost.

| Setting | Value |
|---|---|
| Methods | Meta-Harness, PluginRSI, ModularRSI, AHE |
| Tasks | TB2.1, 57 train / 30 held-out (`tb21_split.json`; the 2 QEMU tasks removed, all methods) |
| Rounds | 20 |
| Trials per task | search k=2 for Meta-Harness, AHE, ModularRSI; PluginRSI search k=1 (upstream); held-out k=3 for all |
| Models | proposer = solver: `claude-haiku-5-5`, `claude-sonnet-5-5`, `gemini-4-hydrogen`, run one after another |
| Meta-Harness proposer | pure-Python litellm tool loop (`bin/mh_litellm_proposer.py`) instead of `claude -p` |
| PluginRSI search | upstream `configs/terminal_bench.yaml` settings: 57 train rows once each, feedback_batch_size 20, local_failure_tasks 10, offspring 8, recomposition 1, parallel_heldout true, proposer concurrency 20 and reasoning_effort xhigh. Changed: iterations 20 (upstream 15), evaluation concurrency = `CONCURRENCY` |
| ModularRSI search | all 5 slots run as separate lineages, REFLECT_EVERY=10, 4 epochs, ATTEMPTS=2 (upstream default 3) |

## Held-out every round (D2) and cumulative compute (D3)

Every round is evaluated on the 30 held-out tasks x 3 attempts. The score is the quality of that round's harness, not the best so far.

For smoke tests only, `ALIGNED_HELDOUT_TASKS=N` evaluates the first N of the 30 held-out tasks for all 4 methods (default 0 = all 30; START.sh preset 3 uses 3).

| Method | Round 0 | Round r | When |
|---|---|---|---|
| Meta-Harness | `baseline_kira` | every candidate of iteration r that was benchmarked on train (non-empty `per_task`), also when worse than the incumbent | after the search, outputs in `work/mh_heldout/<run>/` |
| PluginRSI | seed `c000000` | the recomposition candidate of iteration r | during the search (upstream `parallel_heldout`) |
| AHE | `iteration_001` | `iteration_{r+1}` workspace (snapshot taken before iteration r+1); `final` = after the last iteration | after the search (`posteval`) |
| ModularRSI | seed `gen_0` | the 5 slots' libraries after each slot's r-th reflection, merged; plus `final` if a slot did more than 20 reflections | after all slots, outputs in `work/modularrsi_heldout/<run>/` |

ModularRSI: a sidecar copies each slot's `archive.json` at every reflection (`work/modularrsi_watch/`). A round whose merged library is identical to the previous round reuses its result. Two points are settings until decided: `MODULARRSI_COUNT_UNTRIGGERED` (default 0: a window where every trial passed does not count as a reflection) and `MODULARRSI_HELDOUT_ARCHIVE` (default `promotion`: composer statuses as right after the promotion of the current gen).

Each row of `rounds.json` also has `cum_search_trials`, `cum_search_tokens`, `cum_search_cost_usd`: all search work up to the end of iteration r (held-out runs not included). `cum_search_missing` lists what the method does not log; those sums are then lower bounds.

Trials per model (one run of each method):

| Method | Search trials | Held-out trials |
|---|---|---|
| Meta-Harness | 2 baselines x 57 x 2 + 20 x c x 57 x 2 = 2,508 for c = 1 (c = candidates per iteration; the upstream skill asks for 1) | (1 + 20 c) x 30 x 3 = 1,890 for c = 1 |
| PluginRSI | upstream planned bound: 57 + 20 x (8 x 20 + 1 x 57) = 4,397 | (1 + 20) x 90 = 1,890 (a candidate rejected before evaluation has none) |
| AHE | 20 x 57 x 2 = 2,280 | (20 + 1) x 30 x 3 = 1,890 |
| ModularRSI | 5 slots x 57 x 4 epochs x 2 = 2,280, plus sanity-gate trials | at most (21 + 1) x 30 x 3 = 1,980; identical rounds are reused |

PluginRSI `max_task_rollouts` = (4,397 + 1,890) x (1 + infra_retry_attempts 1) = 12,574. Note: upstream `evaluation_timeout_seconds` is 3600 per evaluation, and the selection (57 rows) and held-out (90 rows) evaluations share `CONCURRENCY` slots; with 6 slots, rows not done within 3600 s count as invalid.

The upstream sources and the TB2.1 tasks are in this repo, so `download` does not clone them from GitHub. Still needed from the network: Python packages (PyPI, unless an `offline_bundle/wheels/` dir is added); GitHub for the Meta-Harness `uv sync` (terminal-bench git source) and for the AHE agent install inside each task container; Docker images for the TB2.1 tasks (`alexgshaw/*`, Docker Hub); apt and the astral.sh uv installer inside the task containers during tests (86 of 87 tasks install packages at test time); Hugging Face for 2 train tasks; and the model APIs. Details with file references: README.txt section 2.

## Layout

```
bin/                    runner, collectors, litellm proposer, QR report, selftest
rsi_kit.sh, START.sh    entry points
config.env.example      settings (START.sh writes config.env; it is git-ignored)
tb21_split.json         57/30 split with task digests
offline_bundle/
  repos/                upstream sources, unpacked: meta-harness, pluginrsi, modularrsi (with the evo-run patch), ahe, nexau@28511d9
  ahe_local_docker/     local-Docker adapter for AHE (ahe-evo-run, ahe-run, harbor-ljh, common)
  tb21-tasks/           87 TB2.1 task definitions
README.txt              full kit guide (Chinese)
```

## Start

```bash
git clone git@github.com:SizhuangHe/tb21-rsi-aligned-bench.git   # or: git clone tb21-rsi-aligned-bench.bundle
cd tb21-rsi-aligned-bench
./rsi_kit.sh selftest        # no API calls, no Docker
./START.sh                   # writes config.env (API keys, models)
./rsi_kit.sh check
./rsi_kit.sh download        # copies sources from offline_bundle/, builds venvs
./rsi_kit.sh run --iters 2 --models claude-haiku-5-5 meta-harness   # smoke test first
./rsi_kit.sh run
```

Without GitHub access, carry in a git bundle file instead of cloning from GitHub. Later updates can come in the same way (`git fetch <new>.bundle main && git merge FETCH_HEAD`).

## Notes

- Keep this repo private. The TB2.1 tasks carry the benchmark canary string and private test archives. Each source under `offline_bundle/repos/` keeps its own license files (ModularRSI: Apache 2.0 for the Harbor base, CC BY-NC 4.0 for its own parts, see `LICENSE-MODULARRSI.md`).
- Results come back as phone photos of `work/report/PHOTO_SUMMARY.html` (QR cards); decode with `bin/decode_qr.py`.
