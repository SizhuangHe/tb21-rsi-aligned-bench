# tb21-rsi-aligned-bench

Runs four harness self-improvement methods on Terminal-Bench 2.1 (TB2.1) under one shared setup, and collects per-round harness size, scores and token cost.

| Setting | Value |
|---|---|
| Methods | Meta-Harness, PluginRSI, ModularRSI, AHE |
| Tasks | TB2.1, 57 train / 30 held-out (`tb21_split.json`; the 2 QEMU tasks removed) |
| Rounds | 20 |
| Trials per task | search k=2, held-out k=3 |
| Models | proposer = solver: `claude-haiku-5-5`, `claude-sonnet-5-5`, `gemini-4-hydrogen` |
| Meta-Harness proposer | pure-Python litellm tool loop (`bin/mh_litellm_proposer.py`) instead of `claude -p` |
| PluginRSI search | offspring 8, recomposition 1 (paper); k=2 by duplicating rows (114), batch = 40 of 114 rows (paper: 20 tasks) |
| ModularRSI search | all 5 slots run as separate lineages, REFLECT_EVERY=10, 4 epochs, ATTEMPTS=2 (upstream default 3); no held-out eval yet |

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
