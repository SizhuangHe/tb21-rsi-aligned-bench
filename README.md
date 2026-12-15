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

For smoke tests only, `ALIGNED_HELDOUT_TASKS=N` evaluates the first N of the 30 held-out tasks for all 4 methods (default 0 = all 30; START.sh preset 3 uses 3). `ALIGNED_TRAIN_IDS=a,b,c` (smoke tests only) uses exactly these train tasks instead of the first `ALIGNED_TRAIN_TASKS`, for example tasks the solver fails, so ModularRSI reflects and AHE evolves.

| Method | Round 0 | Round r | When |
|---|---|---|---|
| Meta-Harness | `baseline_kira` | every candidate of iteration r that was benchmarked on train (non-empty `per_task`), also when worse than the incumbent | after the search, outputs in `work/mh_heldout/<run>/` |
| PluginRSI | seed `c000000` | the recomposition candidate of iteration r | during the search (upstream `parallel_heldout`) |
| AHE | `iteration_001` | `iteration_{r+1}` workspace (snapshot taken before iteration r+1); `final` = after the last iteration | after the search (`posteval`) |
| ModularRSI | seed `gen_0` | the 5 slots' libraries after each slot's r-th reflection, merged; plus `final` if a slot did more than 20 reflections | after all slots, outputs in `work/modularrsi_heldout/<run>/` |

ModularRSI: a sidecar copies each slot's `archive.json` at every reflection (`work/modularrsi_watch/`). A round whose merged library is identical to the previous round reuses its result. Two points are settings until decided: `MODULARRSI_COUNT_UNTRIGGERED` (default 0: a window where every trial passed does not count as a reflection) and `MODULARRSI_HELDOUT_ARCHIVE` (default `promotion`: composer statuses as right after the promotion of the current gen).

Each row of `rounds.json` also has `cum_search_trials`, `cum_search_tokens`, `cum_search_cost_usd`: all search work up to the end of iteration r (held-out runs not included). `cum_search_missing` lists what the method does not log; those sums are then lower bounds.

PluginRSI rows also have `candidate_status` (the round candidate's slot status: `seed`, `evaluated`, `rejected`, `no_recomposition_candidate`, ...) and `accepted` (the candidate is the incumbent after the round). A candidate rejected before evaluation (for example its proposer ran out of `max_calls`) has empty size, LOC and diff cells: its files on disk are unfinished work, not a harness of the run. Both columns are the last two of `rounds.csv` (26 columns) and are empty for the other methods.

Trials per model (one run of each method):

| Method | Search trials | Held-out trials |
|---|---|---|
| Meta-Harness | 2 baselines x 57 x 2 + 20 x c x 57 x 2 = 2,508 for c = 1 (c = candidates per iteration; the upstream skill asks for 1) | (1 + 20 c) x 30 x 3 = 1,890 for c = 1 |
| PluginRSI | upstream planned bound: 57 + 20 x (8 x 20 + 1 x 57) = 4,397 | (1 + 20) x 90 = 1,890 (a candidate rejected before evaluation has none) |
| AHE | 20 x 57 x 2 = 2,280 | (20 + 1) x 30 x 3 = 1,890 |
| ModularRSI | 5 slots x 57 x 4 epochs x 2 = 2,280, plus sanity-gate trials | at most (21 + 1) x 30 x 3 = 1,980; identical rounds are reused |

PluginRSI `max_task_rollouts` = (4,397 + 1,890) x (1 + infra_retry_attempts 1) = 12,574. Upstream's 3600 s limit per evaluation was sized for 128 slots; below `CONCURRENCY` 128 it is off (see Setup and smoke-test notes).

The upstream sources and the TB2.1 tasks are in this repo, so `download` does not clone them from GitHub. Still needed from the network: Python packages (PyPI, unless an `offline_bundle/wheels/` dir is added; Meta-Harness `uv sync` gets terminal-bench 0.2.18 from PyPI, because `download` drops the upstream git pin whose commit is gone from GitHub); GitHub for the AHE agent install inside each task container; Docker images for the TB2.1 tasks (`alexgshaw/*`, Docker Hub); apt and the astral.sh uv installer inside the task containers during tests (86 of 87 tasks install packages at test time); Hugging Face for 2 train tasks; and the model APIs. Details with file references: README.txt section 2.

## Smoke test

`./rsi_kit.sh smoke [--config FILE] [--models a,b] [framework ...]` runs 1 round for the 4 frameworks (or the ones named), on `config.env` plus forced settings: `ITERATIONS=1`, `MAX_RUN_SECONDS=0`, `ALIGNED_HELDOUT_TASKS=1`, `AHE_TARGET_PASS_RATE=1.01`, `ALIGNED_TRAIN_IDS` = `SMOKE_TRAIN_IDS` (default `cancel-async-tasks,chess-best-move`, train tasks the seed solver failed in lab runs; environment variable first, then config file). It uses `work-smoke/` (`SMOKE_WORK_ROOT`, environment first, then config file); `WORK_ROOT` of the config is ignored. `MODULARRSI_REFLECT_EVERY` is set to the number of smoke train ids (override: `SMOKE_MODULARRSI_REFLECT_EVERY`), so ModularRSI runs 1 epoch (4 trials per slot with 2 tasks) instead of 5. A framework whose interpreter is missing in the smoke dir (`.venv/bin/python`; for AHE `ahe-evo-run/.venv`) is set up first; AHE's `ahe-evo-run` code is refreshed from the bundle on every smoke. `smoke` and `run` also copy `offline_bundle/repos/modularrsi/` over an existing `repos/modularrsi/` (not `.venv`; the venv has it as an editable install), so a work dir set up before a `git pull` runs the current ModularRSI code. A smoke re-run (without `--skip-done`) first moves the previous smoke's `modularrsi_out/<run>`, `modularrsi_watch/<run>`, `modularrsi_heldout/<run>` and `ahe_out/<run>` to `<run>.prev<N>` (never deleted), because ModularRSI would resume from `progress.json` and reuse held-out jobs, and AHE would skip `prepare`; `run` keeps resuming from them.

After the runs (also when some fail) it runs `./rsi_kit.sh smoke-check [--config FILE]`, which can also re-check a finished `work-smoke/`. One `PASS` / `FAIL` line per run, exit code 1 if any FAIL. Checks, from `snapshots/*/rounds.json` and that run's rows in `report/rounds.csv`: rounds 0 and 1 exist; the CSV header is the 26 canonical columns and every row has 26 cells; `score_test` is filled on round 0 and on every row with a harness; `summary.cum_search_*_end` equal the last row's `cum_search_*`. Round 1 must be an evaluated harness (`loc_total` and `score_test` filled): a PluginRSI round 1 rejected before evaluation or without a recomposition candidate FAILs, with the reason and `BudgetExceeded` in the line. Other rows without a harness are listed only. A pair whose `run_status.json` status is not `ok` FAILs even if old snapshots exist. ModularRSI: held-out runs on `<pair>__merged`, so only that run needs rounds 0 and 1 with `score_test`; a slot run gets the CSV and `cum_search` checks. ModularRSI logs are also read: a slot FAILs when an editor session ended with an LLM error (first line of `modularrsi_out/<run>/editor_logs/<session>/editor_errors.log`, else `failure_tag=llm_call_failed` in its `trajectory.json`), or when every solver trial (`trial.log`) ended with `failure_tag` `parse_error` or `llm_call_failed`; `__merged` FAILs when every held-out trial ended that way. For PluginRSI, round 1's candidate status and `accepted` are printed, with the reason and `BudgetExceeded` when the candidate was rejected.

## Setup and smoke-test notes

- Venvs: `download` makes each venv with `python3 -m venv`. If that gives no pip (Debian/Ubuntu without the `python3-venv` package), it uses `uv venv --seed`. If uv is also missing, the error shows the venv return code and both fixes: install `python3-venv`, or install uv.
- AHE install: when the bundled nexau is used, `download` changes the nexau requirement in the staged copy `work/repos/ahe-evo-run/.build/adb_src/pyproject.toml` from the git URL to plain `nexau`. Without this, pip stops with ResolutionImpossible. The bundled nexau is that same commit (28511d9). `offline_bundle/` is not changed.
- PluginRSI with fewer than 20 train tasks (smoke tests only): upstream refuses a feedback batch larger than the train set. Then `feedback_batch_size` = number of train tasks and `local_failure_tasks` = min(10, tasks - 1). PluginRSI needs at least 2 train tasks. With 20 or more (full run: 57) the upstream config is used unchanged.
- ModularRSI solver temperature: Claude 5 rejects any temperature (HTTP 400), and upstream ModularRSI sends 0. `MODULARRSI_SOLVER_TEMPERATURE=auto` (default) sends no temperature when the solver is a `claude-*` model and keeps the upstream value for other models. `unset` or a number overrides. It applies to the search (`evolve.sh`) and to the held-out runs.
- Meta-Harness solver temperature: upstream `scripts/run_eval.sh` passes `--ak temperature=0.7` to every solver agent (baseline and candidates). `MH_SOLVER_TEMPERATURE=auto` (default) passes `temperature=null` for a `claude-*` solver, so no temperature is sent; other models keep 0.7. `unset` or a number overrides.
- AHE solver temperature: upstream sends temperature 0.7 and top_p 0.95 from the solver's `code_agent.yaml`. `AHE_DROP_SAMPLING=auto` (default) passes upstream `prepare --drop-sampling` for a `claude-*` solver, which removes both. `1` or `0` overrides.
- AHE proposer temperature: the evolve agent sends 0.7 and the ADB debugger agent sends 0.4. `AHE_EVOLVE_DROP_SAMPLING=auto` (default) removes both for a `claude-*` proposer. `1` or `0` overrides.
- AHE effort: with `AHE_API_TYPE=openai_chat_completion` (default) `SOLVER_EFFORT` / `EVOLVE_EFFORT` are sent as `reasoning_effort`; Chat Completions has no `reasoning` argument. With `openai_responses` they are sent as upstream's `reasoning: {effort}`.
- PluginRSI JSON mode: upstream's proposer asks for `response_format: json_object`, which Anthropic's OpenAI-compatible endpoint rejects. `PLUGINRSI_CHAT_JSON_MODE=auto` (default) sets upstream's `chat_json_mode: prompt` for a `claude-*` proposer. `native` or `prompt` overrides.
- PluginRSI proposer: upstream runs `json_proposer` (`response_format: json_object`). In the Gemini 4 smoke all 8 local proposals were invalid with it, on both models; upstream's `structured_proposer` (`json_schema`) made working edits. `PLUGINRSI_PROPOSER=auto` (default) uses `structured_proposer` for a `gemini-*` proposer and upstream's command for other models. `json` or `structured` overrides. `structured` with a `claude-*` proposer also needs `PLUGINRSI_CHAT_JSON_MODE=native`.
- ModularRSI with Gemini (Gemini 4 smoke: every editor session failed with HTTP 400 "Requests ending with a model turn are not supported"). An editor reply that runs no action makes the next user message empty; for a model name containing `gemini`, the bundled `harbor/llms/lite_llm.py` sends `(no output)` instead of an empty user message. For the same models it also joins a reply given as a list of text parts and moves a leading `<thought>...</thought>` block to the reasoning text before the reply is parsed. Other models get unchanged requests and replies. Editor errors are also written to `editor_logs/<session>/editor_errors.log`.
- PluginRSI proposer budget (Gemini 4 smoke: all 8 mutation branches made 0 `write_file` calls, only reads; 4 hit `BudgetExceeded`, 4 ran out of calls to API retries): `PLUGINRSI_PROPOSER_BUDGET_RESERVE_CALLS` (`proposer.budget_reserve_calls`; upstream 0) and `PLUGINRSI_PROPOSER_CONTEXT_MAX_BYTES` (`proposer.context_max_bytes`; upstream config 196608). `auto` = 8 and 524288 for a `gemini-*` proposer, upstream values for other models (their generated config is unchanged); `upstream` or an integer overrides. With reserve calls above 0, upstream tells the proposer in its last calls to stop reading and submit. The kit logs one line when it sets them.
- PluginRSI solver output cap: upstream allows 8192 output tokens per solver call. A Claude solver sometimes writes one tool call longer than that; the endpoint then returns no text and no tool call, and the attempt counts as an infra error. `PLUGINRSI_SOLVER_MAX_OUTPUT_TOKENS=auto` (default) uses 32768 for a `claude-*` solver and upstream's 8192 for other models. `upstream` or a number overrides. The per-request timeout grows with it (360 s per 32768 tokens, at least upstream's 180 s).
- PluginRSI whole-run time limits: upstream limits one evaluation (3600 s for feedback, selection and held-out; 7200 s for screening) and one mutation branch (9000 s). They were sized for 128 concurrent slots and include the wait for a slot. Below `CONCURRENCY` 128 the queue is longer (90 held-out rows at 6 slots take about 10,000-13,500 s), so these three limits are off (None, the upstream schema default). Each trial and each proposal keep their own limits (init 600, solve 1200, verify 600, infra 600 s; proposal 1800 s).
- AHE target pass rate: AHE stops before its evolve step once the search pass rate reaches upstream's 0.95. `AHE_TARGET_PASS_RATE` (empty = upstream) can set it; smoke tests whose few tasks all pass use 1.01 so the evolve step runs.
- Not changed: AHE's evolve agent (`evolve_agent.yaml`, 0.7), agent debugger (0.4), explore agents (0.2) and its context-compaction summary call (0) also send a temperature to the proposer model. Upstream has no switch for them. The Meta-Harness proposer, the ModularRSI editor and composer, and PluginRSI send no temperature.
- Meta-Harness: before each search, the run's own earlier `logs/<run>/`, `jobs/<run>/` and non-baseline `agents/*.py` are moved (not deleted) to `work/mh_archive/<run>.prev<N>/`.

## Held-out flags

- Meta-Harness, ModularRSI and AHE use one scoring function: a held-out trial with no `result.json` counts as 0.
- PluginRSI keeps its upstream rule (`selection.py` `apply_quality_policy`): the mean is over usable rows only (status `completed` or `solver_limit`). Other rows are left out, not counted as 0. The mean is None when too few rows are usable.
- Each row of `rounds.json` has `heldout_n_missing` (trials counted as 0 because they have no result; PluginRSI: held-out rows it left out of its own mean) and `heldout_error`, where known. They are not in the CSV.
- A held-out job with no trial results at all keeps score None (not 0), and `heldout_error` is `no trial results`.

## Layout

```
bin/                    runner, collectors, litellm proposer, photo report, selftest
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
git clone git@github.com:SizhuangHe/tb21-rsi-aligned-bench.git   # or: git clone tb21-rsi-aligned-bench.bundle tb21-rsi-aligned-bench
cd tb21-rsi-aligned-bench
./rsi_kit.sh selftest        # no API calls, no Docker
./START.sh                   # writes config.env (API keys, models)
./rsi_kit.sh check
./rsi_kit.sh smoke           # 1-round smoke test in work-smoke/, then the acceptance check
./rsi_kit.sh download        # copies sources from offline_bundle/, builds venvs
./rsi_kit.sh run
```

Without GitHub access, carry in a git bundle file instead of cloning from GitHub. Make it from a local `main` branch: `git bundle create tb21-rsi-aligned-bench.bundle main` (a bundle of `origin/main` clones as an empty repo). Later updates come in the same way (`git fetch <new>.bundle main && git merge --ff-only FETCH_HEAD`).

## Apptainer backend (HPC clusters without Docker)

`CONTAINER_BACKEND=apptainer` runs the task containers with Apptainer (Singularity) through harbor's `singularity` environment. Only ModularRSI supports it for now; `run` skips the other methods.

Harbor's plain singularity environment does not work as is on clusters where `--fakeroot` maps only one uid (no `/etc/subuid` entry): apt cannot download, there is no DNS, and every container installs Python, uvicorn and tmux at start (about 10 minutes, longer than the task's build timeout). It also apt-installs `python3` into images that have none, so the agent would see a different image than under Docker. The kit's environment class `bin/harbor_apptainer/kit_singularity_env.py` fixes this without changing harbor:

- Harbor's in-container server runs on a standalone Python (uvicorn, fastapi) bound read-only at `/opt/harbor-python`; it is not on `PATH`. The kit's `kit_bootstrap.sh` replaces harbor's `bootstrap.sh` and never installs `python3`.
- `prepare-apptainer` builds that Python once (`uv python install`), pulls each task image once to `.sif`, and installs tmux once per image into an overlay dir. A bake that would change `python3` in the image fails.
- Each trial container gets that overlay read-only (writes go to memory), an apt config (apt runs as root and downloads to `/tmp`) and the host `/etc/resolv.conf`.
- Commands run with the image's `PATH` (harbor's server puts `/usr/bin` first; the kit removes that from the server copy it stages), and the agent's `~/.bashrc` / `~/.bash_profile` are left as in the image, as under Docker.
- On stop, or when a start fails or times out, all processes of the container are killed.

Setup in `config.env`:

```bash
CONTAINER_BACKEND=apptainer
APPTAINER_ROOT=/path/on/scratch/tb21-apptainer      # .sif images, overlays, server Python, logs
SLURM_PARTITION=day
SLURM_ACCOUNT=                                       # if your cluster needs one
SLURM_TIME=1-00:00:00
SLURM_CPUS=8
SLURM_MEM=64G
SLURM_SETUP=export PATH=$HOME/.conda/envs/<env>/bin:$PATH   # Python >= 3.12 as python3
```

Apptainer is often only on compute nodes, so do the heavy steps in Slurm jobs. `slurm-script` writes a job script under `work/slurm/` and prints the `sbatch` command; it does not submit.

```bash
./rsi_kit.sh slurm-script download modularrsi    # then: sbatch <printed path>
./rsi_kit.sh slurm-script prepare-apptainer      # pulls + bakes the images of the configured task list
./rsi_kit.sh slurm-script check
./rsi_kit.sh slurm-script run modularrsi
```

`prepare-apptainer` needs `uv` on `PATH` and refuses to run outside a Slurm job. It skips images that are already baked with the current `kit_bootstrap.sh` (an older bake is redone; the old overlay is kept as `overlays/<image>.stale-<time>`) and records failures in `APPTAINER_ROOT/prepare/status-*.json` (logs in `prepare/logs/`). A failed bake leaves its overlay dir as `overlays/<image>.bake-<time>`; nothing is deleted. A run stops before it starts if any task image of the run has no baked overlay.

Apptainer does not limit memory or CPUs per container. Harbor's watchdog kills a container above its `memory_mb`; ask Slurm for enough memory for `CONCURRENCY` containers at once.

## Notes

- Keep this repo private. The TB2.1 tasks carry the benchmark canary string and private test archives. Each source under `offline_bundle/repos/` keeps its own license files (ModularRSI: Apache 2.0 for the Harbor base, CC BY-NC 4.0 for its own parts, see `LICENSE-MODULARRSI.md`).
- Results come back as phone photos of `work/report/PHOTO_SUMMARY.html` (chart, scorecard and the full `rounds.csv` as text). Zoom out until the widest CSV line fits on screen before taking photos. The numbers are read back from the photos.
