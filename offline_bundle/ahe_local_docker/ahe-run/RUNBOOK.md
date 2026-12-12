# AHE seed vs evolved on TB2.1 (lab, local rootless Docker)

Nothing here has been run. Scripts passed `bash -n` / `py_compile` only; `collect.py` was run on synthetic result files.

## Order

| # | Where | Command | Needs from user |
|---|---|---|---|
| 1 | mini | `~/Code/rsi-baselines/ahe-run/push.sh` (also pushes `common/`) | lab reachable via `ssh lab` |
| 1b | lab | once: `bash ~/Code/rsi-baselines/common/prepare_tb21_tasks.sh` (builds flat `~/Code/rsi-baselines/tb21-tasks/`, 87 copied tasks; launch.sh refuses to run without it) | none; ~GBs of disk |
| 2 | lab | `~/Code/rsi-baselines/ahe-run/env_setup.sh` | lab outbound to astral.sh, github.com, pypi.org |
| 3 | lab | dry run (writes a workspace copy, starts nothing): `DRY_RUN=1 ARM=seed OUT=dry1 MODEL_BASE_URL=... MODEL_NAME=gpt-6-luna ~/Code/rsi-baselines/ahe-run/launch.sh` | endpoint URL |
| 4 | lab | seed arm (below) | endpoint, key if needed, go-ahead |
| 5 | lab | evolved arm (below), same OUT | same |
| 6 | lab or mini | `python3 ~/Code/rsi-baselines/ahe-run/collect.py --out-dir ~/Code/rsi-baselines/ahe-results/<OUT> --json .../summary.json` | results copied to mini if run there |

Launch (foreground inside tmux, or `nohup ... &`):

```
export MODEL_BASE_URL=<openai-compatible url, reachable FROM INSIDE a container>
export MODEL_NAME=gpt-6-luna
export MODEL_REASONING_EFFORT=medium
export MODEL_API_KEY=...        # env only; unset = placeholder "EMPTY" is sent
ARM=seed REPEATS=5 CONCURRENCY=4 TASKS=all OUT=tb21-r1 ~/Code/rsi-baselines/ahe-run/launch.sh
ARM=evolved REPEATS=5 CONCURRENCY=4 TASKS=all OUT=tb21-r1 ~/Code/rsi-baselines/ahe-run/launch.sh
```

`TASKS` is `all` or a comma list (`-t`, glob allowed). Optional: `TASK_DIR` (default `~/Code/rsi-baselines/tb21-tasks`, must hold 87 task subdirs), `MODEL_API_TYPE` (default `openai_responses`), `DROP_SAMPLING=1` (removes temperature/top_p from both arms), `INSTALL=ahe` (use AHE's original install template instead of the tolerant one), `RESULTS_ROOT`.
Each OUT/ARM can be used once; use a new OUT for a rerun (dry runs too).

## What is applied identically to both arms

`prep_workspace.py` copies the arm's harness dir and patches `code_agent.yaml` the way `evolve.py:apply_agent_yaml_patch` does: `tool_call_mode: openai`, `llm_config.api_type`, `stream: true`, `reasoning: {effort: $MODEL_REASONING_EFFORT, summary: detailed}`. The released evolved config has `effort: high`; it is overwritten with the same value as the seed. The repo directories are never modified.

## Deviations from AHE / harbor-ljh (identical for both arms)

1. `reasoning` forced to the same value in both arms (above).
2. `INSTALL=local` (default): tolerant install template, same package pins as AHE's (`install_nexau_local.sh.j2`); `INSTALL=ahe` uses AHE's original template.
3. Key never in argv: `docker_env_patch.py` replaces `DockerEnvironment.exec` (harbor-ljh `docker.py:276-297`, which builds `-e KEY=VALUE`) in-process, imported by `ahe_run_agent.py`. Keys whose name contains KEY/SECRET/TOKEN/PASSWORD are passed as `-e NAME`, and docker copies the value from harbor's environment (`LLM_API_KEY`, exported by `launch.sh` from `MODEL_API_KEY`; the compose subprocess inherits `os.environ`, `docker.py:150`). If such a value is not already in `os.environ`, it raises instead of using `KEY=VALUE`. harbor-ljh sources are unchanged. Other argv checked: `harbor run` args and `docker compose cp/up/down` carry no key; compose `environment:` has only `TEST_DIR`; the install template does not use `GITHUB_TOKEN`. Not verified on lab: that `docker compose exec -e NAME` resolves from the environment (docker CLI semantics) - check once with a trivial task before the full run (`ps -ef | grep 'exec'` must show no key value).

## Expected layout (on lab)

```
~/Code/rsi-baselines/ahe-results/<OUT>/<seed|evolved>/
  meta.json        arm, params, ahe/harbor commits (no key)
  workspace/       patched harness actually uploaded to containers
  launch.log       harbor stdout
  tmp/             TMPDIR
  jobs/<arm>/result.json                      job-level
  jobs/<arm>/<task>__<id>/result.json         trial: reward, exception_info, timings
  jobs/<arm>/<task>__<id>/agent/              nexau.txt, trajectory, install logs (agent/setup/)
  jobs/<arm>/<task>__<id>/verifier/           reward.txt (+ verifier output)
```

## Known risks to check before step 4 (from code reading, unverified)

1. Model endpoint: containers use bridge networking. A proxy on lab `127.0.0.1` is not reachable from inside a rootless container; the URL must be the host address as seen from the container (e.g. slirp4netns gateway `10.0.2.2`, or `host.docker.internal` if configured) and the proxy must listen on it.
2. Docker Hub: tasks set `environment.docker_image = alexgshaw/<task>:<tag>` and harbor uses it as prebuilt (no build). If the image is not cached locally, `docker compose up` pulls from Docker Hub; lab's known outbound list does not include it.
3. Container install (per trial): `uv` from astral.sh, Python 3.13 via uv (github release assets), two git installs from github.com, their dependencies from PyPI. `apt-get` is only tried when curl/git/gcc/make/tmux are missing; if apt mirrors are blocked and a tool such as gcc is missing, a source build can fail.
4. `docker compose` plugin must exist for the rootless daemon (env_setup prints `docker compose version`).
5. `--no-delete` is passed on purpose: with the default, harbor runs `docker compose down --rmi all`, which would delete the cached task image after every trial.
6. Sampling params: both configs set `temperature: 0.7`, `top_p: 0.95` with `api_type: openai_responses`; some gateways reject these for reasoning models (`DROP_SAMPLING=1` if so).
7. Concurrency multiplies per-trial installs against PyPI/GitHub; start low.
8. Agent-container resource limits (`cpus`, `memory_mb` from task.toml) rely on cgroup delegation for rootless Docker.
