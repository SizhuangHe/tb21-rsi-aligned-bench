# AHE 演化循环 on TB2.1（lab，rootless Docker）

> **11/16 用户定：搜索集用新切分 57 train + 30 held-out（和 seeds-PluginRSI-split、PluginRSI-on-Pi 同一套）。已换：`split.json` 是 57/30，`tasks-search/` 由 prepare 按它建（新 OUT 才生效）。同日起 evolve agent 和 ADB 默认关进沙箱（`AGENT_SANDBOX=bwrap`，见“held-out 隔离”和偏差 15）。**

跑的是 AHE 自己的 `evolve.py` 循环（磁盘上的源码不改），每轮：全量评测（k=2）→ ADB 分析轨迹 → evolve agent 改 NexAU workspace → git commit；上一轮改动按 flip 自动归因。默认 10 轮。改动全在进程内打补丁，见 `ahe_evo.py` 文件头。

**状态：什么都没启动。** 已做的验证见文末“验证记录”。

## 顺序

| # | 在哪 | 命令 |
|---|---|---|
| 1 | mini | `~/Code/rsi-baselines/ahe-evo-run/push.sh`（内部先调 `ahe-run/push.sh`，推 ahe、harbor-ljh、ahe-run、common） |
| 2 | lab | 一次：`nice -n 19 bash ~/Code/rsi-baselines/common/prepare_tb21_tasks.sh`（87 题平铺目录） |
| 3 | lab | 一次：`nice -n 19 ~/Code/rsi-baselines/ahe-evo-run/env_setup.sh` |
| 4 | lab | `DRY_RUN=1 ... launch.sh`（只打印，不写不跑） |
| 5 | lab | `CHECK_ONLY=1 ... launch.sh`（写 run 目录 + 静态检查，不调模型、不起容器；之后该 OUT 只能用于正式跑或换新 OUT） |
| 6 | lab，tmux 里 | 正式跑（下面） |
| 7 | lab | SPLIT：循环结束后 `POSTEVAL=heldout OUT=<同一个> launch.sh`；可选 `POSTEVAL=search`（终版 harness 在搜索集上补测） |
| 8 | lab/mini | `~/Code/rsi-baselines/ahe-evo-run/.venv/bin/python ~/Code/rsi-baselines/ahe-evo-run/collect.py --run-dir ~/Code/rsi-baselines/ahe-evo-results/<OUT>` |

## 冒烟测试（正式跑之前，2 题）

目的：用最少的调用把三个角色（任务容器里的 code agent、ADB、evolve agent）和“演化后的 harness 在容器里再评一次”各走一遍。这是 runner 第一次真正调模型、起容器，要看的是：Docker Hub 拉镜像、容器内连网关、NexAU 解析 gpt-6 响应。

在 lab 的 tmux 里，先 export `PRISM_BASE_URL` 和 `PRISM_API_KEY`，再：

```
cd ~/Code/rsi-baselines/ahe-evo-run
OUT=smoke-ahe-1 MODE=split SMOKE_TASKS=overfull-hbox,extract-elf ITERATIONS=2 K=1 CONCURRENCY=2 \
SOLVER_MODEL=gpt-6-luna SOLVER_EFFORT=medium \
EVOLVE_MODEL=gpt-6.1-sol EVOLVE_EFFORT=xhigh \
./launch.sh
```

- 为什么 `ITERATIONS=2`、`K=1`：evolve.py 每轮顺序是“评测当前 harness（`run_harbor`，L4326）→ ADB（`run_parallel_adb_ask`，L4457）→ evolve agent（`run_evolve_agent`，L4525）”；evolve 产出的 harness 只在下一轮开头被评测（`for iteration in range(start_iteration, max_iterations + 1)`，L4252），所以 1 轮评不到演化后的 harness，至少 2 轮；`K=1` 是 rollout 的最小值（每题 1 次）。第 2 轮的 ADB 和 evolve 也会跑，多花一点，不另设开关。ADB 对通过的题也跑（summary 模式，`run_parallel_adb_ask` L1730 起），所以两题都通过时 ADB 也会调用。
- 冒烟模式（`SMOKE_TASKS`）把 `target_pass_rate` 设成 1.01：evolve.py L4404 在通过率 >= 目标时直接 break、跳过 ADB 和 evolve，两题都过时就走不到另外两个角色。
- 约束（prepare 里强制）：只允许 MODE=split；每个名字必须在 `split.json` train 里，在 held-out 里则明确拒绝；OUT 必须以 `smoke-` 开头；`tasks-search/` 只含这两个软链；`run.json` 记 `smoke_tasks`；`POSTEVAL` 对有 `smoke_tasks` 的 run 一律拒绝。`check_flat` 仍检查完整的 87 题目录。
- 两题的 agent 时限分别 750 s（overfull-hbox）、900 s（extract-elf）。

跑完看什么判断过没过（路径都在 `~/Code/rsi-baselines/ahe-evo-results/smoke-ahe-1/` 下）：
- `loop_exit.json`：`status` 应为 `ok`；`launch.log` 末尾有 `[done] Iteration 2 complete`。
- 容器 + 网关 + 解析：`experiment/runs/iteration_001/input/benchmark/<job>/<trial>/` 里 `result.json`（有 `verifier_result`、无 `exception_info`）、`exception.txt`（不应存在）、`agent/` 下轨迹里有模型回复；`iteration_scores.yaml` 的 `n_exception`（应为 0）。
- 演化后的 harness 被评：`experiment/runs/iteration_002/input/benchmark/` 有 trial，`iteration_002/input/workspace/` 与 `iteration_001/input/workspace/` 有 diff。
- ADB：`experiment/runs/iteration_001/input/analysis/overview.md` 存在，`launch.log` 里 `[adb]` 行是 `[ok]` 而不是 `[err]`/`[exc]`。
- evolve agent：`experiment/runs/iteration_001/evolve/change_manifest.json`、`evolve_trace.json` 存在；`experiment/evolution_history.md` 有 Iteration 1 的 after 条目；`experiment/workspace` git log 有 `iteration_1` 提交。
- 没有 `sandbox_violations.json`；`launch.log` 里没有 key 值。

2026-11-16 19:35 EST 在 lab 实测的环境事实：
- Docker Hub 从 lab 可达；registry 限流响应头显示 100 次 / 3600 s；rootless docker 有 registry 登录。
- 我们的环境缓存元数据 89 条（`/srv/data16t/sizhuang/pi-rsi-env-cache-tb21/*/image.json`，字段 `size`）合计 75.0 GB（未压缩）。
- AHE 用 `--no-delete`，任务镜像留在 rootless docker 根目录 `/home/sizhuang/.local/share/docker`，它在 `/` 上，剩 143 G。正式跑会拉约 87 个镜像。

## 启动模板（模型 11/16 用户已定：和我们的 RSI run 同模型）

```
export PRISM_BASE_URL=...          # 网关地址；必须从容器里能连到（code agent 在任务容器里调模型）
export PRISM_API_KEY=...           # 只在这个 shell 里 export；脚本只传变量名
cd ~/Code/rsi-baselines/ahe-evo-run
OUT=ahe-evo-split-1 MODE=split CONCURRENCY=16 \
SOLVER_MODEL=gpt-6-luna SOLVER_EFFORT=medium \
EVOLVE_MODEL=gpt-6.1-sol EVOLVE_EFFORT=xhigh \
./launch.sh
```

- `MODE=full`：87 题既搜又报（论文做法）。`MODE=split`：搜索用 57 道 train；30 道 held-out 只在循环结束后由 `POSTEVAL=heldout` 测。切分来源：mini `~/Code/pluginrsi-pi/experiments/full.json`（`heldin59.jsonl` 去掉 `qemu-alpine-ssh`、`qemu-startup` = 57；`heldout30.jsonl` = 30），与 lab `tb21-generalize-seeds-pluginrsi-split-20261114` 的 `eval-config.json` train 57 题、`-heldout` 的 30 题逐一相同；87 个名字都在 `common/tb21_refs.json`，digest 与该 run 的 `selection.json` `task_refs` 一致。
- 网关（11/16 用户定）：AHE 和 ModularRSI 用 Prism，不走订阅代理（所以上面“模型路由”一节只作背景）。
- 模型（11/16 用户定，和我们的 RSI run 一样）：code agent 用 Luna medium，evolve agent 和 ADB 用 Sol 6.1 xhigh 对应的模型名。来源：solver `openai/gpt-6-luna` + `medium`（lab `pi-rsi-bench/experiments/tb21-generalize-20261110/experiment.json`）；improver `gpt-6.1-sol` + `xhigh`（同目录 `wrapper-config.json`）。网关里的模型名可能不带 `openai/` 前缀，按网关填。
- `AGENT_SANDBOX=bwrap|off`（默认 bwrap）：bwrap = evolve agent 和 ADB 的 shell/文件工具关进沙箱；off = 论文原样（本机 shell、全盘可读）。prepare 时记进 `run.json` 的 `agent_sandbox`，`loop_exit.json` 也记；续跑和 CHECK_ONLY 的值必须和 run.json 一致，否则拒绝。
- 可选：`ITERATIONS=10` `K=2` `HELDOUT_K=1` `TIMEOUT_MULTIPLIER=`（不设 = 用 task.toml）`DROP_SAMPLING=1`（去掉 code agent 的 temperature/top_p）`ADB_MODEL`（默认 = EVOLVE_MODEL）`ADB_EFFORT`（默认不设，同发布版）`ADB_API_TYPE`（默认不设 → ADB 用 chat completions，同发布版）`SOLVER_BASE_URL/EVOLVE_BASE_URL/ADB_BASE_URL`、`SOLVER_KEY_VAR/EVOLVE_KEY_VAR/ADB_KEY_VAR`（变量名，默认 `PRISM_API_KEY`）`INSTALL=ahe`（AHE 原安装模板）。
- 中断续跑：同一个 OUT 加 `RESUME_FROM=<N>`（AHE 的 `--start-iteration`，把 workspace 和元数据回滚到第 N 轮开头）。

## 结果布局（lab）

```
~/Code/rsi-baselines/ahe-evo-results/<OUT>/
  run.json config.yaml launch.log loop.pid loop_exit.json   参数（无 key，含 agent_sandbox）、AHE 配置、日志
  tasks-search/          SPLIT：57 个指向 tb21-tasks 的软链
  adb_work/              bwrap 模式下 ADB 的工作目录（它唯一能写的地方）
  tmp/                   TMPDIR：nexau 的 shell 输出、长输出全文、沙箱 scratch
  sandbox_violations.json  只在 evolve agent 留下指向沙箱外的软链、循环被停时出现
  experiment/            AHE 实验目录 = evolve agent 的 work_dir
    workspace/           当前 harness（git，tag iteration_N_before / iteration_N）
    runs/iteration_NNN/input/{workspace,benchmark,analysis,change_evaluation.json}  evolve/{change_manifest.json,evolve_trace.json,...}
    iteration_scores.{yaml,md} best_ever.json task_history.json evolution_history.md
  heldout/<iteration_NNN|final>/   SPLIT，循环结束后才生成
  final_eval/final/      可选：终版 harness 在搜索集上
  report_<时间>/         collect.py：curve.md、curve.json、product/（快照 + 相对 seed 的 diff）
```

## held-out 隔离怎么保证（SPLIT）

两层：沙箱（默认 `AGENT_SANDBOX=bwrap`）挡住 evolve agent 和 ADB 读答案和 held-out；时间先后挡住 held-out 结果。

- 沙箱（`agent_sandbox.py`，进程内补丁 nexau `LocalSandbox`；两个 agent 的全部工具都经它，审计见偏差 15）：
  - shell：每条命令 `bwrap --unshare-all --die-with-parent --new-session`，只读挂 `/usr` `/etc`、venv、uv 的 python，可写只挂工作目录（evolve agent = `experiment/`，其中 `evolve_agent/`、`config_snapshot.yaml` 再只读挂一层；ADB = `<run>/adb_work`，另只读挂 `experiment/runs`）和 `tmp/` 下两个 nexau 目录；新 `/proc` `/dev`、私有 `/tmp`；根目录只读；无网络。`/home`、`/srv` 其余全部不可见（`tb21-tasks/`、`pi-rsi-bench/`、`/srv/data16t`、`~/.ssh`、AHE 源码、其他实验、docker socket）。
  - 文件工具：路径按 realpath 对允许清单检查，写只能落在可写根内；read/write 打开后再按 `/proc/self/fd` 复查，`glob`/`list_directory` 丢掉指向外面的条目，工作目录里的软链逃不出去。
  - evolve.py 自己在 `experiment/` 里跑的 git（init、add、commit、tag）也套同一个 bwrap、去掉 key 变量（agent 能写 `workspace/.git` 的 hook 和 config）；evolve.py 把 workspace 快照进 `runs/.../input/workspace` 时软链按软链复制；每次 evolve agent 结束后扫 `experiment/`，有指向沙箱外的软链就写 `sandbox_violations.json` 并停循环。
- 时间先后：循环跑的时候 held-out 从未被跑过，磁盘上没有任何 held-out 结果、轨迹或分数。`posteval --set heldout` 要求 `loop_exit.json` 存在且 `loop.pid` 进程已退出，否则拒绝；反过来 `run`（含续跑）发现 `heldout/` 已存在就拒绝启动。posteval 复制 harness 时软链按软链复制（不把外面的文件带进容器）。
- 搜索集目录 `tasks-search/` 只含 57 个软链，AHE 配置和查询里没有 held-out 任务名。
- 输入里本来就有的（论文设置，未改）：`runs/iteration_NNN/input/benchmark/` 是 harbor 的 job 目录，每个 trial 有 `agent/`（轨迹、nexau 日志）、`verifier/`（`reward.txt`/`reward.json`、`test-stdout.txt`/`test-stderr.txt`，即测试脚本的输出，可能含测试名、断言信息和 traceback 里的测试代码行）、`config.json`、`result.json`、`trial.log`、`exception.txt`；harbor 不把 `tests/`、`solution/` 拷进 trial 目录（按 harbor 源码 `models/trial/paths.py`、`verifier/verifier.py`；还没有真实 trial 可看）。ADB 的提问里也会拼进失败 trial 的 verifier 输出（`evolve.py:_build_verifier_context`）。这些都只来自搜索集。
- 没挡住的：evolve 出来的 harness 在任务容器里跑（harbor 把 workspace `docker compose cp` 进容器的 `/nexau-workspace`，再在容器里 `nexau-harbor run`），容器有外网（连模型网关、装 NexAU），held-out 评测时也一样。`AGENT_SANDBOX=off` 时回到论文设置：两个 agent 能读 lab 上本用户能读的一切、能上网。

## 与论文设置的差异（Deviations）

1. 环境：本地 rootless Docker（harbor `--env docker`），不是 E2B；`--no-delete` 保留任务镜像；key 用 `-e NAME` 传进容器（ahe-run 的 `docker_env_patch.py`）。容器内安装用 `install_nexau_evo.sh.j2`：ahe-run 宽容模板（同 pin）再加两条依赖约束，见第 12 条。
2. 数据集：TB2.1 的 87 题（`common/tb21_refs.json`；TB2.1 共 89 题，`qemu-alpine-ssh`、`qemu-startup` 未纳入），论文是 TB2.0 的 89 题。SPLIT 模式另外只搜 57 题、报 30 题 held-out（PluginRSI 的 59/30 去掉两道 qemu，和 seeds-PluginRSI-split、PluginRSI-on-Pi 同一套），论文没有 held-out。
3. 单题时限：论文把每题时限“extended to 1 hour”（论文 §4.1；Table 4 sandbox lifetime 3600 s）；这里默认用 TB2.1 task.toml 的 agent timeout（87 题：600 s×1、750×1、900×46、1200×5、1800×17、2400×2、3600×13、7200×1、12000×1），`TIMEOUT_MULTIPLIER` 可整体放大。我们 Pi 的 run 用 12000 s。
4. 模型：论文三个角色都是 GPT-5.4（code agent high，evolve xhigh，ADB 未设 effort）；这里分别参数化，经 OpenAI 兼容端点。ADB 在发布版配置里不传 reasoning、api_type 默认 chat completions，这里默认不变。api_type 为 openai_chat_completion 时，effort 以 `reasoning_effort` 发出（Chat Completions 没有 `reasoning` 参数）；openai_responses 时照上游发 `reasoning: {effort, summary}`。
5. Explore agent 关闭（`explore_agent.enabled: false`）：论文第 1 轮并行跑一次，读 10 个网页 + NexAU 源码生成 3 个 skill；我们没有 `SERPER_API_KEY`。evolve agent 和 ADB 的 `web_search`/`web_read` 工具也删掉（evolve agent 改实验目录里的 yaml；ADB 由 `adb_shim/sitecustomize.py` 在加载配置时删，11/16 补上，见偏差 15）。
6. Agent Debugger：用仓库里开源的 `agent_debugger_core`（发布版 `exp-simple-code-gpt54.yaml` 也是它）。README 写 ADB “partially open-sourced”，和论文所用版本差在哪仓库没写（not found）。
7. 回滚：论文 Algorithm 1 第 7 行是代码执行的 ROLLBACK；发布的 `evolve.py` 里 `perform_auto_rollback` 只在续跑时调用（evolve.py:4177），循环内回滚由 evolve agent 按归因报告自己做（evolve.py:2838-2869 的提示；manifest 里 `type: rollback`）。照发布代码跑，未改。
8. 最佳 harness：论文报 H_best；`best_ever.json` 记的是“被评测时 pass@1 最高的那一轮的输入 workspace”。最后一轮 evolve 的产物（`final`）循环本身不评测，要看就跑 `POSTEVAL=search`。
9. 不改 key 相关行为之外的 AHE 逻辑；以下是为不让 key 进 argv/文件/日志做的进程内改动：配置里不写 key；evolve.py 导入时会打印每个 key 的前 4+后 4 位，导入期间隐藏这些变量；不调用 `adb config`（发布版会把 key 写进 `~/.adb/adb_cli_config.json` 并放进 evolve agent 的上下文），ADB 改为从子进程环境变量 `QA_*` 取。
10. 飞书通知关闭；`post_evolve`（SWE-bench 迁移）关闭，与 base.yaml 默认一致。
11. 并发：论文 96 并发 rollout；这里 `CONCURRENCY` 由用户定。
12. 依赖约束（AHE 只 pin 了 NexAU/NexAU-harbor 的 commit，其余依赖装最新版，现在会坏）：`ag-ui-protocol<1`（1.0.0 去掉了 nexau@28511d9 导入的 `ThinkingTextMessageContentEvent`）和 `greenlet>=3.0.0`（sqlalchemy 2.1.8 不再自带，`from nexau import Agent` 报错）。宿主 venv 和容器安装模板都加了；不加时宿主上 `from nexau import Agent` 实测失败。`INSTALL=ahe`（AHE 原模板）没有这两条。
13. evolve agent 和 ADB 的 shell 工具里去掉名字含 KEY/SECRET/TOKEN/PASSWORD 的环境变量（nexau `LocalSandbox` 默认把整个 `os.environ` 传给每条 shell 命令，agent 跑 `env` 就会把 key 写进轨迹并发给模型）。副作用：evolve agent 不能在自己的 shell 里调用带 key 的程序（发布版里它理论上可以自己跑 `adb ask`，提示词里没要求）。
14. lab 没有全局 git 身份，evolve.py 在 workspace 里 commit 会失败（实测 exit 128）；`ahe_evo.py` 给本进程树设 `GIT_AUTHOR_*`/`GIT_COMMITTER_*` = `ahe-evo`（只是环境变量，不写 git config）。
15. 论文让 evolve agent 和 ADB 用本机 shell（`sandbox_config: type: local`）；这里默认把它们关进沙箱（`AGENT_SANDBOX=bwrap`，`agent_sandbox.py`，做法见“held-out 隔离”）。工具审计：evolve agent 的 read_file、write_file、replace、search_file_content（git grep / rg / Python 回退）、glob、list_directory、run_shell_command 全部只经 `LocalSandbox`（`execute_bash`、`read_file`、`write_file`、`file_exists`、`get_file_info`、`list_files`、`glob`），complete_task 不碰文件；ADB 用同一套工具（从 `AHE_HOME/agents/evolve_agent/tools` 导入），`adb_shim/sitecustomize.py` 在 adb 子进程里打同一个补丁，打不上就让 adb 直接退出而不是裸跑。和论文的行为差别：两个 agent 的 shell 没有网络、看不到 AHE 源码和 `~/.local/bin`（如 node）、不能起容器；ADB 的工作目录从 AHE 仓库根改成 `<run>/adb_work`；evolve agent 改不了自己的 `evolve_agent/` 和 `config_snapshot.yaml`（论文里能改，提示词没要求）；两个 agent 的长输出全文从 host 的 `/tmp/nexau_tool_outputs` 改到 `<run>/tmp/nexau_tool_outputs`。ADB 的 `web_search`/`web_read`：11/15 偏差 5 写了已删，实际 ADB 配置在安装包里、当时没删（`web_read` 在 host 进程里直连 HTTP，不需要 key）；11/16 起由 `adb_shim/sitecustomize.py` 在加载 ADB 配置时删掉（两种 AGENT_SANDBOX 模式都删）。

## 估算

数据来源：rollout 数按配置算；时间用主会话给的 lab 实测“16 题一批、16 workers、12–48 min”（Pi solver、12000 s 时限），即每个 worker 每 12–48 min 完成一个 rollout，粗略按 `rollouts / C × [12, 48] min` 算，没算长尾（最长单题时限 7200 s 和 12000 s 各 1 题，高并发时它们决定每轮下限）。AHE 的 code agent 和时限都不同，只能当量级。

| 项 | FULL（87 题） | SPLIT（57 题） |
|---|---|---|
| 每轮 solver rollout（k=2） | 174 | 114 |
| 10 轮合计 | 1740 | 1140 |
| 循环后 held-out（11 个 harness × 30 × HELDOUT_K=1） | – | 330 |
| 可选：终版 harness 搜索集补测 | 174 | 114 |

| 并发 C | 每轮评测时间 FULL | 每轮 SPLIT | 10 轮评测合计 FULL | 10 轮 SPLIT |
|---|---|---|---|---|
| 16 | 2.2–8.7 h | 1.4–5.7 h | 22–87 h | 14–57 h |
| 32 | 1.1–4.4 h | 0.7–2.9 h | 11–44 h | 7–29 h |
| 48 | 0.7–2.9 h | 0.5–1.9 h | 7–29 h | 5–19 h |

循环后 held-out 330 个 rollout：C=16 约 4.1–16.5 h，C=32 约 2.1–8.3 h（同一算法）。

另加每轮：ADB 最多 87 个任务（SPLIT 57）、16 并发、每任务上限 600 s × 最多 3 次（上限约 1 h/轮，实际 not found）；evolve agent 最多 500 轮对话（时长 not found）。论文：10 轮约 32 小时，96 并发、E2B（论文 §4.2）。

token：
- 原始轨迹量：README L183 “routinely >10M tokens” 每轮、论文图 2 “~10M tokens”——这是 solver 轨迹总量，ADB 读它。
- evolve agent 每轮 token：not found。上限参数：上下文 200k、每轮生成 32k、最多 500 轮、0.75 处压缩（`agents/evolve_agent/evolve_agent.yaml`）。
- ADB 每轮 token：not found。上限参数：每任务一个 agent，最多 25 轮、上下文 200k（`agent_debugger_core/runtime/agent_config.yaml`）。
- solver tokens/trial：TB2 上 not found；论文只给 SWE-bench（Table 2：seed 526k，AHE 461k）。

## 模型路由：能不能走我们 RSI run 用的 ChatGPT 订阅代理

只读代码得出（rsi-as-a-plugin 本地没有 clone；本地只有 10/15 的旧快照 `pi-rsi-bench/experiments/prism-sol61-2round-20261015/source`，solver 侧代理（PR #146）的代码不在本地）：
- 代理不是常驻服务：proposer 侧由 `proxy_session.run_session` 每个会话起一个，绑 `127.0.0.1` 随机端口，给子进程 `PI_RSI_MODEL_PROXY` / `PI_RSI_MODEL_TOKEN`；一个 token 只授权一个模型；只放行 `/v1/responses` 和 `/v1/chat/completions`；请求体原样转发；上游要求 `stream=true`；gpt-6.1-sol 在这条路上先输出 commentary 消息（pluginrsi 的 shim 专门处理）。
- evolve agent / ADB：在 lab 宿主机上跑，能连 `127.0.0.1` 代理。需要：一个外层启动器在 `run_session` 里把 `launch.sh` 当子进程跑，并把 `EVOLVE_BASE_URL`/`ADB_BASE_URL` 设成代理地址、`EVOLVE_KEY_VAR=PI_RSI_MODEL_TOKEN`。NexAU 收到 commentary 消息时怎么处理没验证。
- code agent：在任务容器里，`127.0.0.1` 是容器自己；要么用 PR #146 的每 trial 宿主代理机制（本地看不到代码，容器怎么连到宿主未知），要么另起一个容器可达地址上的代理会话（solver 模型一个 token）。另外 code agent 发 `temperature/top_p`（可 `DROP_SAMPLING=1`）、`reasoning.summary: detailed`，订阅后端接不接受没验证。
- runner 已按角色分开 base URL 和 key 变量名，换路由不用改代码；外层代理启动器没写（要读 lab 上的 rsi-as-a-plugin 代码，且是设计决定）。
- 目前确定能用的只有 Prism 这种公网 OpenAI 兼容端点（容器内可达性也没实测）。

## 验证记录（2026-11-15，lab，未调模型、未起容器）

- `push.sh`：lab 上 `.bare/*.git` 加了 `receive.shallowUpdate=true`（本地两个 clone 是 shallow，原 `ahe-run/push.sh` 第一次推被拒）；推完 ahe `182ea06`、harbor-ljh `88f855f`。
- `common/prepare_tb21_tasks.sh`：87 题写到 `~/Code/rsi-baselines/tb21-tasks`。
- `env_setup.sh`：exit 0；`harbor`/`adb` CLI、`from nexau import Agent, AgentConfig`、`ahe_evo_agent` 导入通过；docker 29.8.2、compose v5.6.0、rootless、cgroup v2。
- 容器安装模拟：lab 宿主上新 venv 按 `install_nexau_evo.sh.j2` 的 pip 行安装，`nexau-harbor --help` 和 `from nexau import Agent` 通过（宿主 Python 3.13，不是任务镜像里）。
- `DRY_RUN=1`（split、full）：打印参数和 config，不写文件。
- `CHECK_ONLY=1`（split、full）：config 加载、key 值不在解析后的 config 里、补丁后的 harbor 命令、adb 路径。
- 额外一次性检查（`deepcheck.py`）：harbor 读 `tasks-search/` 得 71 题，与 split.json 的 train 完全一致、不含 held-out；71 个 `Task()` 解析无错；workspace 初始化并 commit；evolve_agent.yaml 去掉 web 工具后 `AgentConfig.from_yaml` 通过；`config_snapshot.yaml`、`evolve_agent.yaml` 不含 key 值；shell 环境去 key 生效（ADB 侧经 `adb_shim` 也生效）。
- held-out 两向闸门：未退出时 `POSTEVAL=heldout` 拒绝；`heldout/` 存在时 `run` 拒绝。
- `collect.py`：用 AHE 自己的写入函数造了 3 轮假数据（`selftest-collect-20261115`），表格数字、归因 verdict、rollback 条目、快照和 diff 与手算一致。
- 留在 lab 的检查目录：`ahe-evo-results/check-split-20261115`、`check-split-20261115b`、`check-full-20261115b`、`check-split-20261115c`、`selftest-collect-20261115`，以及 `deepcheck.py`、`synth.py`；正式跑请用新 OUT。

## 验证记录（2026-11-16，lab，未调模型、未起容器）

- 切分：`split.json` 57 train / 30 held-out、无重叠；87 个名字都在 `common/tb21_refs.json`，digest 与 lab `tb21-generalize-seeds-pluginrsi-split-20261114/selection.json` 的 `task_refs` 全部一致；train 与该 run `eval-config.json` 的 57 题相同，held-out 与 `-heldout` run 的 30 题相同。
- `CHECK_ONLY=1`（新 OUT 在 `ahe-evo-run/.selftest-isolation/results/check-split-57-30b`）：prepare 写出 57 个软链、`run.json` `agent_sandbox=bwrap`；bwrap 预检通过（bubblewrap 0.11.1）；check ok。`deepcheck.py`：harbor 读 `tasks-search/` 得 57 题 = split.json train、不含 held-out，57 个 `Task()` 解析无错；workspace 初始化 + commit（git 已在 bwrap 里）通过。`DRY_RUN=1` 打印 `AGENT_SANDBOX=bwrap`、57/30。
- 沙箱自测 `.selftest-isolation/selftest.py`（按 runner 的方式实例化 `LocalSandbox`、调 AHE 的真实工具函数；ADB 侧用 invoke_adb 构造的环境起子进程、经 sitecustomize 打补丁）：evolve 55 pass / 0 fail，ADB 51 pass / 0 fail（含 ADB 工具列表里没有 web_search/web_read），off 2 pass / 0 fail。覆盖：tb21-tasks、held-out 任务和 tests、搜索任务 solution、pi-rsi-bench、`/srv/data16t/sizhuang`、`~/.ssh`、AHE 源码、其他实验、docker socket 在 shell 和文件工具里都 HIDDEN；curl github 和 python socket 失败；工作目录外写失败；工作目录里的软链（指向 held-out 任务、指向外部目录）读写都被拒；workspace 副本里 git status/commit、`validate_agent.py`、heredoc 正常；`evolve_agent/` 写不进；host 侧 git 的 hook 在 bwrap 里跑、看不到任务目录、环境无 key；快照复制保留软链；软链扫描报出全部植入的软链。`AGENT_SANDBOX=off`：同一任务目录 VISIBLE。run.json 写 bwrap 时用 `AGENT_SANDBOX=off` 跑 check 被拒。
- 没测：真实 agent 会话里的行为（要调模型）；read/write 的 fd 复查只做了实现，没有构造并发换软链的竞争来测。

没验证：任何模型调用（端点类型、reasoning 参数、gpt-6 系列在 NexAU 的 responses 解析）、容器内安装与 key 传递（`ps` 里看不到 key 值）、任务镜像拉取、端点从容器内可达、ADB 实际运行、整轮时长。
