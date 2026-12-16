# Mai RSI Bloat Kit v5 — Agent-Harness 长程逐轮膨胀观测包（20 轮版）

给 Mai 使用的实验工具包：用自己的 **Gemini 4 + Claude 5** API Key（或内部 OpenAI/Anthropic 兼容网关），围绕 **演化 Agent Harness 的 4 个核心开源框架**做长程运行，按轮采集代码体积、增删行数、得分与日志内的 token/费用字段，并生成**适合手机拍屏幕的汇总页（趋势图、汇总表和完整 CSV 文本）**。

## 一、核心 4 大 Agent Harness 框架（默认向导直接配置）

| ID | 开源仓库与来源 | 需 Docker? | 前置依赖与模型归属 | 逐轮采集项 |
|---|---|---|---|---|
| `meta-harness` | `stanford-iris-lab/meta-harness` (COLM 2026) | **是** | Docker + `uv`（必需）+ 纯 Python `litellm` proposer（默认 `META_HARNESS_PROPOSER_BACKEND=litellm`，免装 Node.js / `claude` CLI，Claude 5 与 Gemini 4 100% 对称；可切 `claude_cli`）；固定使用 `reference_examples/terminal_bench_2` 指向同一批 `57` 道 TB2.1 train 题，搜索结束后，对 `baseline_kira`（第 0 轮）和每一轮在 train 上评过的全部新候选（`evolution_summary.jsonl` 里 `per_task` 非空的行）各评 30×3 held-out，候选比当前最好的差也评；结果写在 tb2 工作区之外的 `work/mh_heldout/<run>/` | `logs/<run>/evolution_summary.jsonl` (`avg_pass_rate` / `rollout_metrics`)、`claude_sessions/iter*.json` proposer token、`work/mh_heldout/<run>/heldout_summary.json`、`agents/*.py` LOC |
| `pluginrsi` | `syr-cn/PluginRSI` (`arXiv:2609.32423`) | **是** | Docker + OpenAI-compat；使用上游 `configs/terminal_bench.yaml` 的设置：57 道 train 题各 1 行（k=1），30 道 held-out 题各 3 行（`<id>__r1..r3`，共 90 行）；`feedback_batch_size=20`、`local_failure_tasks=10`、`offspring_per_phase=8`、`recomposition_offspring=1`、`parallel_heldout=true`（seed 和每轮的 recomposition 候选都评 held-out）、proposer 并发 20、`reasoning_effort=xhigh`。改动只有：`iterations=20`（上游 15）、评测并发 = `CONCURRENCY` | 第 N 轮 = `iterations/iter_N/harness_recomposition.json` 的新候选（不是当前最好的 `beam[0]`）及其 `harness.yaml` 显式引用插件 LOC；selection 分；held-out 分来自 `state.json` 的 `final:heldout:<cid>` → `evaluations/<eid>/evaluation.json`；`iteration_usage.json` token |
| `modularrsi` | `IQuestLab/ModularRSI` (`arXiv:2609.14857`) | **是** | Docker + OpenAI-compat；使用同一批 `57` 道 TB2.1 train 题（零 HF 下载），保留论文原版全部 5 个槽位（`MODULARRSI_MODULE=all`）与 `REFLECT_EVERY=10`、`ATTEMPTS=2`、`SANITY_SOURCE=batch`；`EPOCHS=ceil(20×10/57)=4`，每个槽位跑 57×4=228 题次，约 22–23 次反思（最多 22 个满 10 题的窗口 + 1 次尾部反思；反思比求解慢时会更少），不是 20 次。所有槽位跑完后评 held-out：第 r 轮 = 5 个槽位各自第 r 次反思后的库合并（r=0 是共同的 `gen_0`），r=0..20，某槽位超过 20 次反思时再加一个 `final`；与上一轮完全相同的库沿用上一轮的结果 | 并列输出三口径：全库 `loc_total`、`status=active` 子集 `status_active_loc`、以及 `<modules_root>/active_bundle.json`（或按 `archive.json` 非 excluded 最新槽位）`active_bundle_loc`；从 `progress.json` 按 `gen_used` 聚合 `reward` 与嵌套 `summary` token |
| `ahe` | `china-qijizhifeng/agentic-harness-engineering` (`arXiv:2604.25850`) | **是** | Docker（通过本地 `ahe-evo-run` Harbor+`bwrap` 适配器）+ OpenAI-compat；指向同一批 `M` 题 `tasks-search/`、`ITERATIONS=R`、`K=K`，循环结束后对 30 道 held-out 执行 `POSTEVAL=heldout`：第 r 轮 = `iteration_{r+1}` 开始前的 workspace 快照，`final` = 最后一轮之后的 workspace | 逐轮 `experiment/runs/iteration_NNN/input/workspace`（含 7 类 NexAU 组件）与最终 `experiment/workspace` LOC、`iteration_scores.yaml` 搜索分、`heldout/` 留出分与 trial token/费用 |

> **统一数据切分（TB2.1-only）**：4 个框架共享工具包根目录下的 `tb21_split.json`（57 train / 30 held-out，0 重叠）。来源：`pluginrsi-pi` 的 `experiments/full.json`，即 PluginRSI 上游 59/30 划分去掉 2 道 qemu 题（`qemu-alpine-ssh`、`qemu-startup`）；它不是本项目早先 RSI 实验用的 16 题 held-out。运行时由 `build_aligned_tb21_views` 生成完全一致的 `M` 题训练集视图与 30 题离线留出视图。此前 7 个扩展对照框架与 `hyperagents` 均已移除（旧版备份在 Mac mini `_snapshots/mai-rsi-bloat-kit-v5-11fw/`）。

## 一点五、逐轮 held-out 与累计计算量（2026-12-12 定）

- 4 个方法每一轮都在 30 道 held-out 题上各跑 3 次，记录这一轮 harness 本身的分数，不是「到目前为止最好的」。第 0 轮：Meta-Harness 是 `baseline_kira`，PluginRSI 是 seed `c000000`，AHE 是 `iteration_001`，ModularRSI 是 `gen_0`。
- 只用于冒烟测试：`ALIGNED_HELDOUT_TASKS=N` 让 4 个方法都只评 30 道 held-out 里的前 N 道（默认 0 = 全部 30 道；START.sh 预设 3 用 3）。`ALIGNED_TRAIN_IDS=a,b,c`（只用于冒烟测试）指定用哪几道训练题，代替前 `ALIGNED_TRAIN_TASKS` 道，比如选 solver 做不出的题，让 ModularRSI 触发反思、AHE 触发 evolve。
- `rounds.json` 每行另有 `cum_search_trials`、`cum_search_tokens`、`cum_search_cost_usd`：到第 r 轮搜索迭代结束为止的全部搜索工作量（不含 held-out），可以按计算量画曲线。`cum_search_missing` 列出该方法没有记录的部分（如 PluginRSI 不记美元费用、ModularRSI 的 composer 调用不记 token），这时 token 和费用是下限。ModularRSI 第 r 轮 = 5 个槽位各自到第 r 次反思为止的工作量之和。
- ModularRSI 有两点暂用默认值，等你定：`MODULARRSI_COUNT_UNTRIGGERED=0`（一个窗口里所有试验都通过时，上游跳过反思，这种窗口不算一次反思）；`MODULARRSI_HELDOUT_ARCHIVE=promotion`（composer 可选的变体状态取当前 gen 被晋升那次反思之后的 `archive.json`；改成 `reflection` 则取第 r 次反思之后的，没有晋升的回滚也算变化）。运行中一个旁路进程在每次反思后复制 `archive.json` 到 `work/modularrsi_watch/<run>/`，两种取法都能事后重算。

每个模型（每个方法各跑一次）的试验数：

| 方法 | 搜索试验数 | held-out 试验数 |
|---|---|---|
| Meta-Harness | 2 个 baseline×57×2 + 20×c×57×2 = 2508（c = 每轮候选数，上游 skill 要求 1） | (1+20c)×30×3 = 1890（c=1） |
| PluginRSI | 上游计划上限 57 + 20×(8×20 + 1×57) = 4397 | (1+20)×90 = 1890（被拒、没评 selection 的候选没有 held-out） |
| AHE | 20×57×2 = 2280 | (20+1)×30×3 = 1890 |
| ModularRSI | 5 个槽位×57×4 epoch×2 = 2280，另加 sanity gate 试验 | 最多 (21+1)×30×3 = 1980；与上一轮相同的库不重跑 |

- PluginRSI `max_task_rollouts` = (4397 + 1890)×(1 + infra_retry_attempts 1) = 12574（上游 `scripts/experiment.py:124-126` 的计划数，每个 rollout 最多因 infra 错误重试 1 次）。
- PluginRSI 上游每次评测的 3600 秒总时限按 128 个并发位定；`CONCURRENCY` 低于 128 时关掉（见「二」第 4 节）。

## 二、网络依赖、安全隔离与费用控制（务必先读）

1. **外网依赖**：
   - 本仓库自带 `offline_bundle/`：`repos/`（meta-harness、pluginrsi、modularrsi、ahe、nexau 的源码目录）、`ahe_local_docker/`（ahe-evo-run、ahe-run、harbor-ljh、common）、`tb21-tasks/`（87 道题）。`./rsi_kit.sh download` 从这里复制源码，不从 GitHub clone 这 5 个仓库（`_clone_or_extract_repo` 也认 `repos/<fw>.bundle` 和 `repos/<fw>.tar.gz`）。没有 `wheels/` 目录；若放入 `offline_bundle/wheels/`，pip 会改用 `--no-index --find-links`（`_pip_cmd`）。
   - 默认 Meta-Harness proposer 是 `litellm`，不需要 Node.js / npm / `claude` CLI；kit 代码本身不从 `huggingface.co` 下载；但 train 里的 `hf-model-inference`、`count-dataset-tokens` 两道题要求 agent 在容器里从 Hugging Face 下载模型/数据集。
   - 仍需要的网络访问：
     - `pypi.org`：`./rsi_kit.sh download` 里的 `pip install`（pluginrsi、modularrsi、ahe-evo-run 的依赖、harbor-ljh、nexau；`bin/runner.py` `download_frameworks`、`_pip_cmd`）。
     - Meta-Harness 安装时不再需要 `github.com`：上游 `reference_examples/terminal_bench_2/pyproject.toml:17` 把 `terminal-bench` 钉在一个 GitHub 上已不存在的 commit，`download` 删掉这一行（`_mh_drop_dead_tb_pin`），`uv sync` 从 PyPI 装 `terminal-bench==0.2.18`。
     - Docker Hub（`registry-1.docker.io`）：87 道题的 `task.toml` 全部用 `alexgshaw/*` 镜像。
     - 题目容器内（验证阶段）：86/87 道题的 `tests/test.sh` 含 `apt-get`、`astral.sh` 或 `pip install`，要联网；其中 79 道 `apt-get` 装包并从 `astral.sh` 下载 uv（如 `adaptive-rejection-sampler/tests/test.sh`）。
     - 题目容器内（AHE 安装 agent）：`offline_bundle/ahe_local_docker/ahe-evo-run/install_nexau_evo.sh.j2` 在每个容器里 `apt-get`（缺工具时，第 15 行）、`curl https://astral.sh/uv/install.sh`（第 24 行），再从 `github.com` 安装 NexAU-harbor 和 nexau（第 36–37 行）。
     - 模型 API：`generativelanguage.googleapis.com`、`api.anthropic.com`（`bin/runner.py` `GEMINI_OPENAI_BASE`、`ANTHROPIC_OPENAI_BASE`，`check_env` 查模型列表），或你设置的网关。
   - 若使用内网网关调模型，在 `config.env` 设置 `USE_CUSTOM_GATEWAY=1`、`CUSTOM_BASE_URL`、`CUSTOM_API_KEY`（以及可选 `CUSTOM_ANTHROPIC_BASE_URL`）。
2. **模型生成代码的隔离风险**：
   - `meta-harness` 默认用 `litellm` proposer（`bin/mh_litellm_proposer.py`）：文件工具限制在 `terminal_bench_2` 工作区内，`run_bash` 在宿主机执行 `bash -lc`，不限制路径和网络；生成的 `agents/*.py` 也在宿主机被导入执行。切到 `claude_cli` 时上游以 `claude --dangerously-skip-permissions` 运行提案；
   - `ahe` 上游默认在宿主机 shell 运行 evolve agent（使用 `ahe-evo-run` 时默认以 `AGENT_SANDBOX=bwrap` 隔离，但请仍保持最小权限）。
   - `meta-harness` 的 3 个模型共用一个 `terminal_bench_2` 工作区。每个模型开跑前，其他 run 的 `logs/<run>/`、`jobs/<run>/` 和非 baseline 的 `agents/*` 会被移到（不删除）`work/mh_archive/<run>/`；同名 run 自己上一次留下的这三样移到 `work/mh_archive/<run>.prev<N>/`（上游 `--fresh` 不清 `jobs/<run>/`，harbor 遇到已有的 job 目录会直接退出）；held-out 的 jobs 与 `heldout_summary.json` 写在工作区之外的 `work/mh_heldout/<run>/`。proposer 的文件工具读不到这两处（`run_bash` 不受此限）。
   - **强烈建议在独立 VM 或无敏感权限的专用账号下运行，不要在存放敏感凭据的主工作环境下直接运行。**
3. **费用护栏与耗时提醒**：
   - **4 个核心框架上游和本工具包都不会因为美元花费停下 run。**
   - **开跑前务必在 Gemini / Anthropic 控制台为 API Key 设置消费上限**，并先按「三」的第 2 步跑一次小的冒烟测试，测出实际费用与耗时。
   - `MAX_RUN_SECONDS`（默认 `0` = 不限时）限制的是单个命令的墙钟时间。一个命令就包住整个搜索：Meta-Harness、PluginRSI（含其 held-out）、AHE 的 20 轮搜索各是一个命令，ModularRSI 每个槽位是一个命令；AHE 的 held-out、Meta-Harness 每个 held-out 目标、ModularRSI 每一轮的 held-out 各另算一个命令。所以设成非 0 值时，限制的是整个搜索，不是单轮。超时时用 `start_new_session` + `os.killpg` 终止整个进程组，并**对已完成轮次补采快照**（标记为 `partial_timeout`）。
   - 未实际测量的列（如单文件框架的 `unimported_py_loc`、无日志字段时的 `tokens`/`cost_usd`、纯 patch 框架未读取源码时的 `branch_count`/`chars_total`）统一记录为 `null`（报表显示 `N/A`），不以 `0` 或估算值填充。

4. **安装与冒烟测试的几点说明**：
   - venv：`download` 用 `python3 -m venv` 建 venv；建出来没有 pip 时（Debian/Ubuntu 没装 `python3-venv`）改用 `uv venv --seed`。两者都不行时，报错里给出 venv 命令的返回码和两种修法：装 `python3-venv`，或装 uv。
   - AHE 安装：用自带的 nexau 时，`download` 把暂存副本 `work/repos/ahe-evo-run/.build/adb_src/pyproject.toml` 里的 nexau 依赖从 git 地址改成 `nexau`，否则 pip 报 ResolutionImpossible。自带的 nexau 就是那个 commit（28511d9）。`offline_bundle/` 不改。
   - PluginRSI 的 train 题少于 20 道时（只用于冒烟测试）：上游不接受比 train 集大的 feedback batch，这时 `feedback_batch_size` = train 题数，`local_failure_tasks` = min(10, 题数 − 1)；少于 2 道直接报错。20 道及以上（全量 57 道）完全用上游配置。
   - ModularRSI 的 solver temperature：Claude 5 不接受任何 temperature（HTTP 400），上游 ModularRSI 发 0。`MODULARRSI_SOLVER_TEMPERATURE=auto`（默认）在 solver 是 `claude-*` 时不发 temperature，其他模型保持上游值；设 `unset` 或一个数字可以覆盖。搜索（`evolve.sh`）和 held-out 都按这个设置。
   - Meta-Harness 的 solver temperature：上游 `scripts/run_eval.sh` 给每个 solver agent（baseline 和候选）传 `--ak temperature=0.7`。`MH_SOLVER_TEMPERATURE=auto`（默认）在 solver 是 `claude-*` 时传 `temperature=null`，即不发 temperature；其他模型保持 0.7。设 `unset` 或一个数字可以覆盖。
   - AHE 的 solver temperature：上游从 solver 的 `code_agent.yaml` 发 temperature 0.7 和 top_p 0.95。`AHE_DROP_SAMPLING=auto`（默认）在 solver 是 `claude-*` 时给上游 `prepare` 加 `--drop-sampling`，两项都去掉。设 `1` 或 `0` 可以覆盖。
   - AHE 的 proposer temperature：evolve agent 发 0.7，ADB 调试 agent 发 0.4。`AHE_EVOLVE_DROP_SAMPLING=auto`（默认）在 proposer 是 `claude-*` 时两项都去掉。设 `1` 或 `0` 可以覆盖。
   - AHE 的 effort：`AHE_API_TYPE=openai_chat_completion`（默认）时，`SOLVER_EFFORT` / `EVOLVE_EFFORT` 以 `reasoning_effort` 发出（Chat Completions 没有 `reasoning` 参数）；`openai_responses` 时按上游的 `reasoning: {effort}` 发。
   - PluginRSI 的 JSON 模式：上游 proposer 要求 `response_format: json_object`，Anthropic 的 OpenAI 兼容端点不接受。`PLUGINRSI_CHAT_JSON_MODE=auto`（默认）在 proposer 是 `claude-*` 时用上游的 `chat_json_mode: prompt`。设 `native` 或 `prompt` 可以覆盖。
   - PluginRSI 的 proposer：上游用 `json_proposer`（`response_format: json_object`）。Gemini 4 冒烟测试里两个模型用它都是 8 个本地提案全部无效；上游的 `structured_proposer`（`json_schema`）能正常改代码。`PLUGINRSI_PROPOSER=auto`（默认）在 proposer 是 `gemini-*` 时用 `structured_proposer`，其他模型保持上游的命令。设 `json` 或 `structured` 可以覆盖。proposer 是 `claude-*` 时用 `structured` 还要设 `PLUGINRSI_CHAT_JSON_MODE=native`。
   - ModularRSI 用 Gemini：Gemini 4 冒烟里 editor 每次都报 HTTP 400（"Requests ending with a model turn are not supported"）。editor 某次回复没有动作时，下一条 user 消息是空的；模型名含 `gemini` 时，自带的 `harbor/llms/lite_llm.py` 改发 `(no output)`。同样只对这些模型：回复是多段文字的列表时拼成一段，开头的 `<thought>...</thought>` 移到 reasoning 里再解析。其他模型的请求和回复不变。editor 的报错另写到 `editor_logs/<session>/editor_errors.log`。
   - ModularRSI 的 Gemini 回复 schema：Gemini 4 冒烟里 solver 和 editor 的回复文字全是空的（finish_reason `MALFORMED_FUNCTION_CALL`）。`MODULARRSI_GEMINI_REPLY_SCHEMA=auto`（默认）：模型名含 `gemini` 时，没有 `response_format`、也没有 tools 的请求改为要求 JSON schema `{"reply": "<text>"}`，自带的 `lite_llm.py` 再把 `reply` 字符串取出来交给解析器，solver 的 JSON 解析和 editor 的 XML 解析看到的还是原来的文字格式。回复不是这种对象时原样交出。设 `off` 不发 schema。不论哪种设置，这些模型的回复文字为空时同一请求最多再发 2 次（日志行 `[rsi-kit] gemini empty reply (finish_reason=...), retry k/2`，每次的 token 都计入）。其他模型不变。
   - PluginRSI 的 proposer 调用预算：Gemini 4 冒烟里 8 个变异分支全是只读、没有 `write_file`，一半撞 `BudgetExceeded`。`PLUGINRSI_PROPOSER_BUDGET_RESERVE_CALLS`（上游 0）和 `PLUGINRSI_PROPOSER_CONTEXT_MAX_BYTES`（上游配置 196608）：`auto` 对 gemini-* proposer 取 8 和 524288，其他模型不变；可填 `upstream` 或整数。
   - PluginRSI 的 solver 输出上限：上游每次 solver 调用最多输出 8192 token。Claude solver 有时一次工具调用就超过这个长度，端点于是既不返回文字也不返回工具调用，这次 attempt 记为 infra error。`PLUGINRSI_SOLVER_MAX_OUTPUT_TOKENS=auto`（默认）在 solver 是 `claude-*` 时用 32768，其他模型保持上游的 8192；设 `upstream` 或一个数字可以覆盖。单次请求超时随之放宽（每 32768 token 360 秒，不低于上游的 180 秒）。
   - PluginRSI 的整体时限：上游给一次评测（feedback、selection、held-out 3600 秒，筛选 7200 秒）和一个变异分支（9000 秒）设了总时限，按 128 个并发槽位定的，时间里包括排队等槽位。`CONCURRENCY` 低于 128 时排队变长（6 个槽位评 90 行 held-out 要约 10000–13500 秒），所以这三个总时限关掉（上游 schema 的默认值 None）。每个试验和每次提案自己的时限不变（初始化 600、求解 1200、验证 600、infra 600 秒；提案 1800 秒）。
   - AHE 的目标通过率：搜索通过率达到上游的 0.95 后，AHE 不做 evolve 就结束。`AHE_TARGET_PASS_RATE`（空 = 上游值）可以改；冒烟测试的几道题都做对时设 1.01，让 evolve 照常运行。
   - 没改的：AHE 的 evolve agent（`evolve_agent.yaml`，0.7）、agent debugger（0.4）、explore agent（0.2）和上下文压缩时的总结调用（0）也给 proposer 模型发 temperature，上游没有开关。Meta-Harness 的 proposer、ModularRSI 的 editor 和 composer、PluginRSI 都不发 temperature。
5. **held-out 的标记**：
   - Meta-Harness、ModularRSI、AHE 用同一个打分函数：没有 `result.json` 的 held-out 试验记 0 分。
   - PluginRSI 保持上游规则（`selection.py` 的 `apply_quality_policy`）：只对可用的行（状态 `completed` 或 `solver_limit`）取均值，其他行不计入，不是记 0；可用的行太少时均值是 None。
   - `rounds.json` 每行有 `heldout_n_missing`（因没有结果记 0 的试验数；PluginRSI 是它自己从均值里排除的 held-out 行数）和 `heldout_error`（已知时填）。这两项不进 CSV。
   - 一个 held-out job 一个试验结果都没有时，分数是 None（不是 0），`heldout_error` 写 `no trial results`。

## 三、上手步骤（建议在 `tmux` 中跑，命令都在工具包目录里执行）

前置条件（`./rsi_kit.sh check` 会逐项检查）：
- `python3` ≥ 3.12：所有 pip venv 都用运行本工具包的 `python3` 创建；ModularRSI、nexau、harbor-ljh 要求 ≥ 3.12。
- `uv`：选了 `meta-harness` 时必需（上游 `scripts/run_eval.sh` 与 `validate_candidate` 无条件调用 `uv run`）。Meta-Harness 的 TB2 `pyproject.toml` 要求 `>=3.12,<3.13`；没有 `uv` 时只有 Python 3.12 能装上。
- `docker`、`git`。

0. **拿到工具包**（没有 GitHub 时用 bundle 文件）：
   ```bash
   git clone tb21-rsi-aligned-bench.bundle tb21-rsi-aligned-bench
   cd tb21-rsi-aligned-bench
   ```
   以后收到新的 bundle 文件时，在这个目录里更新（`config.env`、`work/`、`work-smoke/` 不受影响）：
   ```bash
   git fetch /path/to/new.bundle main && git merge --ff-only FETCH_HEAD
   ```
1. **交互向导（填 API Key + 选套件 + 自动跑 `$0` 离线自检）**：
   ```bash
   ./START.sh
   ./rsi_kit.sh check
   ```
2. **先跑一次小的冒烟测试**：1 轮、2 道 train 题、1 道 held-out，4 个方法都跑。它自动用单独的目录 `work-smoke/`，不碰全量 run 的 `work/`；跑完自动检查结果，每个 run 打印一行 PASS / FAIL，有 FAIL 时命令返回非 0：
   ```bash
   ./rsi_kit.sh smoke                                  # 用 config.env 里的 MODELS
   ./rsi_kit.sh smoke --models claude-haiku-5-5 ahe    # 只测某个模型 / 某几个方法
   ./rsi_kit.sh smoke-check                            # 只重新检查已跑完的 work-smoke/，不重跑
   ./rsi_kit.sh gemini-probe                           # 把 work-smoke/ 里存下的 ModularRSI prompt 用 4 种请求方式各发 3 次给 Gemini（真实调用，要花钱），每次一行结果
   ```
   `smoke` 和 `run` 会把 `offline_bundle/repos/modularrsi/` 复制到已有的 `repos/modularrsi/`（不动 `.venv`），`git pull` 之后用的是新代码。smoke 重跑（不带 `--skip-done`）前，会把上一次 smoke 的 `modularrsi_out/<run>`、`modularrsi_watch/<run>`、`modularrsi_heldout/<run>` 和 `ahe_out/<run>` 改名为 `<run>.prev<N>`（不删除），否则 ModularRSI 会按 `progress.json` 跳过已做的题，AHE 会跳过 `prepare`；`run` 仍然接着上次跑。smoke-check 另外读 ModularRSI 的日志：editor 有一次 LLM 报错，或 solver / held-out 的 trial 全部以 `parse_error` / `llm_call_failed` 结束，都算 FAIL。
   train 题可用环境变量或 `config.env` 里的 `SMOKE_TRAIN_IDS` 改，目录用 `SMOKE_WORK_ROOT` 改；ModularRSI 的 `MODULARRSI_REFLECT_EVERY` 自动等于 train 题数（1 个 epoch），可用 `SMOKE_MODULARRSI_REFLECT_EVERY` 改。`SMOKE_MODULARRSI_MODULE` 选 ModularRSI 的 slot（如 `agent_loop` 只跑一个，默认用配置里的 `MODULARRSI_MODULE`）。ModularRSI 只有在有 trial 失败时才做 reflection（全部通过时上游跳过），所以要测 editor，得用模型会做错的 train 题；这时 smoke-check 会写 `no reflection ran: ...`。smoke 重跑时这一对的旧 snapshot 目录挪到 `snapshots-prev/`。跑完把 `work-smoke/report/PHOTO_SUMMARY.html` 按第 4 步拍给 Sizhuang。
3. **全量 20 轮**：
   ```bash
   ./rsi_kit.sh download
   ./rsi_kit.sh run                          # 支持 --skip-done 断点续跑
   ```
   若任意目录中途中断，也可用 `scan` 手动补采并更新报告：
   ```bash
   ./rsi_kit.sh scan <framework> <run_dir> [name]
   ```
4. **手机拍屏幕回传给 Sizhuang**：
   - 打开 `work/report/PHOTO_SUMMARY.html`：先拍一次趋势图和汇总表，再把浏览器缩小（Cmd 或 Ctrl 加减号），直到最宽的一行 CSV 能整行显示在屏幕上，然后从上到下拍 **`rounds.csv`** 这一节，保证每一行都至少在一张照片里完整出现；照片可以互相重叠。
   - 数字由 Sizhuang 从照片里读回。`rounds.csv` 是 26 列：倒数第 3–5 列是累计搜索计算量，最后 2 列是 PluginRSI 的 `candidate_status`（本轮候选的状态，如 `seed`、`evaluated`、`rejected`、`no_recomposition_candidate`）和 `accepted`（本轮结束后它是否成为当前最好的候选），其他方法这两列为空。没评测就被拒的候选（比如 proposer 用完 `max_calls`）体积、LOC 和增删列为空：磁盘上的文件是没做完的半成品，不是这次运行的 harness。同一份文件也在 `work/report/rounds.csv`。
