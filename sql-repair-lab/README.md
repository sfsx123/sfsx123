# SQL Repair Lab

研究 Text-to-SQL 的三个问题。多修几轮能否提高最终正确率？之前几轮的结果能否预测下一轮？有了多个候选，何时停、交哪一稿？

本项目只包含客户端、分析代码和合成测试。服务器需要 Python 3.10 以上（含 3.10）、标准库 sqlite3、解压后的 BIRD 和已启动的内网模型服务。脚本不下载权重、不启动模型，也不需要安装 Python 第三方包或访问 ChatGPT。

## 在 Ubuntu 上运行

以下命令假设模型已通过兼容 OpenAI 的接口提供服务。按服务器实际情况填写数据路径、地址、模型 ID 和模型版本。把地址指向允许处理这些数据的内网服务，修复提示中包含少量查询结果。

```bash
git clone https://github.com/sfsx123/sfsx123.git
cd sfsx123/sql-repair-lab
export BIRD_ROOT=/data/T2S/data
export REPAIR_BASE_URL=http://127.0.0.1:8013/v1
export REPAIR_MODEL='Qwen3.8-27B'
export REPAIR_REVISION='checkpoint-v1'
export REPAIR_WORKERS=2

python3 --version
python3 -m unittest discover
python3 scripts/job.py check quick
python3 -m repairlab check --config configs/quick.json --probe
```

- `check` 只核对题目清单、数据库路径、划分和计划调用次数。`--probe` 另查一次 `GET /v1/models`，不推理。若服务未提供模型列表，跳过这一行。
- 接口需要支持 `POST /v1/chat/completions`、`seed` 和返回 `usage.prompt_tokens`、`usage.completion_tokens`。鉴权时由环境变量 `REPAIR_API_KEY` 提供密钥。请勿把密钥写入配置、地址或 Git。
- 默认传入 `chat_template_kwargs.enable_thinking=false`。模型不支持时，在开跑前把所用 JSON 的 `extra_body` 改为 `{}`。若报上下文超长，先检查模型服务的上下文上限和完整 schema 的长度。
- `BIRD_ROOT` 指向同时包含 train 和 dev 的共同上级目录。递归识别 `train.json`、`dev.json` 以及对应的 `<db_id>.sqlite`。支持分层解压目录。若有多份同名数据，选更具体的上级目录。

### 选择一档

| 配置 | train 题数 | dev 题数 | 每题种子 | 首次生成请求数¹ | 用途 |
|---|---:|---:|---:|---:|---|
| smoke | 30 | 0 | 1 | 120 | 检查接口、SQL 解析和评分 |
| pilot | 200 | 0 | 2 | 1,600 | 观察转移和回退，拟合停机策略 |
| quick | 200 | 100 | 2 | 3,000 | 跑通三阶段和独立重采样对照 |
| study | 1,200 | 全量 1,534 | 2 | 31,076 | 配置冻结后的主实验 |

¹ 以本项目核对的 BIRD 版本为例，未扣缓存、未加重试。每个种子先生成 1 稿，再修复 3 次。dev 复用同一初稿后还独立生成 3 次。smoke 和 pilot 只处理训练集。quick 的 dev 样本也包含在 study 中，若计划用完整 dev 作最终评测，建议只在 train 上用 smoke 和 pilot 调参，冻结方案后直接跑 study。

```bash
# 后台启动一档。首次接入建议先将 quick 换成 smoke
python3 scripts/job.py start quick
python3 scripts/job.py status quick
tail -f runs/quick/job.log
```

看到 `phase` 为 `complete` 且生成 `runs/quick/reports.zip` 表示整套流程已结束。启动器返回 PID 只表示进程已创建。若集群会在退出 SSH 时清理进程，在获准的作业或 tmux 会话内执行前台命令 `python3 scripts/job.py run quick`。前台日志直接写到终端。

### 断点续跑和离线传输

- 接口故障后检查日志。恢复服务，使用相同的环境变量重新执行原启动命令。每个生成完成的候选都会存盘。采集全部结束后进行评分，中断在评分阶段会重新评分该划分。已完整评分且校验通过的划分会复用。
- 各档默认共享 `runs/_cache`。数据、模型、代码及生成参数一致时可复用重叠候选。同一缓存只运行一个任务。更换模型权重时更新 `REPAIR_REVISION`，同时指定新的 `REPAIR_RUNS` 父目录。此变量只供 `scripts/job.py` 使用。若模型服务器复用了旧 ID，客户端无法自行发现权重变化。
- 若服务器也无法访问 GitHub，在联网电脑执行 `git clone https://github.com/sfsx123/sfsx123.git` 和 `git -C sfsx123 archive --format=zip --output=../sql-repair-lab.zip HEAD sql-repair-lab`。通过获准的文件传输方式送入内网，解压后进入 `sql-repair-lab` 目录，从设置环境变量开始执行。BIRD 和权重单独准备。
- 只有 `start` 和 `run` 会通过启动脚本调用模型。脚本不会自动上传任何结果。原始日志、题目级结果、执行预览和缓存留在服务器。汇总包中含数据库标识和统计值，外发前请检查。

## 三阶段和输出

所有相对路径以下均以 `runs/quick/` 为例。详见 [实验设计与统计口径](docs/PROTOCOL.md)。

| 阶段 | 做什么 | 优先查看 |
|---|---|---|
| 一、采集 | 强制完成各轮，保存候选 SQL、执行状态、耗时与 token，随后独立比对参考结果 | `train/manifest.json`、`train/scored.jsonl`、`train/repair/quality.json` |
| 二、诊断 | 统计首次命中、改对、改错，比较一阶、二阶和分轮模型 | `train/repair/curves.svg`、`rounds.csv`、`transitions.csv`、`markov_cv.csv` |
| 三、决策 | 仅在 train 拟合，dev 逐题回放停机和选稿，对比独立重采样 | `dev/repair/policy_report.md`、`dev/repair/policy_contrasts.csv`、`dev/matched_budget.csv` |

本地 EX 是单库结果集合匹配，忽略重复行与行序。执行成功不保证答对。策略成本来自完整轨迹上的离线回放，不能直接宣称线上实测节省。合成测试仅用于核对程序行为。

### 按阶段执行

```bash
python3 -m repairlab collect  --config configs/quick.json
python3 -m repairlab analyze  --config configs/quick.json
python3 -m repairlab fit      --config configs/quick.json
python3 -m repairlab evaluate --config configs/quick.json
```

以上四条供逐步调试。统一启动器会自动完成全部步骤并打包。手动运行模块时，用同一个 `--run-dir` 指定自定义目录，保持模型环境变量一致。`collect` 和 `analyze` 可追加 `--split train` 或 `--split dev`。如需重新打包完整流水线，执行 `python3 scripts/job.py pack quick`。
