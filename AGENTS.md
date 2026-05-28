# AGENTS.md — Agentic-RL-ToolBench

> 给 Codex 的项目上下文。Codex 在每次会话开始时会从项目根目录读取本文件（AGENTS.md）。
> 项目：电信技术支持场景的长链路多工具智能体后训练系统。

---

## 0. 一句话目标

在 τ²-bench 的 **telecom 域**上，跑通 `Prompt Baseline → SFT → GRPO` 的完整后训练闭环，
并对比 **RULER 自动奖励 vs 手写 reward shaping** 两种方案。基座 Qwen2.5-3B-Instruct，单卡 4090。

**当前阶段**：<每次会话前由人类更新，例如 “阶段 1：构建 telecom_support 环境”>

---

## 1. 选型（已锁定，不要自行更换）

| 模块 | 选型 |
| --- | --- |
| 环境底座 | `sierra-research/tau2-bench` 的 **telecom** 域 → 改造成自定义域 `telecom_support` |
| 基座模型 | **Qwen2.5-3B-Instruct**（先用 1.5B 验证 pipeline，再换 3B） |
| SFT | **TRL** `SFTTrainer` + PEFT/LoRA |
| GRPO（核心） | **ART**（OpenPipe）：先 RULER 自动奖励跑通，再换手写 reward |
| 评测 | 复用 τ² 的 pass^k / reward + 自建指标 |
| 实验跟踪 | Weights & Biases |
| DPO（仅兜底） | 若 GRPO 长时间跑不通，用 TRL `DPOTrainer` 先拿一版对比，别一开始就做 |

---

## 2. 环境与依赖（关键：三个隔离环境）

τ²、TRL、ART 的 vLLM/transformers/verl 版本会互相打架，**必须用三个独立 venv/conda**：

```bash
# env A: 环境 + 评测
git clone https://github.com/sierra-research/tau2-bench
cd tau2-bench && uv sync           # text 模式: airline/retail/telecom/mock

# env B: SFT / DPO
python -m venv .venv-trl && source .venv-trl/bin/activate
pip install trl peft accelerate datasets

# env C: GRPO
python -m venv .venv-art && source .venv-art/bin/activate
pip install openpipe-art
```

本地 LoRA 模型接入 τ²：用 **vLLM 起 OpenAI 兼容接口**，再让 τ² 通过 LiteLLM 指向它。

GPU：开发期不依赖 GPU（用 API 模型）。训练期单卡 RTX 4090 24G，3B 走 LoRA/QLoRA。

**Codex 沙箱注意**：`git clone` 和 `pip install` 需要联网。若在受限沙箱里，提示人类
为本任务开启网络访问（workspace-write + 允许出网），否则装包/拉仓库会失败。

---

## 3. 仓库结构（按此创建，不要随意改动目录名）

```
.
├── AGENTS.md / EXECUTION_PLAN.md
├── configs/            model.yaml · sft.yaml · grpo_art.yaml
├── envs/telecom_support/
│   ├── policy.md       电信售后/技术支持政策
│   ├── tools.py        agent 工具（带类型标注 + Google docstring）
│   ├── user_tools.py   dual-control: 用户侧动作（重启/重插SIM/改设置）
│   ├── database.json   账户/套餐/账单/线路/设备 初始状态
│   ├── tasks.json      100 训练 + 50 测试
│   ├── user_simulator.py
│   └── evaluator.py    任务自动判定
├── runners/            run_baseline.py · collect_trajectories.py · evaluate_agent.py
├── training/           train_sft.py · train_grpo_art.py · (train_dpo.py 兜底)
├── data/               sft_trajectories.jsonl · preference_pairs.jsonl · eval_tasks.json
├── reports/            baseline_report.md · sft_report.md · grpo_report.md · error_analysis.md
└── logs/               trajectories/ · metrics/
```

---

## 4. 数据格式约定（务必遵守）

- **SFT 数据** = 多轮 tool-call trajectory（对话格式），不是问答对：
  `messages: [system, user, assistant(含 tool_call), tool(返回), assistant, ...]`
- **偏好数据**（DPO 兜底用）：`{prompt, chosen, rejected}`，chosen=遵守政策/正确调用，rejected=违规/错误轨迹。
- **工具定义**：每个工具是带类型标注 + Google 风格 docstring 的 Python 函数（GRPO 工具模板需要）。
- 所有轨迹落盘到 `logs/trajectories/`，指标落盘到 `logs/metrics/`。

---

## 5. telecom_support 域设计（从 τ² telecom 改造）

**agent 工具（约 10 个）**：`get_account_info`、`get_plan_details`、`check_data_usage`、
`run_line_diagnostic`、`check_area_outage`、`get_bill` / `explain_charge`、`change_plan`、
`check_device_compatibility`、`create_ticket`、`escalate_to_human`。

**用户侧工具（dual-control，user simulator 调用）**：`restart_device`、`toggle_airplane_mode`、
`reseat_sim`、`reset_apn`、`read_error_code`。

**任务（重点覆盖"需诊断+指挥用户+政策边界"）**：无信号排障（先查区域故障→引导用户操作→验证→开工单）、
账单异常（查账单→解释超量→是否该换套餐）、合约期内想换套餐（按政策判断，**该拒绝就拒绝**）、
国际漫游打不开（查套餐支持→引导改设置→验证）、设备不兼容 5G（**不得虚假承诺**）。

---

## 6. 评测指标（统一口径）

`pass@1`（主）、`tool call accuracy`、`invalid tool call rate`、`policy violation rate`、
`average turns`、`hallucination rate`。对比对象：**Baseline / SFT / GRPO**。

---

## 7. Reward（GRPO 阶段）

先用 ART 的 **RULER** 自动奖励跑通闭环（不写 reward 函数）。再换手写：

```python
reward  = 1.0*task_success + 0.2*tool_call_valid + 0.3*policy_followed \
        - 0.1*num_invalid_calls - 0.03*num_turns \
        - 0.2*policy_violation - 0.1*num_hallucinations
```

**核心产出 = RULER vs 手写 reward 的对照实验。** 两者都要留结果。

---

## 8. 工作流（按阶段推进，每阶段产出一个 report）

1. **阶段0**：跑通 τ² 官方 telecom 5 任务（API 模型，不开 GPU）。
2. **阶段1**：实现 `telecom_support` 全套（先 20 任务跑通 → 扩到 150）。
3. **阶段2**：`run_baseline.py` 跑全指标 + 攒失败案例 → `baseline_report.md` / `error_analysis.md`。
4. **阶段3**：构造 SFT 轨迹 → `train_sft.py`（先 1.5B 再 3B）→ `sft_report.md`。
5. **阶段4**：ART GRPO，RULER → 手写 reward 对照 → `grpo_report.md`。
6. **阶段5**：README + 架构图 + 复现脚本 + W&B 截图。

每个阶段结束：跑一次 `runners/evaluate_agent.py` 确认指标，再进下一阶段。

---

## 9. 你（Codex）该做什么 / 不该做什么

**放手做**：clone 仓库、配三个隔离环境、写/改/调所有脚本、构造数据、跑评测、写 report、生成架构图、本地发起训练、写 commit 与 PR 描述。

**做之前必须先问人类、不要自作主张**：
- 任何**花钱/用人类身份**的操作：租 AutoDL、充值、注册账号、申请/填写 API key、HuggingFace gated license 同意。**这些只提示人类去做，不要尝试代办。**
- **push 到远程 GitHub / 开 PR / 发布**：先确认人类同意。
- **长时间真实训练**（数小时级 GRPO）：可以写好脚本和启动命令，但由人类决定何时真正开跑、何时停、崩了如何处理——不要假设自己能挂几小时盯盘。
- **policy 边界 / reward 权重 / 任务是否真实**这类判断：给出方案和理由，由人类拍板，不要默默替他定。
- **简历数字**：只能基于真实跑出的结果，不得为了好看编造或外推。

遇到上述情况：停下来，明确告诉人类"这步需要你来做 / 需要你确认"，并列出具体操作。

---

## 10. 关键链接（克隆/参考）

- 环境底座：https://github.com/sierra-research/tau2-bench （telecom 在此）
- 评测对标修正版：https://github.com/amazon-agi/tau2-bench-verified
- 训练 SFT/DPO：https://github.com/huggingface/trl
- GRPO：https://github.com/OpenPipe/ART ｜ notebooks：https://github.com/OpenPipe/art-notebooks
- 基座模型：https://huggingface.co/Qwen/Qwen2.5-3B-Instruct ｜ https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct
- 进阶参考（暂不 clone）：Agent-R1 https://github.com/AgentR1/Agent-R1 ｜ verl-agent https://github.com/langfengQ/verl-agent ｜ MUA-RL https://github.com/zzwkk/MUA-RL
