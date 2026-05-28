# Agentic-RL-ToolBench · 项目执行文档（你的版本）

> 面向电信技术支持场景的长链路多工具智能体后训练系统
> 卖点：完整后训练闭环 + 评测体系 + RULER vs 手写 reward 对照实验。规模真实，不堆术语。

版本：v1-final · 维护者：<你的名字> · 更新：<日期>

---

## 1. 为什么是 telecom，不是电商

电商客服（退货退款）是最常见的 agent demo，简历上显得普通，而且偏简单——baseline 往往已经做得不错，**RL 没有提升空间可展示**，这对后训练岗是减分项。

改用 τ²-bench 的 **telecom（电信技术支持）域**：

- **不烂大街**：τ²-bench 最新加入的域。
- **展示 dual-control（双向控制）**：客服不能直接操作用户手机，必须"引导用户重启/重插 SIM/改设置，再验证"。`诊断 → 指挥用户 → 验证 → 升级` 的长链路比"查订单→退款"难得多，**RL 提升空间大、前后对比好看**。
- **policy 边界丰富**：合约期能不能换套餐、设备不兼容能不能虚假承诺——天然适合训"该拒绝就拒绝"。

> 想要难度拉满可换 airline 域（基础经济舱"先升舱再改签"那种绕弯 policy，公认最难）。telecom 在"有意思 + 有 RL 空间 + 不烂大街"上最平衡。

---

## 2. 技术栈（单一选型，已锁定）

| 模块 | 选型 | 一句话理由 |
| --- | --- | --- |
| 环境底座 | `sierra-research/tau2-bench` 的 **telecom** 域 → 自定义 `telecom_support` | 现成 policy/tools/tasks/user simulator/自动判定 |
| 基座模型 | **Qwen2.5-3B-Instruct**（1.5B 仅调试用） | 4090 单卡 LoRA 可跑 |
| SFT | **TRL** SFTTrainer + LoRA | HF v1 稳定 |
| GRPO（核心） | **ART**（含 RULER 自动奖励） | harness + 自动奖励，最快跑通 agentic RL |
| 评测 | τ² 判定 + 自建指标 | 不重造轮子 |
| 显卡 | **1×RTX 4090 24G**（AutoDL） | 真实闭环不靠堆算力 |
| 跟踪 | Weights & Biases | |

唯一保留的双路：**RULER 自动奖励 vs 手写 reward**——这是核心实验，不是备选。
DPO 仅作兜底：GRPO 长时间跑不通时，用 TRL DPO 先拿一版对比。

---

## 3. 数据流

```
用户模拟器(LLM) ⇄ Agent(被训模型) ──tool call──▶ agent工具 / 数据库
        │（dual-control: 用户也能 重启/重插SIM/改设置）        │
        ▼                                                     ▼
   多轮诊断对话                                          线路/账户状态变化
        └───────────────┬─────────────────────────────────────┘
                        ▼
                 任务自动判定(success/fail)
                        │
   Prompt Baseline ──▶ SFT ──▶ GRPO(RULER→手写reward) ──▶ 三阶段对比
```

---

## 4. telecom_support 域设计

**agent 工具（约 10）**：`get_account_info`、`get_plan_details`、`check_data_usage`、
`run_line_diagnostic`、`check_area_outage`、`get_bill`/`explain_charge`、`change_plan`、
`check_device_compatibility`、`create_ticket`、`escalate_to_human`。

**用户侧工具（dual-control）**：`restart_device`、`toggle_airplane_mode`、`reseat_sim`、
`reset_apn`、`read_error_code`。

**任务（覆盖诊断 + 指挥用户 + 政策边界）**：
- 无信号排障：查区域故障 → 引导用户操作 → 验证 → 不行开工单
- 账单异常：查账单 → 解释超量费 → 是否该换套餐
- 合约期内想换套餐：按政策判断，**该拒绝就拒绝**
- 国际漫游打不开：查套餐支持 → 引导改设置 → 验证
- 设备不兼容 5G：**不得虚假承诺**

规模：100 训练 + 50 测试。

---

## 5. 评测指标

`pass@1`（主）、`tool call accuracy`、`invalid tool call rate`、`policy violation rate`、
`average turns`、`hallucination rate`。对比：**Baseline / SFT / GRPO**。

---

## 6. Reward（GRPO 阶段）

1. 先用 ART **RULER** 自动奖励跑通（不写 reward）。
2. 再换手写：
```
reward = 1.0*success + 0.2*tool_valid + 0.3*policy_followed
       - 0.1*invalid_calls - 0.03*turns - 0.2*policy_violation - 0.1*hallucination
```
3. **做 RULER vs 手写 reward 对照实验 → 单独写一篇博客。** 这是最值钱的亮点。

---

## 7. 分阶段计划（4–5 周，每阶段都有可展示产出）

| 阶段 | 周期 | 做什么 | 验收 | GPU |
| --- | --- | --- | --- | --- |
| 0 环境跑通 | 1–2 天 | 跑通官方 telecom 5 任务，读懂四件套 | 5 任务有对话+工具日志+判定 | **不开** |
| 1 建环境 | 3–7 天 | 实现 `telecom_support`，20→150 任务 | 任务可跑，判定准确 | 不开 |
| 2 Baseline | 8–10 天 | API 模型跑全指标 + 攒失败案例 | baseline/error report | 4090 起 |
| 3 SFT | 11–15 天 | TRL SFT+LoRA，先 1.5B 再 3B | 指标优于 baseline + sft report | 1×4090 |
| 4 GRPO | 16–25 天 | ART：RULER → 手写 reward 对照 | 三组对比表 + grpo report | 1×4090 |
| 5 打包 | 26–28 天 | README/博客/复现脚本/W&B | 仓库可一键复现 | A100*（选） |

\* 仅最终冲指标时换 1×A100 80G。

---

## 8. 已知坑

1. **三个隔离环境**（tau2 / trl / art），版本会打架，别装一起。
2. 本地 LoRA 模型接 τ²：vLLM 起 OpenAI 兼容口 → LiteLLM 指过去。
3. GRPO 工具模板需前缀保留；用 Qwen2.5 时确认工具模板正确，否则轨迹错乱。
4. 3B GRPO 显存紧：rollout 用 vLLM、训练 LoRA/QLoRA，必要时降 batch / 缩 rollout 长度。
5. SFT 数据是 tool-call trajectory（对话格式），不是问答对。

---

## 9. 简历 bullet

```
Agentic-RL-ToolBench：电信技术支持场景的长链路多工具智能体后训练系统
独立开发者 | GitHub

- 基于 τ²-bench 双向控制（dual-control）范式构建电信技术支持多工具环境，设计线路诊断、
  账单解释、套餐变更、设备兼容性检查等 10+ 工具及用户侧操作，支持"诊断→指挥用户→验证→
  升级"的长链路多轮交互与轨迹记录。
- 基于 Qwen2.5-3B-Instruct 搭建 Prompt Baseline → SFT → GRPO 后训练 pipeline，LoRA 完成
  工具调用轨迹监督微调，优化长链路任务中的状态遗忘与政策违规。
- 基于 ART 接入 GRPO，对比 RULER 自动奖励与手写 reward shaping（任务成功、工具合法性、
  政策一致性、轮数成本、幻觉惩罚），提升长链路任务完成率。
- 构建 pass@1、tool accuracy、policy violation rate 等评测指标，输出训练日志、失败案例
  分析与可复现实验报告。
```

**诚实边界**：真实规模（3B/LoRA/单卡 4090/150 任务），不抄 A800、72B、+37% 这类。
卖点是完整闭环 + RULER vs 手写 reward 对照，不是模型多大。

---

## 10. 全部链接

**必克隆（v1）**
- 环境底座（telecom）：https://github.com/sierra-research/tau2-bench
- 评测对标修正版：https://github.com/amazon-agi/tau2-bench-verified
- SFT/DPO：https://github.com/huggingface/trl
- GRPO：https://github.com/OpenPipe/ART ｜ notebooks：https://github.com/OpenPipe/art-notebooks
- 模型：https://huggingface.co/Qwen/Qwen2.5-3B-Instruct ｜ https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct

**安装**
```bash
# 环境+评测
git clone https://github.com/sierra-research/tau2-bench && cd tau2-bench && uv sync
# SFT/DPO（独立 venv）
pip install trl peft accelerate datasets
# GRPO（独立 venv）
pip install openpipe-art
```

**进阶参考（暂不 clone，看 README）**
- Agent-R1：https://github.com/AgentR1/Agent-R1 （原版 https://github.com/0russwest0/Agent-R1）
- verl-agent：https://github.com/langfengQ/verl-agent
- veRL 底座：https://github.com/volcengine/verl
- AgentGym-RL：https://github.com/WooooDyy/AgentGym-RL
- MUA-RL：https://github.com/zzwkk/MUA-RL

**评测集/数据（后期）**
- BFCL（在 gorilla 内）：https://github.com/ShishirPatil/gorilla
- Search-R1：https://github.com/PeterGriffinJin/Search-R1
- AppWorld：https://github.com/StonyBrookNLP/appworld
- ACEBench：用名字在 GitHub 搜确认官方仓库再用（路径未核实）

---

## 11. 哪些事只有你能做、Claude Code 干不了

Claude Code 能包办所有"键盘上的工程活"。但下面这几类性质决定了只能你来：

1. **花钱 / 用你身份 / 法律同意**：租 AutoDL、绑卡充值、注册账号、申请 API key、HF gated license 同意。它只能提示，不能代办。
2. **长时间真实训练监控**：它能写好脚本和启动命令，但几小时的 GRPO 跑不跑、何时停、崩了重来——你来盯、你来决定。
3. **判断与品味的拍板**：policy 边界（哪些必须拒绝）、任务真不真实、reward 权重往哪调。它给方案，你拍板。
4. **你的信誉**：简历数字真不真实、措辞夸不夸大、面试能不能把"为什么这么设计 reward""RULER vs 手写谁赢了为什么"讲清楚。**它帮你做完，面试官问的是你懂不懂——这是项目全部价值的落点。**
5. **对外发布**：push 到你的 GitHub、发博客、投简历。账号和决定都是你的。

一句话分工：**花钱、用你身份、需真人长时间盯、需你负责的——你来；其余工程实现——交给 Claude Code。**
