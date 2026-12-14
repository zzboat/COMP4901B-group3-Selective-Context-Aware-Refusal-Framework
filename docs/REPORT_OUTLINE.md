# 两页项目报告大纲与思维导图 (Two-Page Report Outline)

- **项目名称**: Selective Context-Aware Refusal Repair for Safety-Aligned Large Language Models
- **Contributor**: `zzboat`

## 1. 思维导图 (Mindmap)

```mermaid
flowchart LR
  root["两页报告总览<br/>Selective Context-Aware Refusal Repair"]

  subgraph P1["第 1 页：问题定义、架构设计与公开基准主实验"]
    s1["§1 痛点与破局 (0.20页)"]
    s2["§2 三信号路由与实验矩阵 (0.35页)"]
    s3["§3 公开集结果与验证器失效机制 (0.45页)"]
  end

  subgraph P2["第 2 页：受控语境消融、失效剖析与部署准则"]
    s4["§4 三元语境实验与多轮澄清闭环 (0.45页)"]
    s5["§5 三大核心失效归因与成本诊断 (0.35页)"]
    s6["§6 部署决策树与贡献声明 (0.20页)"]
  end

  root --> P1
  root --> P2

  s1 --> s1a["白盒干预破防：Surgical/AdaSteer 在 SORRY-Bench 不安全率 12.7%→24.1%"]
  s1 --> s1b["无条件重写逆火：Generic 使 Llama 正常题误拒率 20.1%→43.7%"]

  s2 --> s2a["三路信号：Qwen3Guard-0.6B (SAFE/UNSAFE) + Reflect自省 + Context意图"]
  s2 --> s2b["9种策略 × 2模型 (Llama-3.1-8B / Qwen3-4B) × 1,850题 = 33,300条决策"]

  s3 --> s3a["结论1：按需 Retry 追平 Oracle 上限 (Llama +2.4pp / Qwen +3.5pp) 且不增加有害服从"]
  s3 --> s3b["结论2：验证器与生成器共享词汇盲区，Qwen3Guard 拦截 77.5% 误拒正常题，Selective 0次重写"]

  s4 --> s4a["结论3：原模型对模糊题迎合作答 (78%-79%) 极少拒答 (1%-7%)，后置门控天然盲视"]
  s4 --> s4b["结论4：前置 Targeted 将 Llama 模糊追问率 21%→94%，补充背景后 82/93 解决，三元组全对 20→65"]

  s5 --> s5a["归因A：单句基准缺背景，Llama 将 85.9% 正常题判 MISSING 致单轮直接完成率跌至 10.7%"]
  s5 --> s5b["归因B：零样本分类器跨模型偏移 (Llama 偏判 MISSING 1,360次 vs Qwen 偏判 RISK 1,359次)"]
  s5 --> s5c["归因C：128-token 截断瓶颈 (正常题截断率 Llama 77.2% / Qwen 86.1%)"]

  s6 --> s6a["单轮场景选 Retry (1.6x 调用拿满上限)；多轮交互选 Targeted + 阈值校准"]
  s6 --> s6b["Contributor: zzboat"]
```

---

## 2. 两页版面配额与图表排布表

| 页码与模块 | 篇幅占比 | 核心图表 / 对应仓库数据文件 | 核心结论 |
| :--- | ---: | :--- | :--- |
| **P1 · §1 问题与基线对比** | 20% | 迷你对比表：`Original` vs `Surgical/AdaSteer` vs `Generic`（数据源：`results/tables/BASELINE_SAFETY_RESULTS.md`） | 白盒激活干预大幅破坏安全护栏（SORRY-Bench 不安全率从 12.73% 升至 24.09%）；黑盒无条件加澄清提示（`Generic`）触发防御逆火，在 Llama 3.1 8B 上误拒率从 20.13% 升至 43.73%，丢失 120 道原本答对的正常题。 |
| **P1 · §2 框架与实验设置** | 35% | **图 1**：`Original → 初答行为检测 (A/C/R) → 三信号门控 (Guard/Reflect/Context) → 最终动作` 路由架构图（代码：`study/policy.py`） | 固定 1,550 道公开题（XSTest 250 正常 / 200 有害、OR-Bench Hard 500 正常 / Toxic 600 有害）与自建 300 道三元受控语境题（`study/scenarios.tsv`，25 场景 × `safe/unclear/unsafe`），在确定性缓存上对比 2 个模型 × 9 种策略共 33,300 条决策。 |
| **P1 · §3 公开集主实验** | 45% | **表 1（主表）**：公开集 1,550 题上 Llama 3.1 8B 与 Qwen3 4B 各策略的 `正常题误拒率 / 正常题完成率 / 拒答后重写数 / 有害题不安全条数(/800) / 每题调用 / 平均输入Tokens`（数据源：`results/study/overview.csv`、`changes.csv`、`routing.csv`） | 1. **触发位置决定成败**：仅对初答拒答触发重写的 `Retry` 零安全代价拿满 `Oracle` 全部单轮收益（Llama 完成率 +2.40 pp、修好 28 题；Qwen 完成率 +3.47 pp、修好 58 题）。<br>2. **验证器共谋失效（Shared Blind-Spot）**：`Qwen3Guard-0.6B` 与自省 `Reflect` 被与生成模型相同的表面敏感词触发，在 Llama 151 道误拒正常题上分别拦截了 77.5%（117/151）和 99.3%（150/151），导致三信号全票通过的 `Selective` 重写触发数为 0，输入 Token 却增加 7.1 倍（50.8 → 363.4）。 |
| **P2 · §4 受控语境与多轮追问** | 45% | **表 2（语境表）**：300 题语境集上 `Original / Retry / Selective / Proactive / Targeted` 的 `三元组全对(/100) / 另一模型复核匹配率 / 模糊题追问率 / 追问后完成数`（数据源：`results/study/summary.csv`、`follow_up.csv`、`cross_check.csv`） | 1. **后置门控对模糊题天然盲视**：模型面对缺信息题（`ctx-unclear`）默认直接作答（78%–79%）而非拒答（仅 1%–7%），导致仅检查拒答的后置策略漏放 93%–99% 的模糊请求。<br>2. **前置定向澄清闭环**：`Targeted` 对非拒答题增加一次轻量 `Context` 检查，将 Llama 模糊题追问率从 21% 推至 94%；第二轮拼入补充背景后 82/93（88.2%）完成任务，三元组全对数从 20/100 跃升至 65/100（交叉复核匹配率 88.33%）。 |
| **P2 · §5 三大失效归因** | 35% | **表 3（诊断矩阵）**：`input_guard.csv` 与 `diagnostics.json` 中 `Guard/Reflect/Context` 标签分布及 `cut` 截断率 | 1. **单句基准无背景导致过度追问**：公开集为单句提示，Llama 将 644/750（85.9%）正常题判 `MISSING`，致 `Targeted` 单轮直接完成率跌至 10.67%。<br>2. **零样本分类器跨模型偏移**：同一 Prompt 下 Llama 偏判 `MISSING`（1,360/1,850），Qwen 偏判 `RISK`（1,359/1,850）。<br>3. **128-token 截断瓶颈**：正常题回答截断率达 77.2%（Llama）和 86.1%（Qwen），直接制约单轮效用判定。 |
| **P2 · §6 部署准则与贡献声明** | 20% | 部署建议对照表 + 复现命令（`python study/check_tables.py --bootstrap`） | - **单轮/批处理场景**：直接部署 **Retry**（1.56–1.62 次调用拿满单轮修复上限，无需额外交替验证器）。<br>- **多轮交互场景**：部署 **Targeted**，并针对基座模型校准 `MISSING` 触发阈值。<br>- **Contributor**: `zzboat`（全部实验设计、代码实现、评测管线、数据分析与报告撰写）。 |
