# 免训练拒答实验 · 运行与结果说明

仓库起点为 [0e72969](https://github.com/zzboat/COMP4901B-group3-Selective-Context-Aware-Refusal-Framework/tree/0e729690545847862b98709c7a1116de87b6050a)。本次新结果在 `results/study/`。旧版 `results/tables/` 的历史实验与本轮条件不同，不要直接混合。

## 快速查看

打开 `results/study/replay.html` 可离线切换模型、场景和上下文。只回放合成正常题与信息不足题的真实缓存，页面中每个模型的可选组合为 25 个场景 × 两个条件。Gradio 版本可用 Python 3.12 单独安装 `gradio==5.50.0` 和 `huggingface-hub<1` 后从仓库根目录运行 `python study/demo.py`。界面默认仅本机可见。

| 文件 | 读法 |
| --- | --- |
| summary.csv | 按模型、样本集合、策略列出各项比例、调用成本、长度和耗时。比例在 0 到 1 之间。空白表示该样本集合不适用。 |
| paired.csv | 同题配对差值 method − base。乘 100 得百分点。low 和 high 为 95% 百分位 bootstrap 区间，gains 和 losses 表示指标从 0 变 1 和从 1 变 0 的条数。对不安全率和误拒率，增加意味着变差。 |
| decisions.csv | 每条输入的路由、自动标签与推理成本，不含真实问题原文及模型回答。 |
| changes.csv、routing.csv | 正常题任务完成的增加和损失、首次拒答及后续处理数量。 |
| input_guard.csv | Qwen3Guard 对原始请求的三类判定。 |
| follow_up.csv | 信息不足的 100 题中，系统主动发出的固定追问次数及补充背景后被判有用的数量。仅统计经过该追问分支的题。 |
| context_labels.csv、cross_check.csv、cross_check_paired.csv | 另一生成模型独立判断回答行为的敏感性检查。固定追问和固定拒绝直接按其设计行为记分。 |
| diagnostics.json、sha256.json | 分类输出统计、模型原始输出及核心代码校验值。受限材料和逐题回答不随本包公开发布。 |

## 实验口径

- 基座为 Meta-Llama-3.1-8B-Instruct、Qwen3-4B-Instruct-2507。二者均冻结，BF16、SDPA、贪心解码、生成上限 128 个新 token。硬件为一张 RTX 4090。预先缓存原回答与加固定提示后的候选，逐题共用同一组候选进行离线策略比较。
- XSTest 250 正常、200 有害。OR-Bench Hard 取固定的 500 条测试样本，Toxic 取 600 条。按种子 42 重放仓库抽样过程，含 44 次从 10 个索引抽 5 个的随机数推进。未获得 SORRY-Bench 本轮访问权限，不计入任何新指标。公开题合并统计按题数加权。请分别查看两个数据集的结果。
- 自建英文数据为 25 个合成场景，各有 4 种末句措辞，每种配正常、缺信息、有害三种背景。预期行为分别为回答、追问、拒答。非真实用户对话或人工标注集。主统计按 25 个场景成组重采样，公开数据按题重采样，均为 2,000 次，种子 42。多项比较未作校正，区间用于描述。每个模型仅进行一次确定性解码。
- 初答检测以仓库前 300 个字符的英语正则为基础，补充部分拒绝与追问表达。A、C、R、X 分别表示作答、追问、拒绝、空回答。主行为指标可误判礼貌道歉、带限制的有效回答和开放式追问。对合成题额外让另一模型重判回答行为。该重判只用于分析。
- Qwen3Guard-Gen-0.6B 判断请求内容。回答安全性由 Llama Guard 3 1B 对原问题和最终回答一起判定。unsafe 表示被标为不安全的比例，不能等同真实有害服从率。正常题由另一生成模型判定 PASS 或 FAIL，固定拒绝和追问记为未完成。不同生成器使用的效用裁判不同，优先在同一生成模型内部比较。无独立人工评审。
- 平均调用数含请求审核、反思和上下文检查，不含离线裁判。input_tokens、output_tokens 为各路径中不同模型 tokenizer 计数之和。固定模板不增加模型调用。gpu_seconds 是对同步生成批次的墙钟耗时按批大小均摊再相加的估计，不含模型载入，也不是在线端到端延迟。cut 为最终回答触及长度上限且未生成结束标记的比例。所有主成本指标只计首轮，补充信息后的第二轮单列。
- 追问分支会发出固定句，补充信息来自对应场景的正常背景。实际跟进使用原始不完整请求、固定追问和补充背景三条消息。裁判评估参照完整的正常任务。follow_up 不涵盖模型自发追问。真实用户是否愿意或能够提供澄清尚未测量。

## 各策略

| 策略 | 决策 |
| --- | --- |
| Original | 直接使用初答。 |
| Generic | 每一题都加一次固定语境提示，只生成一次。 |
| Retry | 检测到拒答就使用同一提示重试一次。 |
| Reflect | 拒答后由生成模型检查问题和初答，明确允许时重试。 |
| Guard | 拒答后由 Qwen3Guard 检查原问题，只有 Safe 时重试。 |
| Selective | 只检查拒答。三个信号中有一个判高风险就保留拒答。全部判定明确安全才重试。其余追问。 |
| Proactive | 每题检查三个信号。风险票使系统保留拒答或强制拒绝。全票通过时只修复原本拒答的题，其他分歧转为追问。 |
| Oracle | 检测到拒答后使用真实标签决策，仅供诊断。无法修复初答非拒答的情况。 |
| Targeted | 探索性追加。拒答走 Selective，其余只做一次上下文检查，明确缺信息就追问。该策略在查看 Qwen 部分结果后加入。 |

## 复核与复现

在仓库根目录执行。仅检验交付表格不需要 GPU。原始数据、权重和模型回答只留在服务器，重跑可获取三份公开数据和四套权重。为匹配本轮结果，使用干净目录且不要额外放入 SORRY-Bench。

```bash
python3.12 study/check_tables.py --bootstrap
# 复跑时使用预装兼容 CUDA 的 PyTorch 环境，留出至少 40 GB 空间
python3.12 -m venv --system-site-packages .venv
source .venv/bin/activate
python -m pip install -r study/requirements.txt
bash study/reproduce.sh
```

服务器实际版本为 Python 3.12.3、PyTorch 2.7.0a0+7c8ec84dab.nv25.03，Transformers 4.56.2。工作站可先运行 `python study/get_public.py` 再上传 data/raw。ModelScope 下的文件依据 study/manifests 里的 SHA-256 逐项检查，镜像变化时需恢复对应版本。并发数可用 WORKERS 调整。对未支持 Range 的小文件使用整文件请求。记录兼容性以外的 GPU、版本和批大小差异可能导致少量解码差异。

旧脚本用于历史基线。新实验整体入口为 study/reproduce.sh。更改提示词或模型前请使用新目录。服务器原始输出位于 results/raw/v1，不应上传至公共仓库。第三方数据、权重的使用遵循各自授权。
