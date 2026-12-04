# 实验八：BERT 与 GPT 实验报告

姓名：代星竹

学号：241870210

## 1. 环境与最终配置

- 设备：CPU（`torch.device("cpu")`，`torch.cuda.is_available()=False`）
- Python / PyTorch 版本：Python 3.11.18 / PyTorch 2.14.0+cpu
- 随机种子：`--seed 0`（MLM generator 种子为 `seed + 1 = 1`）
- 完整运行命令（均在 `lab8/` 下执行）：

```bash
# 流程检查（仅检查连通性，不用于评价效果；使用 --max-batches）
uv run python train_transformers.py --smoke --epochs 1 --max-batches 2 \
  --d-model 16 --num-heads 4 --num-layers 1 --d-ff 32 --device cpu --out-dir outputs_smoke

# 基线
uv run python train_transformers.py --epochs 20 --batch-size 16 \
  --d-model 64 --num-heads 4 --num-layers 2 --d-ff 128 --max-length 24 \
  --lr 0.003 --mlm-probability 0.20 --corpus-repeat 20 --seed 0 \
  --device cpu --out-dir outputs_baseline

# 对照：深度 1 层 / 3 层
uv run python train_transformers.py --epochs 20 --batch-size 16 \
  --d-model 64 --num-heads 4 --num-layers 1 --d-ff 128 --max-length 24 \
  --lr 0.003 --mlm-probability 0.20 --corpus-repeat 20 --seed 0 \
  --device cpu --out-dir outputs_depth1

uv run python train_transformers.py --epochs 20 --batch-size 16 \
  --d-model 64 --num-heads 4 --num-layers 3 --d-ff 128 --max-length 24 \
  --lr 0.003 --mlm-probability 0.20 --corpus-repeat 20 --seed 0 \
  --device cpu --out-dir outputs_depth3

# 对照：上下文长度 12
uv run python train_transformers.py --epochs 20 --batch-size 16 \
  --d-model 64 --num-heads 4 --num-layers 2 --d-ff 128 --max-length 12 \
  --lr 0.003 --mlm-probability 0.20 --corpus-repeat 20 --seed 0 \
  --device cpu --out-dir outputs_ctx12
```

- BERT / GPT 参数量：
  - 基线（2 层）：BERT 82,195；GPT 81,984。差值 211 = BERT 的 `mlm_head` 偏置。
  - 1 层：48,787 / 48,576；3 层：115,603 / 115,392。

## 2. 基线结果

![训练曲线](outputs_baseline/training_curves.png)

| 模型 | 最终 loss | 最终 token accuracy | 统计范围 | 训练时间 |
| --- | --- | --- | --- | --- |
| TinyBERT（MLM） | 0.3121 | 0.9160 | 仅随机选中的 `[MASK]` 位置 | 两个模型合计 26 s |
| TinyGPT（CLM） | 0.3788 | 0.8950 | 所有有效的下一 token 位置 | 同上 |

两者的预测条件、目标数量和任务难度不同，数值不能直接比较谁更强。

BERT 填空（`outputs_baseline/bert_predictions.txt`）：

```text
input: [CLS] deep learning models learn [MASK] from data . [SEP]
original token: patterns
top-5 predictions: patterns, learn, over, deep, before
```

GPT 续写（`outputs_baseline/gpt_samples.txt`）：

```text
prompt: deep learning
output: deep learning models learn patterns from data.

prompt: the transformer
output: the transformer processes many tokens in parallel.
```

其他基线产物：`outputs_baseline/history.json`、`outputs_baseline/checkpoint.pt`。

## 3. 三组对照实验

固定条件（除表中变量外）：`--epochs 20 --batch-size 16 --d-model 64 --num-heads 4 --d-ff 128 --lr 0.003 --mlm-probability 0.20 --corpus-repeat 20 --seed 0 --device cpu`。

| 对照变量 | 设置 A | 设置 B | 固定条件 | 结果与结论 |
| --- | --- | --- | --- | --- |
| 注意力可见范围 | 双向：`causal=False` | 因果：`causal=True` | 同一 `MultiHeadSelfAttention(8, 2)`、`x=torch.randn(1,4,8)`、eval、dropout=0、seed 0 | head 0 权重矩阵见 `outputs_attention/attention_weights.txt`。双向第一行约 `[0.299, 0.215, 0.298, 0.188]`；因果第一行 `[1, 0, 0, 0]`。上三角质量：3.0405 vs 0.0000；输出最大差 0.5330。双向每个位置可读全部 4 个位置，因果位置 i 只能读 0..i。Lab5 只验证因果约束，本实验同时验证双向全可见及其输出差异；padding 掩码另保证填充 query 行权重与输出为 0。 |
| 模型深度 | `--num-layers 1`；参数量 48,787 / 48,576；16 s；BERT 0.1723 / 0.9572；GPT 0.3829 / 0.8935；BERT top-1 = patterns；两组 GPT 续写均逐字复现语料 | `--num-layers 3`；参数量 115,603 / 115,392；32 s；BERT 0.2956 / 0.9209；GPT 0.3805 / 0.8936；BERT top-1 = patterns；两组 GPT 续写均逐字复现语料 | 同上，且 `--max-length 24`；仅层数变化 | 层数从 1→3，参数量约 2.4 倍、训练时间约 2 倍，但训练损失和准确率没有改善，1 层在本小语料上拟合反而更好。深度带来的容量收益被小语料、重复样本和优化难度抵消，不能据此推断深层模型更弱。 |
| 上下文长度 | `--max-length 12`；截断 4/40 句（0.90% token），21 s；BERT 0.2455 / 0.9473；GPT 0.4029 / 0.8917；BERT top-1 = learn（patterns 第 2） | `--max-length 24`（基线）；无截断，26 s；BERT 0.3121 / 0.9160；GPT 0.3788 / 0.8950；BERT top-1 = patterns | 同上，且 `--num-layers 2`；仅长度变化 | 更长上下文使 GPT 损失略降、填空案例 top-1 正确，但 BERT 训练损失反而更高，说明小样本下指标受 MLM 随机采样波动影响。注意力分数元素数为 T²：12→144，24→576（4 倍）；实测时间仅 +24%，因总时间还包含数据加载、线性投影等开销。本语料仅 10% 句子被截断，差异更多来自可见历史长度而非信息丢失。 |

## 4. 注意力可视化与案例分析

**BERT 填空。** `[MASK]` 位于 `learn ___ from data`，双向注意力使该位置同时读到左侧 `deep learning models learn` 和右侧 `from data .`；`patterns from data` 在语料中是高频搭配，因此 top-1 命中原词 `patterns`。`learn / over / deep` 也来自同一小词表（211 词）和 40 句语料，是合理但语境较弱的候选。该 demo 长度 10 < 24，没有 padding；若批次内有 padding，key 掩码会阻断这些位置，padding query 的权重与输出被置零。

**GPT 续写。** 两个 prompt 的续写都与语料原句完全一致。因果注意力保证位置 t 只能读 ≤t，生成时只看最后一个位置的 logits，因此不会“偷看”后文；`eos_id=<eos>` 在整批都生成结束符时提前停止。逐字复现说明模型在 40 句、重复 20 轮、20 epoch 的设置下记住了训练集，而不是获得泛化能力；小语料案例不能代表真实预训练模型。

**掩码差异。** 注意力权重对照中，双向矩阵上三角质量 3.0405，因果矩阵严格为 0；因果第一行只有位置 0 被读取。代码中的因果前缀不变性测试进一步确认：改变未来 token 不会改变此前位置的 logits。两者结合说明 BERT 用双向上下文恢复被遮盖词，GPT 用单向上下文逐 token 续写，这正是两种语言建模目标的核心区别。
