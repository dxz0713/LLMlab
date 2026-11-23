# 实验六:生成对抗网络实验报告

## 1. 实验配置

- 硬件与设备:NVIDIA GeForce RTX 4060 Laptop GPU,Windows 11 Home China,`device=cuda`(`--device` 使用默认值 `auto`,运行时自动选中 CUDA;各 checkpoint 的 `args` 中 `device='auto'`)。
- Python / PyTorch 版本(由 `uv run --no-sync python -c "import sys, torch; print(sys.version, torch.__version__, torch.version.cuda, torch.cuda.is_available())"` 实测):

  ```
  3.11.18 (main, Oct 26 2026, 14:08:50) [MSC v.1944 64 bit (AMD64)] 2.14.1+cu130 13.0 True
  ```

  即 Python 3.11.18、PyTorch 2.14.1+cu130、CUDA 13.0,`torch.cuda.is_available()` 为 True。
- 最终运行命令(四次训练;已与四个 `checkpoint.pt` 中保存的 `args` 逐一核对,完全一致):

  ```bash
  uv run --no-sync python train_gan.py --epochs 10 --batch-size 128 --z-dim 100 --base-channels 32 --lr 0.0002 --beta1 0.5 --real-label 1.0 --seed 0 --out-dir outputs-baseline

  uv run --no-sync python train_gan.py --epochs 10 --batch-size 128 --z-dim 32  --base-channels 32 --lr 0.0002 --beta1 0.5 --real-label 1.0 --seed 0 --out-dir outputs-zdim32

  uv run --no-sync python train_gan.py --epochs 10 --batch-size 128 --z-dim 100 --base-channels 32 --lr 0.0002 --beta1 0.9 --real-label 1.0 --seed 0 --out-dir outputs-beta1-09

  uv run --no-sync python train_gan.py --epochs 10 --batch-size 128 --z-dim 100 --base-channels 32 --lr 0.0002 --beta1 0.5 --real-label 0.9 --seed 0 --out-dir outputs-smoothing
  ```

- 随机种子:`--seed 0`(`seed_everything` 同时设置 `random.seed`、`torch.manual_seed` 与 `torch.cuda.manual_seed_all`)。
- 数据集:Fashion-MNIST 训练集**全量** 60000 张(`src/data.py` 中 `train=True`,`smoke=False`),**未使用 `--max-batches` 截断**(四个 checkpoint 的 `args` 均为 `max_batches=None`),batch-size=128、`drop_last=False`,即每个 epoch 约 469 个 batch。

## 2. 基线结果

基线配置 z_dim=100、beta1=0.5、real_label=1.0。最终一轮(epoch 10)指标(读自 `outputs-baseline/history.json`,保留 4 位小数):

| 指标 | 数值 |
| --- | --- |
| D loss | 1.1833 |
| G loss | 0.9480 |
| D(real) | 0.5752 |
| D(fake) | 0.4235 |
| diversity | 0.5252 |

训练过程:D loss 从 0.7251 平滑升至 1.1833,G loss 从 1.5368 平滑降至 0.9480,约在第 4~5 epoch 交叉,无振荡。第 1 轮样本网格为无结构的白色噪声团;第 5 轮已能辨认 T 恤、鞋等轮廓;第 10 轮样本网格中 T 恤、运动鞋、短靴、长裤、手提包等类别清晰可辨且互不相同,diversity 全程稳定在 0.50~0.54。

损失曲线:

![基线损失曲线](outputs-baseline/loss_curve.png)

第 10 epoch 固定噪声(64 张)样本网格:

![基线最终样本网格](outputs-baseline/samples_epoch_010.png)

潜空间插值(10 帧):从一件白色短袖状样貌渐变到扁平鞋状团块,整体过渡连续,但中段(第 4~6 帧)出现细条纹状伪影,说明潜流形的连续性尚未完全学稳。

![基线潜空间插值](outputs-baseline/latent_interpolation.png)

## 3. 三组对照实验

四个配置最终 epoch 指标汇总(各自 `history.json` 第 10 条记录):

| 配置 | D loss | D(real) | D(fake) | G loss | G score | diversity |
| --- | --- | --- | --- | --- | --- | --- |
| baseline(z=100, β1=0.5, real=1.0) | 1.1833 | 0.5752 | 0.4235 | 0.9480 | 0.4152 | 0.5252 |
| z_dim=32 | 1.3132 | 0.5318 | 0.4673 | 0.8141 | 0.4575 | 0.5498 |
| beta1=0.9 | 0.6482 | 0.7631 | 0.2341 | 2.0407 | 0.2023 | 0.4716 |
| real_label=0.9 | 1.2251 | 0.5149 | 0.3841 | 1.0435 | 0.3760 | 0.5330 |

对照表:

| 对照变量 | 设置 A | 设置 B | 其他条件 | 主要现象与结论 |
| --- | --- | --- | --- | --- |
| 潜变量维度 | `--z-dim 32` | `--z-dim 100`(基线) | epochs=10、batch=128、base-channels=32、lr=2e-4、beta1=0.5、real-label=1.0、seed=0、全量数据 | z=32 时 D loss 更高(1.3132 vs 1.1833)、G loss 更低(0.8141 vs 0.9480)、diversity 略高(0.5498 vs 0.5252),曲线同样平滑;z=32 的样本网格与插值(衬衫→长袖)反而更连贯。结论:在 Fashion-MNIST 这类简单数据上 32 维潜变量未引发崩塌、对抗更平稳,但样本细节丰富度受容量限制,与基线互有胜负。 |
| Adam beta1 | `--beta1 0.5`(基线) | `--beta1 0.9` | 同上,仅改 beta1 | beta1=0.9 前期判别器过强:d_real 长期 0.87 左右、d_fake 仅 0.11~0.13,g_loss 前 6 轮钉在 ~3.0 不降;第 7 轮起才回落至 2.0407,样本网格到 ep10 仍偏糊、带棋盘噪声,diversity(0.4716)为四组最低。结论:beta1=0.9 使小模型下 G 追赶滞后,10 epoch 内清晰度明显不如基线。 |
| 单边标签平滑 | `--real-label 1.0`(基线) | `--real-label 0.9` | 同上,仅改 real-label | real_label=0.9 最终 d_real=0.5149(略低于基线 0.5752),与"向 0.9 而非 1.0 训练"相符;d_fake=0.3841、G loss=1.0435、diversity=0.5330,曲线形态与基线几乎相同、无振荡,ep10 样本清晰多样。结论:轻度单边平滑降低了判别器自信度但保持对抗平衡,10 轮内未见明显质量增益,也未引入不稳定。 |

三组对照的曲线与最终样本网格(证据图):

| z_dim=32 | beta1=0.9 | real_label=0.9 |
| --- | --- | --- |
| ![zdim32 曲线](outputs-zdim32/loss_curve.png) | ![beta1-09 曲线](outputs-beta1-09/loss_curve.png) | ![smoothing 曲线](outputs-smoothing/loss_curve.png) |
| zdim32 样本网格(ep10):![zdim32 样本](outputs-zdim32/samples_epoch_010.png) | beta1=0.9 样本网格(ep10):![beta1-09 样本](outputs-beta1-09/samples_epoch_010.png) | smoothing 样本网格(ep10):![smoothing 样本](outputs-smoothing/samples_epoch_010.png) |

## 4. 训练诊断

以下判断基于逐一实际查看四个配置的 `samples_epoch_001/005/010.png`、`loss_curve.png`、`latent_interpolation.png`,并对照各 `history.json` 数值。

**(1) 判别器过强:beta1=0.9 配置存在,且只此一组。** 
证据:`outputs-beta1-09/history.json` 第 1~6 轮 d_real 始终在 0.865~0.888、d_fake 低至 0.106~0.133(离 1/0 很近),g_loss 约 2.85~3.04 长时间不降;其 `loss_curve.png` 呈"D loss 低位(0.26~0.65)、G loss 高位(≈3.0)"的大间隔平行形态,与讲义"判别器过强"特征完全吻合。图像证据:`samples_epoch_005.png` 仍多为无细节的白色衬衫状团块(明显差于同轮次的基线网格),`samples_epoch_010.png` 虽出现鞋、裤等类别但整体偏糊、带棋盘状高频噪声。不过它并未持续冻结:第 7~10 轮 d_real 降到 0.7631、d_fake 升到 0.2341、g_loss 降到 2.0407,属"判别器早期过强、后期部分自平衡"。

**(2) 模式崩塌:四个配置均未观察到。
** 数值证据:`diversity`(`src/metrics.py` 中固定 64 噪声样本的逐像素标准差均值)十轮间无骤降——基线 0.4999→0.5252、zdim32 0.5057→0.5498、beta1-09 0.4481→0.4716(全程最低但平稳)、smoothing 0.5017→0.5330,离"突然接近 0"的崩塌信号相去甚远。图像证据:各配置 `samples_epoch_010.png` 中同一网格内可同时看到 T 恤、运动鞋、靴子、长裤、包等不同形态(尤以基线与 smoothing 最明显),不存在"整格雷同";最弱的 beta1-09 ep10 网格也能分出衬衫、鞋、长裤几组。插值图未见大面积重复帧。

**(3) 训练振荡:未观察到。** 
四张 `loss_curve.png` 均单调或近单调平滑:基线 D 升 G 降、约 ep4 交叉;smoothing 形态与基线几乎一致(约 ep5 交叉);zdim32 交叉更早(ep2 附近);beta1-09 是"大间隔后 G 缓慢收敛",都不是交替大幅波动。逐 epoch 的 d_loss/g_loss 变化幅度小,与 lr=2e-4 的温和设置相符。

**(4) 补充观察。** 
① 除 beta1-09 外,其余三组最终 d_real 仅 0.51~0.58、d_fake 0.38~0.47,判别器并未把真假分开(未饱和),而样本网格确实已具备可辨的服装结构——说明 G 与 D 处于共同进步的对抗平衡,loss 数值不能直接当质量指标(详见思考题 3)。
② 潜空间连续性以 zdim32 最好(衬衫→长袖逐帧渐变),smoothing 次之(连帽衫→T 恤平滑);基线插值中段(第 4~6 帧)有细条状伪影,beta1-09 插值中段出现破碎暗斑且末几帧扁平退化,与其样本偏糊、diversity 偏低一致,反映 10 epoch 短训下潜流形仍未学稳。

## 5. 思考题

**1. 为什么判别器输出 logits 而不是 sigmoid 后的概率?**
因为数值稳定性。本项目判别器最后一层是 `Conv2d(2B, 1, 7)`(src/models.py),没有接 Sigmoid,输出即为 logits sr、sf;`src/losses.py` 对 logits 直接调用 `F.binary_cross_entropy_with_logits`。该函数内部用 log-sum-exp(log σ(x) = −log(1+e^−x) 等等价变形)计算交叉熵,把 sigmoid 与 log 融合,避免"先 sigmoid 再 log"时 x 稍大就饱和成 1.0、log(0) 导致梯度消失甚至 NaN 的问题(讲义测试 `test_losses_are_finite_for_extreme_logits` 正是用 ±1000 极端 logit 验证这一点)。GAN 训练中 D 与 G 相互推挤,logit 幅度天然会变大,用 logits 可以保证训练全程损失与梯度有限。此外 logits 形式让单边标签平滑只需改训练目标(losses.py 中 `real_t = full_like(real_logits, real_label)`),不用改网络。

**2. 判别器更新时为什么必须对生成样本停止梯度?生成器更新时为什么仍要经过判别器?**
`discriminator_step`(src/training.py)在 `with torch.no_grad()` 里生成 fake_images,把它们当作"常数":D 的损失最小化方向若回传到 G,会把 G 往"更像假"的方向推(与 G 自己的目标相反),污染生成器参数;停止梯度同时省掉穿过 G 的自动微分图,显存与计算减半。生成器更新时相反:`generator_step` 只用 `set_requires_grad(discriminator, False)` 冻结 D 的参数(更新后再恢复为 True),但前向仍要经过 D——因为 G 的梯度 ∂L_G/∂θ_G 必须链式穿过 D:∂L/∂D(G(z)) · ∂D/∂G(z) · ∂G/∂θ_G。D 在这里是"可微分的评分函数",告诉 G 沿哪个方向改像素能显得更真;若对 D 也用 no_grad,G 根本得不到任何梯度信号。注意"冻结参数"与"切断梯度图"是两回事,这正是本实验要求实现的梯度隔离。

**3. 为什么 GAN 的 loss 不能像分类任务的 loss 一样直接代表生成质量?**
分类 loss 度量的是与固定真实标签的差距,而 GAN 的 G loss = −log D(G(z)) 度量的是"骗过当前这个 D 的程度",参照物 D 本身随训练不断更新(非平稳),数值没有绝对刻度。本项目四个 run 就是直接证据:beta1-09 前 6 轮 g_loss≈3.0,样本其实只是还没追上,第 10 轮 g_loss 降到 2.04 但样本网格仍偏糊;而 zdim32 的 g_loss(0.8141)比基线(0.9480)低、diversity 也更高,却不代表其图像细节优于基线。反过来 D loss 低也可能是 G 太差而非 D 好。生成器还可能用高频纹理"骗过" D 造成 loss 好看(如 beta1-09 网格中的棋盘噪声)。所以必须结合固定噪声样本网格、D(real)/D(fake) 的分离度、diversity 与插值连贯性综合判断,这正是讲义"loss 稳定但图像质量差"一行所说的现象。

**4. 固定噪声、随机样本与潜变量插值分别揭示了模型的什么性质?**
固定噪声:每个 epoch 用同一组 `fixed_z`(64 个 z 向量,train_gan.py)生成网格,排除了输入随机性,网格随 epoch 的变化只反映模型参数本身的演进,因此适合观察学习进度与退化/崩塌(若整格逐渐变成雷同图像即为模式崩塌信号;本项目 diversity 指标也正是对这 64 张固定噪声样本计算的)。随机样本:每步训练用新采样的 z(`sample_noise`),看的是生成分布对数据流的覆盖是否多样、是否有模式被遗漏;它与固定网格互为补充——前者测"分布层面",后者测"同一输入的映射演变"。潜变量插值:对两个随机端点做线性插值(`interpolate_latents`,10 帧),检验潜空间的连续性与平滑性:端点间图像逐帧渐变说明 G 学到了连通、语义相邻的潜流形,插值带噪声或突变(如本项目基线中段细条伪影、beta1-09 中段破碎暗斑)则说明潜空间中点未被有效约束,流形结构尚未学稳。
