# FractalDB-60（官方）/ FDB-100（a1a2，已取消）/ FractalDB-1k B（1168421）配置对照

核对时间：2026-12-02 07:36–07:50 JST。全程只读：没有 sbatch/scancel，没有改、移、删任何已有文件，没有用 GPU，没有粘贴密钥。
新建文件只在本机 `/workspace/fdb_config_compare_20261202/`（本报告 + `src/` 里的脚本副本）。Hakusan 上只读了文件，在登录节点用 nice + 1 线程做了两次很小的 CPU 读取（读 PNG 像素统计、读 checkpoint 里的超参数）。
标注：**[已验证]** = 有文件/数字证据；**[假设]** = 推断；**[未知]** = 查不到。

## 0. 三个"对象"各是什么（先对齐名字，避免混淆）

| 简称 | 是什么 | 数据 | 在哪跑 | 状态 |
|---|---|---|---|---|
| **FDB-60 官方** | 论文里用的 FractalDB-60 预训练（`acdc_fractaldb60_pilot_v1`） | 官方 FractalDB-60，60 类×1000 张（`fractaldb_cat60_ins1000`，来自 `FractalDB-60.tar.gz`） | RunPod RTX 4090，2026-09-03 UTC | 已完成，90 epoch |
| **FDB-100（a1a2）** | 作业 1145824，已取消 | **我们自己生成的类超声数据**（`make_us_fractaldb.py`，256 px 灰度），不是官方 FractalDB | Hakusan A100 | 学习崩溃，07:29 JST 取消 |
| **FDB-1k B** | 作业 1168421，排队中（PENDING，Reason=Priority） | 官方 FractalDB-1k，362 px RGB → 离线转 256 px 灰度，每类按种子抽 300 张 | Hakusan A100 | 未开始 |

注意：`convert_fractaldb1k_256.py` 的注释里把我们自己的数据也叫 "FDB-60/100"，这是内部叫法，容易和官方 FDB-60 混淆；汇报时要写"a1a2-100"。

## 1. 证据文件（路径 / sha256 / 行号）

| 文件 | sha256 | 关键行 |
|---|---|---|
| Hakusan `repos/ACDC_fractaldb60_25pct_exec/research/protocols/acdc_fractaldb60_pilot_v1/pretrain_fractaldb60.py`（FDB-60 原脚本；box 仓库副本同 sha） | `6da200a3…0cfbf3` | VSSM L43-50；变换 L90-97；DataLoader L110-118；AdamW L120；Cosine L121；CE L122；训练循环 L127-145（无 clip、无 AMP） |
| Hakusan `us_fractaldb100_a1a2_300ep_20261129/pretrain_fractaldb100.py` | `b6fec09c…8a47b9` | 与原脚本只差 3 处（L39 num_classes 100，L99-100 类数 100，L102-103 图数 100000） |
| Hakusan `…/pretrain_100c_300ep.slurm`（1145824 实际提交的） | `37ecb8da…e9cd` | L9 4 天；L41 命令：`--epochs 300 --batch-size 64 --num-workers 8 --seed 42` |
| Hakusan `fractaldb1k_official_20261129/pretrain_fractaldb1k_B_sub300.slurm`（`scontrol show job 1168421` 的 Command 路径，sha 已核对一致） | `0eb9f387…b77c` | L9 3 天；L24 EPOCHS=90；L26 PER_CLASS=300；L45-46 命令：`--batch-size 64 --num-workers 8 --seed 42 --num-classes 1000 --expect-per-class 1000 --per-class 300 --select-seed 42 --time-budget-sec 255600` |
| Hakusan `fractaldb1k_official_20261129/pretrain_fractaldb1k_resume.py`（1168421 运行的脚本） | `b6278a15…cb3a` | VSSM L49-50；变换 L210-211；AdamW L226；Cosine L227（T_max=--epochs）；CE L228；循环 L256-261 |
| Hakusan `us_fractaldb_plan_20261128/pretrain_usfdb.slurm`（第一阶段草稿，没提交过） | `b4a64017…0928` | L2-3 注明"UNCHANGED original script"，90 epoch |
| box 仓库 `research/protocols/acdc_fractaldb60_pilot_v1/run_runpod_queue.sh` | `36716619…2f21` | L37/L42-45 官方 FDB-60 的真实命令：`--epochs 90 --batch-size 64 --num-workers 8 --seed 42` |
| box 仓库 `…/PILOT_CONFIG.json` | `60f8e799…890a` | `fractaldb60` 段：60 类、1000 张、90 epoch、batch 64、AdamW 1e-3 / 1e-2、cosine、grayscale→3ch、224 |
| box 仓库 `research/runs/acdc_fractaldb60_pilot_v1_seed42_runpod/LAUNCH_STATUS.md` | `550cea12…b371` | L7-24：RTX 4090、seed 42、"reached final training accuracy 0.9998333" |
| Hakusan `checkpoints/fractaldb60_vmamba_encoder_epoch90.pth`（官方 FDB-60 最终权重） | `ba5d60a0…07c37`（与 LAUNCH_STATUS 一致） | 我读了里面的 optimizer / scheduler 超参（见 §3） |
| 作业 1145824 的 `run_manifest.txt` / `gpu_info.txt` | — | `orig_script_sha256=6da200a3…`（即用的是原脚本的 3 常数改版）；A100-PCIE-40GB |
| Hakusan `models/vmunet/vmamba.py`（exec 仓库） | `309f4a7a…db281`，与 box 仓库根目录的 `models/vmunet/vmamba.py` 完全相同 | VSSM L853-；`scan_fusion="original"` |

## 2. 逐行对照

| # | 项 | FDB-60 官方（RunPod） | FDB-100 a1a2（1145824） | FDB-1k B（1168421） | 判定 |
|---|---|---|---|---|---|
| 1 | 编码器 | VSSM depths [2,2,2,2]，dims [96,192,384,768]（VSSM 默认），`drop_path_rate=0.2`，`scan_fusion="original"`（原脚本 L43-50） | 同（脚本只差 3 常数） | 同（1k 脚本 L49-50） | **SAME [已验证]**（代码层面；optimizer 里三者都是 121 个参数张量，见 §3） |
| 2 | SS2D 变体/扫描 | original 四向 SS2D | 同 | 同 | **SAME [已验证]** |
| 3 | 分类头 | `LayerNorm(768)` + `x.mean(dim=(1,2))` + `Linear(768, C)`，Linear 为 PyTorch 默认初始化（在 VSSM 初始化之后创建） | 同，C=100 | 同，C=1000 | **SAME（除类数）[已验证]** |
| 4 | 初始化 | 从零训练，无预训练权重 | 同 | 同 | **SAME [已验证]** |
| 5 | 输入尺寸/通道 | `RandomResizedCrop(224, scale=(0.7,1.0))`，`Grayscale(3)` | 同（源图 256 px） | 同（源图转成 256 px） | **SAME（变换）[已验证]**；源图尺寸见行 7 |
| 6 | 归一化 | **无** Normalize，输入 [0,1] | 无 | 无 | **SAME [已验证]** |
| 7 | 源图 | 官方 FDB-60，PNG；尺寸/颜色类型/像素统计 **[未知]**（数据不在 Hakusan 和本机） | 自己渲染，256×256 灰度；均值 0.343，图内标准差 0.131，值域 0.035–1.0（上一份调查报告） | 官方 1k：362×362 RGB（R=G=B），黑底暗灰线；转 256 灰度后我抽样 400 张：均值 0.086，图内标准差 0.128，最大值 0.698，非零像素约 36% | **DIFFERENT / FDB-60 UNKNOWN**；1k 与 a1a2 的亮度/分布明显不同 |
| 9 | 增强 | RandomResizedCrop + 水平翻转 | 同 | 同 | **SAME [已验证]** |
| 10 | batch | 64（run_runpod_queue.sh L45；checkpoint 里 AdamW 步数 84,420 = 90×938，只有 batch 64 才对得上） | 64（slurm L41；checkpoint 步数 100,032 = 64×1563） | 64（slurm L45） | **SAME [已验证]** |
| 11 | 优化器 | AdamW lr 1e-3，wd 1e-2，betas (0.9,0.999)，eps 1e-8（从 checkpoint 读出） | 同（从 epoch 64 副本读出） | 同（脚本 L226；默认 betas/eps） | **SAME [已验证]**（1k 的 betas/eps 来自代码默认值，未读 checkpoint） |
| 12 | 调度器 | CosineAnnealingLR，T_max=90，eta_min 1e-5，每 epoch 步进，**无 warmup**（checkpoint 里 T_max=90，last_epoch=90，lr 末值 1e-5） | T_max=300，eta_min 1e-5，无 warmup | T_max=90（=--epochs），eta_min 1e-5，无 warmup | **形式 SAME，T_max DIFFERENT**（90 / 300 / 90）；早期 lr 三者都≈1e-3 |
| 13 | 梯度裁剪 | 无（脚本 L139-140，无 clip 代码） | 无 | 无（1k 脚本 L259） | **SAME [已验证]**（读代码；RunPod 上实际运行的脚本与仓库脚本是否逐字一致 [未知]，但 T_max/步数/lr/wd 都吻合） |
| 14 | AMP/精度 | fp32，无 autocast/GradScaler | 同 | 同（脚本注释和代码都是 fp32） | **SAME [已验证]** |
| 15 | epoch 数 | 90 | 300 | 90 | **DIFFERENT** |
| 16 | 类数 | 60 | 100 | 1000 | **DIFFERENT** |
| 17 | 每类图数 / 总图数 | 1000 / 60,000 | 1000 / 100,000 | 抽 300（官方每类 1000）/ 300,000 | **DIFFERENT** |
| 18 | 每 epoch 步数 / 总步数 | 938 / 84,420 | 1563 / 468,900（计划） | 4688 / 421,920（计划） | **DIFFERENT** |
| 19 | GPU / 软件 | RTX 4090（LAUNCH_STATUS L8）；torch 版本 **[未知]**（仓库只写"历史目标 1.13.0+cu117"） | A100-PCIE-40GB；torch 1.13.0+cu117 | A100（slurm L8）；同一个 conda 环境 vmunet-py38（torch 1.13.0+cu117，我读了该环境） | **DIFFERENT（GPU）**；FDB-60 的软件版本 UNKNOWN |
| 20 | seed | 42 | 42 | 42（另外 select-seed 42） | **SAME [已验证]** |
| 21 | 损失 | CrossEntropyLoss | 同 | 同 | **SAME [已验证]** |
| 22 | 随机性实现 | 全程一条全局 RNG；DataLoader 持久 worker | 同 | 改成"每 epoch 按 (seed, epoch, 样本号) 重新播种"，worker 不持久（1k 脚本 L110-141、L252-253） | **DIFFERENT（实现）**；脚本声明不改变训练目标，但 drop-path、增强的随机序列和前两者不同，这点我没做对照实验 |
| 23 | 早期保护 / 验证集 | 无 | 无 | 无 | **SAME**：三者都只有训练集（带增强）的平均 loss/acc，没有验证集，也没有早停 |

## 3. FDB-60 官方到底有没有学会？

- **[已验证，来源是仓库文字记录]** `LAUNCH_STATUS.md` L23-25：90 个 epoch 跑完，最终训练准确率 0.9998333（60 类，随机猜 1.67%）。这是官方 FDB-60 在**与 FDB-100 几乎相同的优化设置**下学会了。
- **[已验证]** 我读了 FDB-60 最终 checkpoint：优化器 lr=1e-5（cosine 末端）、T_max=90、betas (0.9,0.999)、eps 1e-8、wd 0.01、步数 84,420。权重分散、无非有限值；Adam sqrt(exp_avg_sq) 中位数 1.95e-5，比 FDB-100 崩溃时的 6.1e-11 大 5 个数量级（数据来自上一份调查报告 §5，我这次只核对了超参部分）。
- **[未知]** 原版 `pretraining_history.json` 不在 Hakusan、box、Mac 上（只留下 LAUNCH_STATUS 的一句最终准确率）。所以无法回答：第 1 个 epoch 的 loss 是不是也冲高过、第几个 epoch 开始学、中间有没有不稳定。唯一的历史证据就是"最终 99.98%"。
- 同一套配置不是"必崩"：它在官方 FDB-60 上（seed 42，4090）学会了一次。

## 4. 结论

### 4.1 配置是不是同一个？
- **[已验证] 同一套**：编码器结构、SS2D 扫描模式、头、从零初始化、224 随机裁剪+翻转、灰度转 3 通道、**不归一化**、batch 64、AdamW lr 1e-3 wd 1e-2、cosine（无 warmup）、**无梯度裁剪**、fp32、CE、seed 42。FDB-60 官方、a1a2-100、FDB-1k B 在这些项上完全一样（1k 脚本的代码注释也这样声明，我逐行核对过）。
- **[已验证] 不同**：数据（官方 60 类 / 自己生成的 100 类 / 官方 1000 类）、类数、epoch（90/300/90）、cosine 周期（T_max 90/300/90）、总步数（8.4 万 / 46.9 万 / 42.2 万）、GPU（4090 / A100 / A100）、随机性实现（1k 版每 epoch 重新播种）。
- **[未知]**：官方 FDB-60 的图像尺寸和像素统计、RunPod 上的 torch 版本、官方 FDB-60 学习曲线。

### 4.2 FDB-1k B 是否共有"崩溃嫌疑项"？
**是，全部共有。** 嫌疑项 lr 1e-3、batch 64、无 warmup、无裁剪、无归一化、fp32，1k B 一项都没变。所以"1k B 用的就是会崩的配置"这个说法**在配置层面是成立的 [已验证]**。但这些嫌疑项在官方 FDB-60 上没有导致崩溃，所以它们不是单独就足以崩溃的充分条件 **[已验证：FDB-60 学会了]**。

### 4.3 FDB-100 的发现哪些能推广到 FDB-1k，哪些不能
**可以推广（因为配置确实相同）**
1. **[已验证]** 这套优化设置没有任何早期保护：一旦崩，脚本不会停，会白跑几十小时。1k B 单个 epoch 就要约 51 分钟 [推算]，所以这个风险同样存在。
2. **[已验证]** 崩溃的特征可以直接拿来监控：随机 loss = ln(1000) = 6.9078、随机准确率 0.1%，第 1 个 epoch 平均 loss 高于 ln(C) 且之后停在 ln(C) 附近。1k 的 `pretraining_history.json` 每个 epoch 都会写，可以只读观察。

**不能推广（或只能当假设）**
1. **崩溃的根因**：FDB-100 的"VMamba 优化崩溃"本身就是 **[假设]**，没有 GPU 对照；4 个短检验（1173969–72）还没出结果。在它出结果前，不能说"1k 也会因为同一个原因崩"，也不能说"不会"。
2. **"配置就是原因"这条推论被削弱**：同一配置在官方 FDB-60 上学会了。所以更可能的解释集中在 a1a2 数据本身（低对比度、散斑、360° 随机旋转，均值 0.343）或 A100/4090 差异或 seed 上，但这仍是 **[假设]**，我没有证据排序它们。
3. **FDB-1k 的数据和 a1a2 不同**：1k 是黑底暗灰细线，均值 0.086、非零像素约 36%（我抽样的 400 张），并非 a1a2 那种明亮目标+噪声背景。亮度更低、更稀疏，对"不归一化"是否更不利，**没有证据 [假设]**。
4. **1000 类、4688 步/epoch、90 epoch、300 张/类**：任务更难、每 epoch 步数是 FDB-100 的 3 倍，早期动力学会不同。FDB-60 的 60 类/938 步并不能代表它。
5. **FDB-60 官方在 4090 上学会，不保证 A100 上学会**：硬件、torch 版本（FDB-60 的版本未知）不同。我没有 A100 上的官方 FDB-60 对照。这也是 **[假设]**。
6. 1k 脚本的随机性实现改了（每 epoch 重播种），它是否影响早期稳定性，没有对照实验，不知道。

### 4.4 附带发现（与你关心的"等待"有关，**[推算]**，不是测量）
按 FDB-100 实测的 A100 速度（0.655 s/步，约 98 张/秒）外推，1k B 每 epoch 约 4688×0.655 ≈ 3070 s ≈ 51 分钟，90 个 epoch ≈ 76.8 小时。slurm 里的时间预算是 `--time-budget-sec 255600`（71 小时），超出，脚本会在约第 83 个 epoch 后正常退出并写 `INCOMPLETE_NEEDS_RESUME.txt`，需要再提交一个续跑作业（`sbatch --export=ALL,RESUME_JOB=1168421 …`）。续跑要你批准，我不会自己提交。README_PLAN 里的"悲观估计 64.3 h"是按 A100 比 4090 慢 1.35 倍算的，而 FDB-100 实测是慢 1.61 倍，所以那个估计偏乐观。数据读取（Lustre 上 30 万个小文件）是否比 a1a2 慢，未测。

### 4.5 小心的措辞
- 汇报里可以说："FDB-100 的失败不能直接推广到官方 FractalDB-1k。训练配置是同一套（已核对），但官方 FDB-60 在同一套配置下训练成功，说明配置本身不足以解释崩溃；根因还没有定论，等四个短检验的结果。"
- 不要说"官方 FDB-60 的学习曲线"——我们没有那份曲线，只有最终准确率 0.9998。
- checkpoint 里 1145824 的 `source_dataset` 和 `protocol` 字段仍写着 "FractalDB-60 / acdc_fractaldb60_pilot_v1"（脚本里写死的标签），那份 checkpoint 实际是 a1a2-100，别被标签误导（它已取消，也没有产出最终权重）。

## 5. 没做的事 / 局限
- 没有 GPU 对照，没有改任何文件，没有提交或取消任何作业。
- FDB-60 官方的原始数据、原始 history、RunPod 的软件环境都不在手边，相关格子标了 UNKNOWN。
- 1k 像素统计只抽了 400 张（20 类×20 张），官方 FDB-60 没有可比的数据。
- 写完后没有再查 Hakusan 队列（按你的规定只在你问的时候查）；1168421 在 07:36 JST 前后仍是 PENDING（`scontrol show job`，Reason=Priority）。

## 文件
- 本机：`/workspace/fdb_config_compare_20261202/REPORT.md`；`src/`（脚本副本：`pretrain_fractaldb60_orig.py`、`pretrain_fractaldb100.py`、`pretrain_fractaldb1k_resume.py`、两个 slurm、`convert_fractaldb1k_256.py`、`README_PLAN.md` 等）。
- Mac：`/Users/xuwen/fdb_cfg_cmp_20261202/` 和 `fdb_cfg_cmp_20261202.tgz`（中转用的副本，可删）。
