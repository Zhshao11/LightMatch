# bl_tunnel：ProtoTrim 扫描双组真实训练已启动

2026-12-09（北京时间）。状态：**RUNNING，启动验收通过，训练尚未完成**。

使用目标机现有环境，未新建、安装或升级依赖：

`/mnt/sda/zhushihao/data/anaconda3/envs/py3.10/bin/python`

环境实测：Python 3.10.12，PyTorch 2.6.0+cu124，NumPy 1.26.4，OpenCV 4.13.0，loguru 0.7.3。系统Python3.8和其余几个旧环境不作为本次执行环境。旧pynvml弃用提示未导致执行失败，也没有为消除提示修改环境。

## 正在执行的固定对照

| 项目 | A组 | B组 |
|---|---|---|
| 扫描 | 1层，开启 | 0层，关闭 |
| GPU | 2，RTX4090 | 3，RTX4090 |
| GPU UUID | `GPU-c1ffb40c-539f-60cf-42d4-89bb5c25fe9d` | `GPU-4b6871b6-44d4-95df-2b99-6edc39f20b6b` |
| 初始状态 | CPU seed2026原始随机构建 | 严格加载A全部非扫描原始键 |
| 训练预算 | 30epoch、11,250更新 | 相同 |
| 路由／教师 | 2层／教师与蒸馏关闭 | 相同 |
| 输入／批量 | 256²、实际batch4、无累积 | 相同 |
| 精度／形态 | FP32、无AMP／TF32、未融合 | 相同 |

AdamW所有去重后的可训练参数同组，lr_peak=1e-4、lr_min=1e-6，betas=(.9,.999)，eps=1e-8，weight_decay=1e-4；375步预热后按冻结公式余弦下降。正常训练调用未改动的完整`training_loss`，含coarse、原生／辅助fine、matchability及prototype正则，蒸馏显式为零。

训练1500对、开发验证176对，父8044置乱后筛选的顺序／呈现token与增强流按既有协议；模型／辅助采样seed2026与数据流seed20261204分开。每epoch完整开发验证，以严格SR@5px最大化选择best，平局保留较早epoch。候选规则相同，实际候选数不强制相等。

**测试316对图像未迁移，加载器也继续拒绝测试访问；不执行测试推理、测速或指标。**

## 执行与初始化身份

- 实际执行commit：`0b46600e95d41d84bb9e88e2c354a7dab43f6f6b`。
- 模型审查锚点：`dbad6532d2f6fcc20d462782b1b22ff65d9d0b96`。
- 冻结训练协议commit：`bd2e5449f9937bf3da0dc23b19b8d9b0a4973525`。
- 冻结实际run_plan SHA256：`5ae83d9b33435c439de578eb5bd9aee81aa2fc2486c7abcfaf007e0c6aaa78fb`。
- 169个共同state键原始值逐键精确一致，包含共同参数和持久化buffer；构造时还核对共同非持久化buffer和共享卷积Parameter身份。
- 共同原始状态SHA256：`8c14f424ac0224370b4f1dd48de05514ea5e0209cc6159dfb7cdc4d4dd9061b7`。
- A原始step0文件SHA256：`b75b15159a0ec9fd937599783bb3c75171654af1d6549490898009c34f0432ef`。
- B原始step0文件SHA256：`76804304cd1696b774c1670fa34bd5732594c138355c9e80f415b3e575a837a2`。

两组原始step0的Python、NumPy、Torch CPU及CUDA RNG逐项相同，优化器历史均为空、调度游标均为0。监督器在两组均保存step0并核验共同状态／Torch RNG后才写入`GO.json`，释放任何真实batch。另以CPU重新加载两份step0核对全部Python／NumPy RNG、优化参数组和原始状态，并核对两组已提交训练日志共同前缀的sample_id、token和LR一致，见`launch_verification.json`。

没有加载旧LightMatch、真实训练best／last、教师权重或合成更新权重。各组有各自原始初始化、优化器、学习率控制游标、恢复文件和进程。

## 启动检查与新增工程范围

唯一新增运行代码是`scripts/train_prototrim_pair.py`，新增针对性控制测试为`tests/test_prototrim_run_control.py`。网络、loss、监督／候选／局部定位定义、基座配置、原协议和指标核心均没有修改。

已有固定配方辅助函数继续用于LR、RNG保护验证和完整边界检查点。新入口增加双组原始状态对齐、并行独占GPU、共同开跑屏障、逐batch／epoch零覆盖保护、配对故障停止、样本顺序核对和逐更新恢复日志。原v0固定入口未被替换或改写。

启动前完成：

1. 3项CPU控制测试通过：共同原始状态／配置对齐；LR起点／预热终点／最终点和覆盖停止；合成小网络中断恢复的参数、optimizer与RNG一致性、共享参数及损坏／孤立日志处理。
2. RTX4090＋现有环境上的6项完整GPU合成验收全部通过，覆盖扫描开／关×有效、部分支持、全无效样例。实际batch4、完整训练loss→反向→隔离一步更新；这些合成状态与真实step0隔离，从未加载。
3. 最终执行commit上的3项控制测试再次通过，源码提交后才生成真实run_plan和初始化。
4. 实际执行工作区HEAD／源文件哈希、原始step0、配置、数据与协议身份已经绑定并复核。

GPU合成检查在`7834d2f`执行；最终`0b46600`只修正迁移元数据路径接线并补充停止／耗时记录，模型和loss完全相同。两版执行代码都保留，检查输出分开记录。一次上传隧道断连后，目标Git bundle完整性核验通过才检出；未以不完整包开训。

## 首轮实测与当前状态

`status_snapshot.json`快照采集时，两组均已完成第1轮训练与176对验证并进入第2轮：

| 项目 | A扫描开 | B扫描关 |
|---|---:|---:|
| 快照时完成更新 | 425 | 450 |
| 首epoch原生候选总数 | 64,225 | 67,078 |
| 首epoch原生有效细目标总数 | 426 | 392 |
| 首epoch严格SR@5px | 0/176，0% | 0/176，0% |

这些是启动阶段记录，不是最终结果；不按早期SR调整任何配方、阈值、初始化或预算。此前另一次初始化与日志核验快照为A310／B341次更新，`launch_verification.json`保留该原始采集时刻；不同文件的计数差异来自正在持续训练。

零覆盖硬门槛沿冻结协议：完整batch粗监督为0或总有效fine为0则更新前停止；完整epoch原生候选或原生有效fine总数为0则停。单对或单batch的原生有效fine为0可由合法辅助路径提供细监督，单独记录，不自动重抽样。OOM／非有限／身份异常不降batch、切精度、改阈值或改预算救结果；任一组异常会写共享STOP标记并停止另一组继续更新。

## 服务器路径与进程

执行目录：

`/mnt/sda/zhushihao/LightMatch/.local/prototrim_bl_train_v1/execution_v2`

运行目录：

`/mnt/sda/zhushihao/LightMatch/.local/prototrim_bl_train_v1/run_20261209_seed2026`

运行目录下的A、B分别包含`step0.pt`、`recovery.pt`、逐epoch可恢复状态、best／last、逐batch日志、全部逐对验证结果与状态。大型权重不提交Git。

原始启动进程：supervisor `766105`，A `766118`，B `766120`。进程通过独立会话启动，断开SSH不终止训练。程序每组严格11250更新后锁定各自开发best并停止，不自动执行测试、追加训练或实现模块。没有另建定时自动化或外部监控服务。

本交付仅记录**已启动、已完成首轮链路**；完整30轮的结果、最终best与30轮曲线尚未交付。最终交付commit仅增加本目录文档与小体积记录，不更新正在运行的执行工作区或其HEAD。查看／恢复方法见`REPRODUCE_zh.md`。
