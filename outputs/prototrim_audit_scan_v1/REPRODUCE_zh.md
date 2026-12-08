# 复现：ProtoTrim训练前审计与仅扫描开关合成消融

## 身份和目录

原始服务器工作区`/mnt/sda/zhushihao/LightMatch`不被改写；本地与远端各建独立worktree。本地`/Users/shihao/.codex/worktrees/prototrim-audit/LightMatch`；远端`/mnt/sda/zhushihao/LightMatch/.local/prototrim_audit_scan_v1/worktree`。分支`codex/prototrim-audit-scan-v1`。

- 原v0源码：c68a3011a74978cba5d70475392f03d7fdb83ba7。
- 原dirty ProtoTrim源码完整快照：d787a0f（完整SHA见最终REPORT）。
- 主验收与性能执行：2ed7144ec364b69ea4080677d51b2a735f18d793。
- 孔洞反例的测试补强：215fe9f（模型源码和性能脚本与主执行完全相同；只改测试和regression脚本loss取值detach，无计算路径差异）。
- 门控隔离反例补强：98a5665，仅增加测试，计算源码/配置/计时脚本仍与2ed7144完全相同。
- 最终交付commit只增加汇总、文档和产物，不能冒充上述实际执行身份。

CPU环境复用`/home/zzvr/miniconda3/envs/compared/bin/python`，没有安装依赖、下载教师或数据。具体版本/硬件及GPU资源阻塞见environment_resource.json。真实图像文件访问不在复现命令中，教师测试只读取既有权重并输入合成张量。

## 定向正确性验收

在独立、干净运行目录执行，已有输出目录不能覆盖：

```bash
CUDA_VISIBLE_DEVICES= OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
PROTOTRIM_DINO_WEIGHTS=/authorized/existing/dinov2_vits14_pretrain.pth \
/home/zzvr/miniconda3/envs/compared/bin/python scripts/run_prototrim_audit_tests.py \
--out outputs/prototrim_audit_scan_v1/acceptance_replay
```

测试入口只发现test_prototrim*.py，不运行会改写历史审计或创建optimizer更新的旧全套入口。运行时将Adam/AdamW/SGD.step替换为拒绝函数，将Pillow.Image.open和cv2.imread替换为拒绝函数；任何真实图像文件访问尝试都会失败。实际18项、optimizer尝试0、图像访问尝试0。不要用原scripts/run_tests.py覆盖outputs/pretrain_review_v1。

额外孔洞反例只运行test_prototrim_audit.ProtoTrimAudit.test_03_stable_ties_and_centroid_in_hole：显式构造8个合法输入、保留4个、余4个合并后质心恰好落在孔洞，确认背景代表无效。它强化已有用例，合计仍18个唯一测试，不应写成19个唯一测试。

v0回归使用scripts/prototrim_v0_regression.py分别在原c68a与修复worktree加载相同config、合成输入、sampling identity，比较全部模型state、输出、loss、grad哈希，没有optimizer.step。结果v0_regression_verdict.json为精确相同。

## CPU合成性能

正确性通过后才执行：

```bash
CUDA_VISIBLE_DEVICES= OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
/home/zzvr/miniconda3/envs/compared/bin/python scripts/profile_prototrim_audit.py run \
--out outputs/prototrim_audit_scan_v1/cpu_benchmark_replay --iters 100 --warmup 10
```

首次运行目录cpu_benchmark_01保留；512扫描开启的融合强等价检查失败后，c6d533f只改测量控制流，从cpu_benchmark_02继续未完成配置，不重跑/覆盖成功记录。失败的融合配置记FUSION_NOT_EQUIVALENT_NOT_TIMED，不采样延迟；模型/输入/重复次数不变，原始失败日志保留。每配置/尺寸/融合状态/顺序块在一个新CPU子进程中运行，避免跨配置模型同时驻留；环境单线程、FP32、B1。256/512输入由独立Generator以20261209+size生成，和模型构造RNG隔离，原始张量hash必须跨配置一致。

v1_on的合成初始化seed2026；v1_off复制全部存活参数与buffer，严格加载仅删除扫描模块的key，不因构造顺序不同重新随机初始化router/compressor。配置文件唯一差异为context.mamba_layers=1/0，router_layers保持2、Kp32、keep_ratio.25、budget64、window9。v0使用原foundation_v0配置和原初始化seed20261204（setup函数恢复其原配置seed），其架构/维度不同，不与v1假装同一权重；run_plan的seed2026专指v1。明确保留该实际初始化区别，不据v0对照做单变量因果结论。

第一顺序块v0→v1_on→v1_off，第二块v1_off→v1_on→v0。每条路径独立预热10次、测100次：纯前向diagnostics=False且无hooks；诊断路径另开diagnostics=True并装分项wall-time hooks，保存总context、projection、scan、compression、routing、coarse和fine分项。分项有包含关系，不能把context总量再加上内部子项当总延迟；未归属的支持核验/张量整理在context总量里，但不在compressor模块hook里。CPU不使用CUDA同步；GPU旧profile与本轮分开，不合并成绩。

固定64窗口fine-only微基准为单独轨道，不向端到端路径强塞候选，也不计入其总延迟；实际pipeline候选/细化对数K原样记录；每侧采样K个窗口，两侧合计2K，raw字段refinement_window_counts指每侧窗口数/细化对数。固定64微基准对应两侧合计128窗口。融合前后分别测，仅融合现有backbone RepVGG/RepDirection分支；eval合成coarse logits按5e-5容差、candidate IDs严格相同、精细坐标/置信度按1e-4容差验收。融合后参数共享形式改变，应分别报告参数量；不把融合后的模型直接拿去恢复训练。

内存单位为MiB。CPU原始记录为新worker的ru_maxrss，包含Python/Torch导入、模型、融合等值校验及独立细化微基准的进程高水位，不能冒充GPU allocated/模型独占显存，也不据此评价模块显存下降幅度。GPU全8卡有其他任务，未运行GPU上下文、CUDA峰值显存或GPU速度实验。没有抢占、等待或停止他人任务。

每条记录保存100个原始pure延迟、100个diagnostic延迟、逐次stage/candidate数；两个顺序块每个通过等价性门槛的条件合并200个样本，给p50/p90/p95，并保留各顺序块p50以显示共享CPU波动。百分位用NumPy默认线性插值。汇总命令：

```bash
python scripts/summarize_prototrim_audit.py \
outputs/prototrim_audit_scan_v1/cpu_benchmark_02 \
outputs/prototrim_audit_scan_v1
```

这不是配准精度、训练性能、正式8实例资源评测或系统加速实验。不得用历史GPU值和本轮CPU值拼统一成绩表；不得因性能结果自动改路由层、阈值、预算或继续真实训练。

如需审查融合失败，先读fusion_alignment_diagnostic.json：它按固定锚点身份对齐后比较物理对应的logits，仅解释失败根因，不改此前raw-index强等价准则，也不把失败配置反写为已计时通过。
