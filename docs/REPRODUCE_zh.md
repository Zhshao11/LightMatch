# zzvr 复现与执行边界

服务器工作区 `/mnt/sda/zhushihao/LightMatch`，分支 `codex/lightmatch-foundation-v0`。本地镜像为本聊天工作区。指定远端初查为空仓库；在现有空仓库上创建新分支，无强推/历史改写。服务器默认Git代理127.0.0.1:7890不可用，使用本地Git同步；不修改服务器全局代理配置。

使用已有环境，不安装/升级共享依赖：

```bash
cd /mnt/sda/zhushihao/LightMatch
PY=/home/zzvr/miniconda3/envs/compared/bin/python
export PYTHONPATH="$PWD/src"
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
export DATASET_ROOT=/mnt/sda/zhushihao/data/vis_sar/OSDataset2.0
export FULL_REFERENCE_DIR=/mnt/sda/zhushihao/registration_benchmark_os8044_v1/data/os8044_v1
$PY scripts/preflight.py
$PY scripts/train.py                      # 默认预检；不构造模型/优化器/数据图像
$PY scripts/frozen_forward.py             # 默认不读取图像
$PY scripts/run_tests.py                  # 完整合成验收共5次optimizer.step
$PY scripts/audit_pretraining.py          # 0更新；3组合成几何与8实例元数据
$PY scripts/gpu_review_smoke.py            # 仅空闲GPU，0更新合成前反向
$PY scripts/frozen_forward.py --execute --pairs 4 --device cpu
$PY scripts/diagnose.py --device cpu
$PY third_party/metrics_toolkit/verify_implementation.py --resources \
  > outputs/foundation_v0/metric_verification.json
```

测试和更新应在单次审查允许的总更新预算内执行；`--steps`只允许1…5。`run_tests.py`包含原梯度更新1次以及恢复对照4次，共5次；不要再在同一5步预算中追加synthetic-smoke。交付记录区分初步运行与最终代码运行；初始foundation轮与本轮pretrain_review各自5次合成optimizer.step，分轮单独记账，真实数据均0次。真实冻结前向每次脚本最多4个不同训练pair，四个身份固定取epoch0完整父流的首四个选中成员。没有任何val/test图像解码。

当前审查证据在outputs/pretrain_review_v1：tests、resource_mask_tests、resume_equivalence、geometry_audit、gpu_smoke及报告。outputs/foundation_v0保留初始交付的历史证据，不覆盖、不把旧参考支持辅助推理日志当当前部署条件。权重/optimizer checkpoint仅在`.local/`，不提交。每份模型运行结果绑定运行commit、计算源码树hash、canonical配置hash、协议hash、清单或合成数据身份和权重state hash。源码树范围为src/scripts/tests/configs/protocols，文档与输出记录单独提交不会改变计算身份。最终完整交付commit在本次聊天与未提交的`outputs/foundation_v0/DELIVERY.json`记录；该sidecar避免在commit中递归嵌入自身hash。

## GPU诊断（仅在已有空闲设备时）

```bash
nvidia-smi --query-gpu=index,uuid,memory.used --format=csv,noheader
# UUID需从实际空闲设备选择，不使用占用设备、不停止其他任务。
CUDA_VISIBLE_DEVICES=GPU-REPLACE_WITH_IDLE_UUID $PY scripts/diagnose.py \
  --device cuda:0 --physical-gpu GPU-REPLACE_WITH_IDLE_UUID
```

此命令只做合成2次预热+3次无插桩前向、另一次阶段插桩及算术计数；CUDA前后同步，记录峰值allocated/reserved，入口/出口检查其他GPU进程。无独占设备时明确不测，CPU结果不能当GPU结果。未注册直接公式的高层packet列表包含可分解到已计数conv/GEMM的wrapper；不能把列表中conv2d/linear/matmul误认为主算术漏计。元素运算、归一化、双线性gather、索引、排序及CPU几何按协议排除。没有自定义opaque CUDA核。

## 未来正式训练（本轮禁止执行）

先review架构/代理监督阈值/许可证/数据身份/资源轨道，再复制配置到新版本并显式设置`execution.allow_formal_training=true`；原始foundation配置保持false。以下仅说明入口：

```bash
# 仅在未来收到正式训练授权并使用新的已审查配置后：
$PY scripts/train.py --config configs/APPROVED_TRAIN_CONFIG.json \
  --execute-formal --device cuda:0 --checkpoint-dir .local/formal_run
# 同一代码/配置/数据身份恢复：
$PY scripts/train.py --config configs/APPROVED_TRAIN_CONFIG.json \
  --execute-formal --device cuda:0 --checkpoint-dir .local/formal_run \
  --resume .local/formal_run/latest.pt
```

实现2轮×1500呈现、有效batch4、每轮module_val176、SR5最高且并列最早checkpoint；test316继续封存。每100呈现的累积边界、轮末、选模后保存，尾批不drop。恢复完整父置乱游标、呈现计数、RNG、模型/优化器/调度器，源码/协议/配置/清单身份不同直接失败。运行计算链代码如修改必须重新验证；不能拿本轮合成checkpoint当正式训练的已选权重。

当前已验证同环境CPU合成全模型的累计更新/中断恢复严格一致；2轮真实训练、验证选模、真实长程中断恢复和跨设备恢复仍没有运行，不能据合成测试宣称已完成真实训练验证。CUDA反向和GPU计时若未执行，见报告记录。

## 八指标调用

`lightmatch.evaluation.adapter.evaluate`从原生输出保留valid对应并交给未修改核心。`forward_fn`供资源工具执行完整原生前向，`resource_bundle(model,samples,metadata)`只接收已经准备好的CPU uint8 InferencePairs，metadata必须带resource_scope和checkpoint_sha256；不隐式读验证图像或自动加载权重。未来外部factory可在确认清单范围后调用此函数返回原工具包要求的bundle。工具包本身CLI保留，但本轮不执行真实24对资源协议。

模块摘要`summarize_module`独立报告SR3、SR5、父组bootstrap95%区间和八指标核心的均值/median/P90。各summary函数强制全清单顺序；无效/空匹配不能删行。本阶段资源已确定使用模块8实例工程proxy，24对留完整对比，不能混表。ResourcePair将网络图像有效性与公共过滤评价支持分开；八指标原24对CLI不是模块8对交替E2E/network驱动，本轮不执行真实测速。


## 当前审查后的接口迁移

`model.forward`的mask0/1关键字已移除，改用image_valid_mask0/1。数据sample还单独保存supervision_support_mask0/1、evaluation_support_mask0/1。prediction_inputs只允许4个图像/图像有效字段；training_loss必须显式给sampling_identity={seed,pair_id,presentation_token}和supervision_support_masks。训练不再默默复用推理掩码作为配对监督。

输入掩码策略和辅助采样算法均进入当前配置/源码身份。旧checkpoint的配置和源码树不匹配会拒绝恢复，不自动将历史随机冒烟checkpoint当本轮恢复状态。未来正式训练仍需显式授权和新的训练配置，默认allow_formal_training=false不变。许可证本轮按用户要求暂不处理，不作为本次修复的新增阻塞。
