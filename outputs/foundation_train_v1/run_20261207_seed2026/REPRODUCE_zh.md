# 固定配方基座训练复现

本目录是独立运行，未覆盖父目录的历史预检。源码执行提交为 `564d614356c98f42247e0b4fadcf7092134f4c00`，基础版本为已验收实际 batch4 提交 `f419880a3cd158d42465f284983fd2fed1f872d4`。最终文档交付提交不等同于运行执行提交。

## 环境与身份

服务器工程：`/mnt/sda/zhushihao/LightMatch`。Python：`/home/zzvr/miniconda3/envs/compared/bin/python`。单卡 GPU UUID：`GPU-cb2b0088-8405-6617-efa1-a749f688608a`（RTX 5090）。不安装或更改共享环境，不占用其他 GPU。

完整配置、数据/协议/指标核心哈希、环境、实际参数组及资源口径见 `run_plan.json`。运行计划哈希为 `eb6d64bcfda06603590742155b59fe4b79d527024e016fb0cb794e4f2d42797f`。

配置文件字节 SHA256：`27249a46061f8ef58128fd62e520c3ef5445a7c7b9e1fb9bf8012820402089d6`；展开配置规范哈希：`dc9d89608ee95d89902a94c43b32af54582baf0fddf6e1bbbc7a4e292de7c52e`。二者采用不同序列化口径，不应混用。

原始初始化从 seed=2026 重新构建，没有加载外部权重、合成更新权重或历史真实训练权重。step0 权重状态哈希：`e2a1f99828f892409a789179ce0190a54eb4e4be9dbc6eb18b991b31c44c07a0`；检查点文件哈希见 `step0_identity.json`。权重状态哈希按名称/dtype/shape/张量字节计算，检查点文件哈希还包含优化器、RNG 和进度等状态。

## 数据及配方

冻结训练/开发验证/封存测试分别为 1500/176/316 对；均来自既定原始训练池，保持 supplied512 父图分组隔离，不主张已验证地理场景独立。数据加载时逐文件核验哈希。验证使用冻结变换；测试 loader 在图像 I/O 之前拒绝访问。

模型初始化、全局训练 RNG 和辅助采样种子为 2026。冻结数据流仍采用协议 base_seed=20261204：每 epoch 对8044父清单置乱后过滤1500训练成员，presentation_token=epoch*8044+父清单置乱位置；在线仿射由 pair_id/token 独立确定。不得把数据流种子改成2026而沿用此身份。

实际 batch=4，每模态骨干直接接收 `[4,1,256,256]`；shuffle=True、drop_last=True，每轮375步，无尾部丢弃。30轮共11250次 AdamW 更新，不累积梯度。FP32，AMP/TF32关闭；确定性算法开启，cuDNN benchmark关闭。保持原有训练态BN，不加裁剪、EMA、增强或正则。

AdamW：betas=(0.9,0.999)，eps=1e-8，所有可训练参数统一 weight_decay=1e-4（含bias和归一化参数）。设 u=0…11249，S=W=375，T=11250：

```python
if u < W:
    lr = 1e-6 + (1e-4 - 1e-6) * u / (W - 1)
else:
    p = (u - W) / (T - 1 - W)
    lr = 1e-6 + .5 * (1e-4 - 1e-6) * (1 + cos(pi*p))
```

每次 step 前设置本次 lr，不叠加 scheduler；`lr_plan.json` 保存全部计划点，`training_updates.jsonl.gz` 保存实际轨迹。

损失沿用 batch4 版本：每对粗损失分别按双向有效行数归一化；细损失按本对原生+辅助有效目标数合并；再对4个真实pair目标算术平均。真实空监督pair仍占原有样本槽位并显式记录，未使用padding窗口稀释有效项。重诊断关闭仅跳过外部统计，不改标签、辅助候选、公式或梯度。监督仍是名义几何监督。

## 命令

以下命令是运行记录，不能在已经存在的目录再次执行 prepare。复现实验应在执行提交的独立目录运行；不能把新结果覆盖为此运行身份。

```bash
cd /mnt/sda/zhushihao/LightMatch
export DATASET_ROOT=/mnt/sda/zhushihao/data/vis_sar/OSDataset2.0
export FULL_REFERENCE_DIR=/mnt/sda/zhushihao/registration_benchmark_os8044_v1/data/os8044_v1
PYTHON=/home/zzvr/miniconda3/envs/compared/bin/python
GPU_UUID=GPU-cb2b0088-8405-6617-efa1-a749f688608a

$PYTHON scripts/fixed30_acceptance.py
$PYTHON scripts/foundation_train30.py prepare --gpu "$GPU_UUID"
$PYTHON scripts/foundation_train30.py train --gpu "$GPU_UUID"
# 仅在30轮结束、best锁定后运行，各一次：
$PYTHON scripts/foundation_train30.py resources --gpu "$GPU_UUID"
$PYTHON scripts/foundation_train30.py diagnostics --gpu "$GPU_UUID"
```

训练每步原子保存 recovery；每轮保存训练边界及验证后完整可恢复状态，包括模型/BN、AdamW、Python/NumPy/CPU/CUDA RNG、更新位置和下一batch游标。环境中断恢复命令为相同执行提交和环境的 `train --gpu "$GPU_UUID" --resume`。恢复同一次预算，未提交batch从最近持久化更新边界重算，并记录 resume_events；OOM/非有限或身份变化应停止诊断，不自动恢复或换配方。

验证先保存训练状态，然后 eval/no_grad 完整176对，检查参数/BN不变并恢复所有模式与训练RNG。仅严格独立probe RMSE<5px计成功，成功数严格增加才换best，平局保留更早epoch。锁定best后不再比较其他权重；诊断不参与选点。

## 评价边界

前五项精度来自完整176对开发验证，使用同一冻结评价支持和公共affine后端；RMSE仅对有限解计均值并报告有效/失败分母，失败仍计入SR、NCM、Recall、Precision的全176分母。正确点判定为严格3px，目标精确坐标去重，不能用均值乘积估算NCM。

资源为冻结8个开发验证实例的module8工程代理，观测关闭、batch1、256×256、FP32；每对预热1次、E2E与resident网络交替各3次。E2E含预处理/H2D/原生推理/D2H/公共过滤/affine，不含磁盘解码、GT计算或warp。Speed=24/串行E2E调用总时间，排除交替网络计时；网络时延另报。FLOPs使用既有PyTorch dispatch计数，1MAC=2FLOPs，动态原生候选路径，覆盖与排除项见资源原始记录。这与正式24对轨道不同，不能混成统一测试成绩。

本轮不执行任何测试集预测或测试八指标，不增加小样本过拟合、搜索、追加epoch或模块实现。完成后等待审查。
