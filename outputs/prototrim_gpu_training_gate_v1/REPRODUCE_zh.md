# 有界复现说明

本次实际执行commit为`56467aec431b545731185614b6e70b30b1f56e6e`，基座交付为`4b685c25f768515b9971cc327141899c161aa9c6`。最终交付commit只追加结果／文档，可在交付分支执行`git log -1 --format=%H -- outputs/prototrim_gpu_training_gate_v1`取得；最终回复也提供完整值。

## 只读审查

不需要GPU或图像即可检查：

```bash
git diff 4b685c25f768515b9971cc327141899c161aa9c6 56467aec431b545731185614b6e70b30b1f56e6e -- src configs protocols
git diff 4b685c25f768515b9971cc327141899c161aa9c6 56467aec431b545731185614b6e70b30b1f56e6e -- scripts/accept_prototrim_gpu_training.py
```

第一条无输出。`run_plan.json`记录所有55份实际运行源码／配置／协议SHA256，包含基础配置与协议原文件哈希。canonical配置哈希使用键排序、紧凑JSON编码；配置文件自身字节哈希单独记录，二者不混用。

## 重新执行的前提

下面是复现方案，交付后**不会自动执行**。每次重复都新增六次合成更新，需另获授权并确认空卡；不复用既有输出目录。服务器原始工作区有历史未提交实现，不在其上checkout或reset。

在隔离工作区检出执行提交，使用已安装环境：

`/home/zzvr/miniconda3/envs/compared/bin/python`。

没有安装新依赖。程序只需要当前工程已有的torch、numpy、Pillow、OpenCV、loguru等。没有下载教师／其他模型／数据，没有加载检查点。服务器GitHub代理不可用时，本轮从本机通过Git bundle传输已提交对象，身份不变。

先只读查询：

```bash
nvidia-smi --query-gpu=index,uuid,name,memory.used,memory.total,utilization.gpu --format=csv,noheader
nvidia-smi --query-compute-apps=gpu_uuid,pid,used_memory --format=csv,noheader
```

不能只凭utilization低判断空卡；指定UUID必须无其他计算进程。不要清理或停止别人的进程。本轮使用GPU3 UUID `GPU-f9bb936e-507e-1808-bdc2-b522996093cc`。

取得新增授权后，在干净执行工作区使用全新目录：

```bash
/home/zzvr/miniconda3/envs/compared/bin/python scripts/accept_prototrim_gpu_training.py \
  --out /mnt/sda/zhushihao/LightMatch/.local/prototrim_gpu_training_gate_v1/NEW_RUN \
  --gpu-uuid GPU-f9bb936e-507e-1808-bdc2-b522996093cc
```

脚本先检查源码身份、清洁状态、已有输出和资源，然后生成运行计划及两份展开配置；每例独立子进程，`CUDA_VISIBLE_DEVICES`限定UUID，`CUBLAS_WORKSPACE_CONFIG=:4096:8`，CPU线程1。AMP、TF32均关闭；无梯度累积、裁剪、调度器、EMA或测试时适配。

三个fixture按有效对应／部分支持／全无效排列，每个先扫描1再扫描0，共6例，最多6次AdamW.step。每例从CPU seeded初始化开始；扫描0严格加载扫描1的所有非扫描状态，且共享卷积身份在CUDA迁移后仍检查。输入fixture种子20261209，模型／采样种子20261204，呈现token=0。

完整loss沿用原实现，distill因授权关闭教师而为0，其他coarse/fine/matchability/proto正则均实际参与；正常样例每一对必须有粗监督与细监督，否则失败。候选未强制、预算和阈值未改。损失重构绝对误差上限1e-5预先固定。

首个错误即停止，保留`STOP.json`、逐例原始日志和`progress.json`。不自动减batch、切精度、换种子、改候选规则或追加运行。原始脚本错误的失败记录仍保存在`run_20261209`；正式通过记录为`run_20261209_v2`，不应删除前者再声称首次即通过。

## 结果与检查点

本机／Git只保留小体积JSON、CSV和日志。服务器完整记录：

`/mnt/sda/zhushihao/LightMatch/.local/prototrim_gpu_training_gate_v1/run_20261209_v2/`

每例`isolated_state.pt`保存更新后model与optimizer、初态哈希、配置、fixture与step=1。逐文件哈希和服务器路径见`execution_identity.json`；`postflight_identity.json`记录CPU重新读取后的模型状态哈希与Adam步数核对。初态由固定源码／CPU种子重建，完整状态哈希已记录。没有保存或加载真实训练权重。

显存峰值从模型／输入CUDA分配前计到一步更新后，包含完整loss、backward、AdamW状态；MiB使用2^20字节。每个条件独立进程，不将reserved当成allocated，也不将该值等同nvidia-smi全部设备占用。

只验256²，不运行512²、不跑真实图像或开发／测试评价、不触碰316对测试集。本轮通过后停止；下一阶段的真实训练初始化、预算、教师开关与选点规则仍需单独冻结。
