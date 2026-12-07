# 观测接口 v1 复现

工作区 `/mnt/sda/zhushihao/LightMatch`，分支 `codex/observation-foundation-v1`。执行版本见manifest.json；在已有compared环境运行，不安装依赖或修改共享环境。

```bash
cd /mnt/sda/zhushihao/LightMatch
PY=/home/zzvr/miniconda3/envs/compared/bin/python
export PYTHONPATH="$PWD/src"
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
$PY scripts/observation_acceptance.py --read-only   # 无参数更新的预检
$PY scripts/observation_acceptance.py               # 45唯一测试，7次CPU合成step
$PY scripts/observation_synthetic.py                # 合成JSONL/精确汇总，0更新
$PY scripts/observation_gpu_smoke.py --gradient-only # 空闲卡256输入，0额外step
```

验收runner按唯一test ID统计，不重复累计；CPU7次更新=旧分支梯度1+旧恢复对照4+新观测对照2，真实更新0。重复开发回归另在EXECUTION_LEDGER.json披露，不作为更多测试数。旧测试原会写pretrain_review_v1目录，runner将其产物重定向到本目录`regression_resume_equivalence.json`，保留历史交付。

GPU脚本先用nvidia-smi筛选没有其他compute进程的UUID，再只对该设备设置CUDA_VISIBLE_DEVICES；全程前后检查独占，没空闲卡就退出记录未执行，不轮询、不停止他人进程。CUBLAS_WORKSPACE_CONFIG=:4096:8，FP32，TF32和autocast关闭，确定性开关开启；不自动放宽比较容差。默认模式可为重新开展的验收执行off/on各1步，但本轮输出目录已有preliminary_gpu_update_parity.json时，强制只能gradient-only，防止在本轮超过2次GPU更新。

真实4对本轮已完成一次off/on，**不要在本轮重跑**。以下命令只供未来明确授权复现，并保持同一身份限制：

```bash
export DATASET_ROOT=/mnt/sda/zhushihao/data/vis_sar/OSDataset2.0
export FULL_REFERENCE_DIR=/mnt/sda/zhushihao/registration_benchmark_os8044_v1/data/os8044_v1
# 仅在另一次明确授权后：
$PY scripts/observation_real_four.py
```

脚本从已审提交中的frozen_forward.json核验6694/3510/143/4530及token1/11/20/23，并与当前完整父流计划比对；无法核验则跳过/报错，不另抽样替代。只解码这4对一次（8图像），每对eval/no_grad关闭和开启各1次。禁止真实反向、optimizer、val/test图像。正常协议预处理和模型配置不变。

固定窗口复现：`fixed_windows.json`是明确的小型冻结manifest。调用方读取JSON构造`FrozenWindows(**json.load(...))`，给已经得到的feature_pair和单图有效掩码，再调用`fixed_window_diagnostic`；不重新算骨干、不传真值、不与native路径混合。默认导出至多64条明细，可设置0…1024；本轮例子三窗口只导出2条，truncated=true。

每对scalar只导出统计；若需全样本精确中位数/P90，给build_observation传同一个ErrorPool，再把pool传summarize_observations，或使用保存的*_error_pool.json复算。不要平均逐对median。detail模式须明确`detail_sample_ids=(sample_id,)`白名单。正常模式`observation=None`不产生诊断载荷。

八指标核心/协议/配置哈希在manifest内；计算源码没有在文档提交中修改。最终交付commit在聊天与ignored的DELIVERY.json侧记，避免自引用SHA。性能/显存仅是观测工程冒烟，阶段时间不能相加替代E2E，正式测速关闭观测。本轮没有执行真实训练、过拟合、模块对照或8/24资源测量。
