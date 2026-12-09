# 运行状态与有界恢复

已使用现有环境启动真实训练，**不要重复运行prepare或另开一次supervise**。冻结预算A/B各30epoch，严格SR@5px开发选点，测试316封存。完整入口和故障停止规则见同目录`REPORT.md`。

## 路径

```text
PYTHON=/mnt/sda/zhushihao/data/anaconda3/envs/py3.10/bin/python
EXECUTION=/mnt/sda/zhushihao/LightMatch/.local/prototrim_bl_train_v1/execution_v2
RUN=/mnt/sda/zhushihao/LightMatch/.local/prototrim_bl_train_v1/run_20261209_seed2026
DATASET_ROOT=/mnt/sda/zhushihao/data/lightmatch_module_v3_train1500_dev176
FULL_REFERENCE_DIR=/mnt/sda/zhushihao/LightMatch/.local/bl_transfer_20261209_v1/references
```

每组只能看到自己的GPU UUID，监督器不创建CUDA上下文。A使用GPU2，B使用GPU3；程序每25更新复查是否有外来计算进程。没有占用GPU0／1／5／6上原有任务。

## 只读状态查看

```bash
ssh bl_tunnel
cat /mnt/sda/zhushihao/LightMatch/.local/prototrim_bl_train_v1/run_20261209_seed2026/status.json
cat /mnt/sda/zhushihao/LightMatch/.local/prototrim_bl_train_v1/run_20261209_seed2026/A/status.json
cat /mnt/sda/zhushihao/LightMatch/.local/prototrim_bl_train_v1/run_20261209_seed2026/B/status.json
tail -n 10 /mnt/sda/zhushihao/LightMatch/.local/prototrim_bl_train_v1/run_20261209_seed2026/A/console.log
tail -n 10 /mnt/sda/zhushihao/LightMatch/.local/prototrim_bl_train_v1/run_20261209_seed2026/B/console.log
```

每25更新刷新一次status，逐更新日志和recovery保存更频繁；两组可能暂处不同更新位置，不能将快照计数差异误认为预算不同。两组各自的epoch文件保留验证成功数、分母、失败信息与best选择记录。

原始进程ID见`processes.json`；PID只对当前这次运行有效。若存在STOP或failure文件，应读取具体原因，不能直接删除标记来“恢复”算法故障。

## 复核身份

`run_plan.json`绑定源码执行提交`0b46600e95d41d84bb9e88e2c354a7dab43f6f6b`及全展开配置、数据／协议／参考元数据哈希、原始CPU初始化文件哈希、环境与设备。`step0_identity.json`额外绑定完整原始GPU检查点和起始RNG哈希；GO屏障核对两组共同初态后才允许更新。

本地交付`frozen_run/`是这些小体积冻结记录的副本，**不是另一份训练运行**。`target_gpu_gate/`只有目标机合成验收记录，六次合成更新不计入真实训练预算，未继承其任何模型或优化状态。

不要在正在执行的`execution_v2`里拉取新提交、改源码或改协议；源身份变化会停止运行。文档交付在另一工作区完成，实际执行commit保持不变。

## 环境中断恢复边界

程序使用实际batch4，每批更新完并清除梯度后原子保存recovery，包含模型、optimizer、全部RNG、epoch／next_batch、已完成更新数／呈现数、学习率位置和最后提交日志记录。日志与recovery之间中断时，可以只恢复最后缺失的一行或截去未提交尾部，其他日志缺口／冲突即报错。

仅环境中断且确认原进程已经结束、GPU无外来进程、身份未变时，可在同一执行commit以`supervise --resume --run <原RUN>`恢复。恢复仍属于同一次授权预算；未提交batch用相同sample_id／token重放，不多计更新。已有进程持有运行锁时重复启动会被拒绝。

OOM、非有限、数据／源码身份变化、零覆盖停止属于需审查的失败，不属于普通环境中断；禁止直接删除STOP后续跑。不得改batch、AMP、LR、阈值、初始化或教师开关后沿同一身份继续。

本次没有新建环境。既有Python3.8环境不满足项目要求，选择现成Python3.10环境而未修改任何环境包。运行结束后不会自动执行测试、资源测速、额外训练或新模块实现。
