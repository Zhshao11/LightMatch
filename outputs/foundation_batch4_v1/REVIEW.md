# 真实batch4适配审查入口

以REPORT.md、manifest.json和BASE_DIFF.txt为总入口；此分支只做批处理，没有正式训练/测试。

|文件/函数|改动与审查重点|
|---|---|
|models/backbone/adapter.py:FeatureBackbone.forward|CNN本来可接batch，只将粗valid扩展为[B,L]；BN/卷积构造、通道和共享参数未改|
|models/backbone/adapter.py:split_features|整批CNN后切保梯度视图，明确保留batch_index|
|models/matcher.py:forward/_match_pair|一次每模态B图骨干；逐对context/coarse/局部读出；B1旧键；B>1有序pair_outputs和candidate offsets/index|
|geometry.py:sample_map_indexed|显式batch_indices加入gather地址，非零双线性权重/零边界原公式；B1继续旧分支|
|models/fine/local.py:sample|只传batch_indices，不改增强层、相关或坐标读出|
|losses/supervision.py:coarse_loss/fine_loss|增加可选原始sum，原mean公式/默认返回保持；有效count日志|
|losses/supervision.py:training_loss_batch/reduce_pair_objectives|与旧累积目标一致的逐对均值，真实空pair保留0贡献，不做全batch count重权|
|batching.py:collate_training_pairs|真实图像cat到B、矩阵/掩码/身份匹配，拒绝空/重复身份|
|training.py:train_actual_batches|一次B图forward/backward/update；尾部不足在加载前丢弃；旧累积保留仅回归|
|scripts/train.py:formal|改用实际batch函数，不启动本轮外训练，不改原配置LR/损失/精度|
|observation.py:build_batch_observations/fixed_window_batch_diagnostic|按sample_id连接外部标签/辅助detail/固定manifest，逐对绑定batch_index；不加网络GT入口|
|evaluation/adapter.py:prediction_arrays/batch_prediction_arrays|批匹配不能直接进入单对RANSAC，先按身份拆分；指标核心未动|
|tests/test_batch4.py|10个新增唯一用例；原45个测试全通过，总55|
|scripts/batch4_acceptance.py|唯一测试和step计数，历史输出重定向|
|scripts/batch4_gpu_acceptance.py|预声明容差、GPU空闲检查、eval逐对对照、off/on逐参数梯度和2次更新全状态对照|

关键文件未改：context/simple.py、coarse/global_match.py、RepVGG层实现、losses/sampling.py、losses/diagnostics.py、八指标核心、config和全部协议清单。模块/参数/buffer签名与原版本相等，见structure_and_protocol_audit.json。

审查数值分母时先读LOSS_REDUCTION_zh.md；特别区别“补齐无效窗口不影响单对项”与“真实全空pair按原目标计0且仍除以B”。训练态BN跨batch统计改变是预期行为，不要求与四次B1训练态相等。eval候选ID/顺序/预算必须严格相等，连续量容差测试前冻结，未放宽。

最终GPU执行和CPU测试均在报告所列执行commit；之后仅文档/结果提交，不能用交付SHA冒充执行SHA。后续30epoch配方、正式测试和正式资源测量本轮没有执行，不能因本次通过自行启动。
