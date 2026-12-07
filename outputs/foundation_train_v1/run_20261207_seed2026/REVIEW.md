# 固定30轮训练审查入口

执行提交：`564d614356c98f42247e0b4fadcf7092134f4c00`。对比基座：`f419880a3cd158d42465f284983fd2fed1f872d4`。执行前59项唯一CPU测试全部通过，失败/错误/跳过均0，完整测试ID及合成更新计数见tests.json/log。此前已审查GPU实际B4 FP32 off/on验收不作为本次真实训练更新或指标。

|文件|审查重点|
|---|---|
|configs/foundation_train30_seed2026.json|固定配方、seed2026、新随机初始化、test=false；原有模型/候选/监督字段不变|
|scripts/foundation_train30.py|prepare冻结身份，实际B4训练，每更新恢复点，逐轮全176验证，SR@5严格选点，best锁定，开发8实例资源与独立开发诊断；没有test模式|
|src/lightmatch/fixed_recipe.py|精确lr公式、RNG/模式/参数/BN隔离、原子checkpoint及严格身份恢复|
|src/lightmatch/losses/supervision.py|仅增加默认True的diagnostics开关；False跳过重诊断，计算/监督/辅助候选不变|
|tests/test_fixed_recipe.py|完整lr边界与单调性、日志开关loss/梯度/分母/候选精确相同、验证状态隔离、恢复的优化器/RNG/更新轨迹一致|
|scripts/fixed30_acceptance.py|59个唯一用例，旧测试写入重定向到新目录，不覆盖历史验收产物|

`git diff f419880a3cd158d42465f284983fd2fed1f872d4 564d614356c98f42247e0b4fadcf7092134f4c00 -- src/lightmatch/models src/lightmatch/geometry.py src/lightmatch/losses/sampling.py src/lightmatch/losses/diagnostics.py` 应为空。指标核心、数据loader、协议/划分也未修改。新增内容没有可训练参数，不修改BN、局部窗口、拒配或预算。

复核顺序：run_plan/step0身份 → tests → epoch_selection及30个epoch记录 → training_curve及完整update日志 → evaluation_lock/checkpoint哈希 → development_best_accuracy逐对失败与分母 → resources原始计时/计算覆盖 → development_diagnostics与error_pool → manifest文件哈希。

注意三个边界：开发选点指标含选择偏差，不能称为封存测试成绩；module8资源与176对精度是不同总体；监督与评价支持由名义变换计算，模型输入仅使用单图有效性掩码。源侧固定s8中心、目标单侧连续定位，当前为粗阶段拒配加局部支持有效性检查，并未实现完整细阶段拒配。

运行中仅保存有限scalar日志，不采集全量特征/相关矩阵。训练辅助/原生计数和分母分开记录；锁定后的开发诊断仅原生路径，不用辅助窗口替代候选。不因诊断瓶颈回改配方。
