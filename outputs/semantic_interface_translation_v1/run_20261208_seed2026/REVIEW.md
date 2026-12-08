# 审查入口

基础提交：`69e7f047541de7fd6f8512d68aff8946c278ac3a`。执行提交：`96107383a218768d5b30941ae7d88bc0d5cb499e`。最终文档提交不改执行代码。没有任何教师/学生/匹配器参数更新，真实图像访问0。

|新增文件|重点|
|---|---|
|src/lightmatch/experiments/semantic_translation.py|坐标矩阵，界面中点，共同类别交集，固定查询/轮廓，半像素EDT，固定分母/惩罚，公平B/C，Powell调用预算，逐对聚合|
|src/lightmatch/experiments/semantic_access.py|训练1500稳定ID无放回30；未知/val/test/非名单ID先于文件I/O拒绝；授权路径与内容哈希|
|configs/semantic_interface_translation_v1.yaml|所有参数和展示规则冻结；teacher阻塞、真实读取关闭|
|docs/semantic_interface_translation_v1/teacher_evidence.json|官方文档及现有DINO权重核查；骨干/原型不等同地物分割；未核验字段保留null|
|docs/semantic_interface_translation_v1/coordinate_audit.md|名义真值来源与optical→SAR_aug方向，resize/crop/pad与像素中心|
|scripts/semantic_interface_translation.py|只读预检/合成/清单交付，不提供教师阻塞绕过或真实图片入口，不调用原train/val/test|
|tests/test_semantic_translation.py|13项合成/公平性/隔离测试，无模型或参数优化器|

核对`git diff 69e7f047541de7fd6f8512d68aff8946c278ac3a 96107383a218768d5b30941ae7d88bc0d5cb499e -- src/lightmatch/models src/lightmatch/losses src/lightmatch/data src/lightmatch/evaluation src/lightmatch/geometry.py configs/foundation_v0.json configs/foundation_train30_seed2026.json protocols`应为空。没有运行旧全套测试，因为其中包含本任务禁止的模型参数更新。

先查teacher_manifest/status，避免把BLOCKED结果读成真实实验成功；再查coordinate_audit与tests；最后查sample/access/coverage、合成记录、基座保护及manifest。真实CSV为空、coverage未知值和合成图SYNTHETIC标识均应保留。当前不具备研究有效性结论，不进入新模块或训练。
