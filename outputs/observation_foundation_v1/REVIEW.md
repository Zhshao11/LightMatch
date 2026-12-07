# 观测接口 v1 审查导航

运行版本和最终交付版本分开记录，见REPORT.md、manifest.json；逐文件差异见BASE_DIFF.txt。新增可学习参数0，配置、损失、辅助采样、骨干、coarse/fine选择规则、指标核心、冻结协议未改。

|观测点|文件/函数（当前执行版本）|真实张量语义|坐标系|消费者|
|---|---|---|---|---|
|同次粗交互前/后|models/context/simple.py:CrossContext.forward；models/matcher.py:LightMatch.forward|prepare后32维(投影+位置)，interact后32维；两侧捕获detach|s8源/目标粗索引，0+8i中心|coarse_ranking_report|
|原生相关/拒配/排序|models/coarse/global_match.py:GlobalMatcher.forward/select_candidates（未改）|双向dustbin概率→互选→拒配→阈值→稳定排序→64预算|粗整数源/目标ID|candidate_report、workload|
|实际采样窗口|models/matcher.py窗口采样；models/fine/local.py:LocalRefiner.sample/readout（未改）|K个9×9、step2、零边界及local_allowed|输入连续xy|actual_sampling_support、window_geometry|
|局部定位|observation.py:local_report，复用losses/diagnostics.py:local_window_report|source固定，target soft期望；actual覆盖与原loss分母分开|input→同次Frame inverse→original target px|误差池、scalar记录|
|原生/辅助训练诊断|losses/supervision.py:training_loss（未改）；observation.py:_loss_report|直接提取已算detail，不重采样、不重算loss|路径分别记录|training_paths.native/auxiliary|
|固定共同窗口|observation.py:FrozenWindows/fixed_window_diagnostic|外部冻结ID/中心清单→原fine.forward|input xy、明确scale/support|独立fixed记录|
|最终几何|observation.py:attach_geometry→evaluation/registration_metrics.py:evaluate_pair（未改）|原生预测原坐标→公共过滤/RANSAC→固定probe|原协议xy/目标px|geometry/原逐对指标|

## 核心审查函数

- ObservationRequest / request_config：items按需、scalar/detail/off，detail_sample_ids白名单，detail_limit上限。
- nominal_labels / _classification：复用6px正边，区分图像无效、unknown、unmatchable、可见无正网格、固定可匹配集合。
- coarse_ranking_report：同一E、目标集合、L2 cosine、分块相关、稳定ID并列、多正最佳rank；无dustbin和学习参数。
- actual_sampling_support：检查实际规则网格所需的非零双线性角点，不用外接矩形替代；边界/孔洞测试。
- candidate_report：唯一源覆盖与逐窗口条件率分母分开，4×4三种覆盖分开。
- local_report：实际支持和训练标签分母分开，Frame单位恢复、非有限失败计数、零有效null；只保留有界明细。
- _loss_report：只抽取已有训练detail，原生/辅助不混算；未计算loss为null。
- ErrorPool / summarize_observations：准确pooled median/P90，总分子/分母，身份集合校验。
- FrozenWindows / fixed_window_diagnostic：manifest哈希、source ID/坐标验证、eval、复用原fine，恢复运行元数据，无图和特征导出。
- attach_geometry：原核心未变，几何解成功与SR成功分开，无效参考和网络失败分开。

## 测试与复现入口

`tests/test_observation.py`含14个新唯一用例（输出/状态/RNG、完整CPU更新和优化器、排名、孔洞与边界、重复源和反例、非有限/单位、固定窗口、pooled统计、标签隔离、按需捕获、几何手算、已审源码对照）。另保留31个原测试，总45个唯一用例，不累计重复执行次数。

`scripts/observation_acceptance.py`：完整CPU唯一测试验收，实际计数optimizer.step；重定向旧测试生成物，避免覆盖历史结果。
`scripts/observation_synthetic.py`：两组合成样本JSONL/汇总/有界明细，0更新。
`scripts/observation_gpu_smoke.py --gradient-only`：现执行版本256×256 CUDA逐参数梯度/状态/RNG严格比较，0额外更新。
`scripts/observation_real_four.py`：历史commit核验4个ID/token，恰好8次冻结前向，0真实更新。

## 待审限制

这是名义几何观测接口，不是新的匹配能力或物理真值召回。随机初始化真实4对只用于接线，不能作为方法成绩。初步GPU两次更新证据在边界收紧前，最终版本只追加无更新的严格梯度/输出比较，两个执行版本必须分别审查。没有正式8/24资源成绩、真实训练或新模块。CPU全更新优化器严格相等；初步GPU只保存参数state hash与loss/梯度范数相等，不夸大为GPU更新优化器全state比较。规范字段公式详见OBSERVATION_SCHEMA_zh.md。
