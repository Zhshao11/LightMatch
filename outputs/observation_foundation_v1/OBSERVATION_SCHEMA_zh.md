# LightMatch 基础观测 schema v1

版本：`lightmatch.observation.v1`；指标版本：`observation_foundation_v1`。本接口只读、显式、可关闭，无新增参数或依赖。

## 开关和数据流

```python
request = ObservationRequest(mode='scalar')
output = model(image0, image1, image_valid_mask0=m0, image_valid_mask1=m1,
               observation=request)   # 无reference或配对标注
# forward结束后，外部才加入名义几何和监督支持：
labels = nominal_labels(output, reference_input, supervision_masks, config['supervision'])
record = build_observation(output, request, source_positive=labels['positive'], labels=labels,
    reference=reference_input, supervision_masks=supervision_masks,
    sample_id=sample_id, data_identity=data_identity, error_pool=pool,
    source_code_commit=commit, source_tree_sha256=tree_hash,
    config_sha256=config_hash, protocol_sha256=protocol_hash,
    weights_state_sha256=weight_hash)
```

|模式|行为|
|---|---|
|normal：None/off|正常返回值不变，无observation_capture，不计算诊断矩阵、不保存额外粗描述符、不增加观测CPU同步|
|scalar|按items选择ranking/candidate/local/workload；每对只返回计数、统计、状态和有限整数排名直方图，detail.rows为空|
|detail|必须在detail_sample_ids显式允许当前sample_id；detail_limit是每观测项上限，范围0…1024；默认64，不导出特征/注意力/稠密矩阵|

只选workload时不捕获ranking特征。capture来自同次forward，张量全部detach，保留在设备上，不把标签传进模型。外部观测器使用no_grad，输出JSON没有Tensor或计算图；调用者应在写入后释放forward输出，不把原forward本身的训练图跨步缓存。原基座已有features/coarse/fine返回值保持原样。

## 身份和坐标

每对记录：schema_version、observation_version、sample_id、data_identity、代码commit/源码树hash、config/protocol/weight-state hash、mode、requested_items、input_hw、coordinate_system、unit、output_status、paths、detail_export。

- ranking：整数粗网格ID，xy对应真实s8中心0+8i。
- windows：输入像素连续xy，源s8锚点固定；s2浅层cache采样9×9、步长2、零边界。
- localization：通过同次forward的Frame inverse恢复为**原始目标像素**，误差与原始目标坐标同单位。
- geometry：模型输出已恢复到协议原图坐标；外部传给attach_geometry的是原坐标reference。传给候选/局部诊断的reference则是input坐标reference。若有预处理：`A_input=P1 @ A_original @ inverse(P0)`，不可混用。

真实样本不额外resize/crop/pad，P0/P1为identity；现有Frame往返及新局部误差单位测试覆盖非identity的恢复。

## 粗交互前后

实际捕获位置是CrossContext.prepare之后的32维特征（包含原有投影和位置项），以及一次interact+FFN输出的32维特征；不是原始96维骨干输出。两侧同时捕获，双向交互仍使用原来的交互前输入，原顺序未改。

统一读出：两端L2 normalize后cosine；无新增学习投影。按至多32个源行分块计算诊断相关，分别处理前后，避免保留两份全矩阵。排序分数降序、并列target ID升序；不包含dustbin、不送入实际候选选择。

固定可匹配源集合E：图像有效、外部known_source=true、共同可见、在相同合法目标集合内至少有一个正边。nominal_labels复用现有6px粗正边规则，默认known_source来自**名义参考源支持**，不声称物理逐点可靠性。外部可提供known_source=false表示未知。另列unknown、known-unmatchable、visible-without-positive和图像invalid源，不强行选唯一正目标。

对i∈E，最佳合法正目标排名 `r_i=min_{j∈P_i} rank_i(j)`。rank1分子为Σ[r_i=1]，top5分子为Σ[r_i≤min(5,合法目标数)]，共同分母|E|。无正目标分母为0，比例null。保存count/sum/mean/median/P90及整数排名直方图；detail只导出前N个源ID与最佳rank。前后使用完全相同E与合法目标集合，读出与原生confidence分开命名。

## 实际候选和局部窗口

只读取原生`coarse_ids`，不使用训练辅助正边补齐候选。实际推理顺序不变：cosine/temperature→带dustbin的双向概率→双向互选→两侧严格胜过dustbin→原阈值→稳定降序/ID并列→预算64。

令W是实际原生窗口多重集合；每个窗口对其源锚点有名义参考目标q。`actual_sampling_support`将q映射到实际规则网格，检查：q有限且在网格闭范围内；q所需的所有**非零权重双线性角点**都在网格内且local_allowed=true。零权重角点不影响边界/整数中心。目标落在掩码孔洞或需无效角点时，不因矩形包含而判窗内。不做窗外标签裁边。local_allowed本身由原模型单图支持采样严格>.999与源锚点支持决定。

有效窗口C还要求源监督支持、目标参考支持、known-source及源∈E。此“名义覆盖”定义比原fine loss的矩形条件严格，**只用于观测，不修改fine loss、正边、ignore、sigma或beta**。同时保留training_effective_target_count，以免把新诊断分母当旧损失分母。

|字段|定义|
|---|---|
|effective_coverage_numerator|E中至少有一个窗口属于C的唯一源数|
|effective_coverage_denominator|固定|E|，与输出筛选无关|
|effective_coverage_ratio|上述总分子/分母；0分母null|
|no_candidate_eligible_source_count|E中没有实际原生候选的源数|
|candidate_without_legal_target_source_count|E中有候选但所有窗口都不属于C的源数|
|condition_window_inside_count / candidate_count|有效窗口行数/实际原生窗口行数；重复行保留在窗口分母|
|inside_rectangle_count|仅几何矩形包含，独立于网格支持检查|
|actual_grid_contains_target_count|实际图像有效网格能采样q，尚不包含监督支持条件|
|rectangle_inside_but_grid_support_invalid_count|矩形内但实际网格支持不通过|
|window_inside_but_supervision_invalid_count|网格内但源/目标监督支持无效|
|empty_or_unsupported_window_count|local_allowed完全无有效位置|
|target_outside_window_count|有限目标在网格范围外|
|unknown_target_count|外部known-source为false的窗口|

spatial.eligible/candidate/effective分别记录固定4×4源图格数、唯一源数、空间范围。candidate包括所有实际原生源；effective为E中有效覆盖源。不能用一个覆盖率代替三项。多候选共享源在唯一源统计中只计1，在窗口统计中仍逐行计。

## 局部和损失路径

local报告输入窗口数、有效/无效输出数、名义覆盖目标数、原fine loss有效监督数、非有限预测、无图像采样支持、不可采样目标及未知目标。误差集合仅取名义覆盖、有finite且valid预测的窗口，`||P1^-1(pred)-P1^-1(q)||2`，单位原目标px。保存count/sum/mean/median/P90；空集合数值null，status=no_valid_errors，不删除失败窗口。

近均匀/双峰计数复用已有local_window_report；这些诊断不参与拒配。原“均匀或分离双峰产生错误中间点、valid仍true”的反例保留在原回归测试中。模型能力仍是粗拒配＋局部支持检查，source固定/target连续精化；没有局部无匹配头和双侧精化。

training_paths由调用方传入**已经计算过的training_loss detail**，抽取native/auxiliary各自窗口数、有效目标数/比例、loss、空间覆盖；不重复执行loss/采样。推理无loss时status=not_computed，native/auxiliary=null，不能写0。辅助结果不并入native覆盖或局部误差。

## 精确汇总与JSON

每对scalar不含逐窗口误差。外部ErrorPool只保留各样本的真实有限误差Python数值；sample ID去重，可单独序列化为error_pool.json以便重算。汇总验证pool与有local记录的样本集合完全一致，从合并的**真实误差集合**算median/P90（linear quantile），不平均逐对分位数。没有提供pool时明确exact_error_pool_not_supplied，不虚构0计数或分位数。

覆盖和条件窗内率汇总Σ分子/Σ分母，保留missing/available pair数，不用逐对比例均值。排名汇总同样累计count。每对记录和误差池保留，即使网络/几何失败。标准JSON使用allow_nan=false，已识别的非有限预测明细为null并带失败计数；禁止NaN/Infinity，不能将缺失替换0。

## 固定共同窗口与几何

FrozenWindows包含sample_id、有序window_ids、source_ids/source_xy、target_center_xy、fine_stride=2、window_side=9、support_rule和整体canonical hash。验证整数源ID对应当前特征的源坐标；manifest只定义诊断输入，不接正常forward。fixed_window_diagnostic要求eval，调用原fine.forward，不再运行骨干；恢复fine的运行元数据，返回有界JSON，支持空窗口。该离线路径与native/auxiliary分别标识。本轮只验证合成固定清单，不比较模块。

attach_geometry把原生valid对应交给**未修改**核心evaluate_pair，单独报告geometry_solved、registration_success、filter_status、metric_status和原始逐对指标。空匹配、点不足、RANSAC/退化失败仍保留记录；无有效参考probe/非法reference记metric_status=invalid_evaluation_reference_or_input，求解/SR为null而非假装已求解失败。图像支持与公共评价支持分离，观测不进入几何拟合。accuracy与几何状态不用于本轮选方案。

workload.native记录双侧有效粗点数、原生相关矩阵尺寸、K、窗口边长、局部张量规模及输出数；workload.diagnostic只记额外诊断dot-products和descriptor维度。观测耗时/显存不是模型正式资源成绩，原阶段独立同步时间不能相加替代端到端时间。正式测速必须关闭观测。
