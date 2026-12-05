# 数据与八项指标协议接入

## 权威快照与访问范围

原始本地JSON、指标说明、核心实现和zip先读取再接入。未改原件。`protocols/SOURCES.json`逐项记录原路径、快照、SHA256和UTC复制时间；zip的12个条目在third_party/metrics_toolkit完整解包，核心指标在 `src/lightmatch/evaluation/registration_metrics.py`原样复制。`protocols/extracted_fields.json`逐字段提取实际JSON内容，未规定字段单列UNSPECIFIED。

JSON身份：OSdataset256_train1500_val176_test316_v3。仅从官方train8044选module_train1500/module_val176/module_test316，保留原split=train。冻结subsets取自服务器现有v3 metadata，逐角色canonical哈希和evaluation_instances文件哈希已对照JSON验证。未用历史952替代。`scripts/preflight.py`检查pair_id重复、角色交叉、父组交叉、模态文件SHA交叉、membership顺序/parent以及实例顺序。全父plan在OSData建立时校验JSON指定SHA，并逐条确认选中记录一致。

1500/176/316分别对应372/44/78个分发512父组；文件内容hash无跨角色交叉。检查只针对元数据，不做像素/近重复/地理新审计，不证明原始scene独立。没有自行重划分或去重。数据本体不进Git，DATASET_ROOT/FULL_REFERENCE_DIR由环境变量给出。清单元数据是小型可追溯协议快照。

本轮foundation解码器只允许module_train，最多4个不同pair_id；val/test在文件读取前抛PermissionError。正式模式只由未来显式训练入口开启，module_test始终被此加载器封存。当前四对训练冻结前向可使用训练流确定的在线扰动，但模型只接收图像和单图支持，不接收矩阵。真实前向eval/inference_mode，hash确认参数和BN buffers均不变。

## 像素与随机变换

顺序optical→SAR_aug，xy，左上角零基整数中心，输出误差在原256×256 SAR_aug像素。光学未扰动，SAR按A_forward做cv2.warpAffine，INTER_LINEAR，常数0，不设WARP_INVERSE_MAP。mask0全true；mask1同矩阵warp全1后严格>0.999。基础uint8/255，不做log/minmax。v0对真实输入不额外resize/crop/pad，接口和测试覆盖显式Frame变换。

online seed=SHA256(base_seed/pair_id/presentation_token/OS8044-online-v1)前8字节little。先angle[-10,10]、共轴scale[.9,1.1]、translation[-16,16]^2、shear[-5,5]^2，再按R@H@S、center127.5构造平移列。完整8044 randperm(seed+epoch)后过滤角色，仍使用完整父位置作token。val/test必须消费保存实例矩阵，禁止重采样/二次warp。当前不加载其图像。

原始OS对只有名义已配准，A_forward只描述附加合成扰动。没有精确物理点标注、逐点真实可靠性或原始scene身份；不把identity解释为零误差真值。损失用的6/10px标签与2px局部高斯是本实现可审查方案，不冒充最终指标或JSON批准阈值。

## 八指标权威含义（文档与核心相符）

I：原生匹配完成后，公共筛掉非有限/负分、越界、支持采样≤.999的对应，保持重复与亚像素原值。O：公共cv2.estimateAffine2D接受的RANSAC原始返回内点索引，不重投影替换，不按拟合重新造内点。

公共6DoF affine：每对setRNGSeed(20261125)，float32拟合输入，RANSAC阈值3，maxIters5000/confidence.999/refine10，至少3点尝试、至少6返回内点接受；退化、奇异、非法矩阵、空输出均记录失败。GT不进入此后端。原始对应留float64。

|指标|定义/分母|
|---|---|
|SR|独立16×16固定源网格探针，经参考支持筛选，估计探针RMSE严格<5px；全计划影像对为分母，失败计0|
|NCM|先参考误差严格<3px，再对正确目标坐标精确unique；最终正确数在全计划对求均值|
|Recall|每对NCM / 初始正确目标唯一数B；B=0记0；全对宏平均×100|
|Precision|每对NCM / 最终原始匹配行数NOM（含重复）；空记0；全对宏平均×100|
|RMSE|每对sqrt(mean(sum(2D probe error²)))；八列主表为所有有限有效估计的逐对均值，含≥5px有解对；全失败None，另报中位/P90/失败数|
|Params|完整实际推理模型参数对象去重numel/1e6，含冻结参与推理参数，不含buffers/optimizer|
|GFLOPs|一对两张256图的完整实际forward，1MAC=2FLOPs，主要conv/GEMM/attention与声明opaque算子，按固定24真实验证样本均值|
|Speed|CPU uint8预载→预处理/H2D→完整模型→D2H→公共filter/RANSAC；不含磁盘/扰动/GT评价；360次实际串行对数/正式循环秒数，不能用中位延迟倒数替代|

探针每轴7.5,23.5,...247.5，不用匹配点或RANSAC内点替代，不因预测越界删探针。空、点不足、几何失败保留样本，error=None。独立核心summarize校验完整顺序与全分母。合成手算案例（12点平移、5px边界、空/不足/退化）与adapter逐项一致；工具包独立验证也单独运行，不加载历史预测缓存。

## 两份协议的范围差异：禁止拼表

JSON模块协议与八指标文档不是相同实验范围：前者1500/176/316并默认只开启SR3/5、RMSE中位/P90、CI等；后者描述完整8044/952/1696及八列主表。二者SR阈值、后端、坐标原则一致；均值/中位分别命名可以共存。LightMatch保留八指标核心的RMSE_pixel均值，并保留JSON要求的median/P90，绝不把中位数写进八列均值。

资源轨道现已按本轮审查意见确认：**本阶段采用module_train_partition_quick8_v3**，8个固定module_val实例，1轮、每对1预热和3次正式E2E/驻留network（各24次），两种时间交替测量；24个官方val实例、3轮完整对比轨道留到之后，不能拼为统一成绩表。已逐条核对8个身份存在于module_val和冻结evaluation_instances，并绑定保存矩阵的manifest哈希。本轮只核查元数据，原JSON enabled=false保持不变，没有加载这8对图像或运行正式资源测量。

默认模型image_valid_mask不使用reference_support。reference_support的真实函数体用A_forward warp全1图，是SAR_aug生成边界支持，不是依据两图交集单独计算的共同可见掩码；但它确实依赖生成矩阵，旧调用链确实让它影响模型。原JSON规定支持的生成/公共过滤用途，未明确许可作为默认通用网络先验，因此已移出模型接口。监督与评价支持各存副本。原始指标核心及其使用evaluation_support的公共过滤保持不变，仍是需要所有对照统一采用的协议条件。

资源适配用ResourcePair显式存image_valid_mask和evaluation_support_mask；兼容核心公共过滤的mask0/1属性只映射evaluation_support。prepare_image_pair从image_valid字段准备网络输入，绝不将评价支持转交网络。module8 bundle校验固定ID顺序、保存实例manifest哈希、全栅格图像有效性及与冻结矩阵完全一致的评价支持，避免计时链和准确率链使用不同公共过滤。原八指标24对CLI不能直接运行module8；本轮未实现或执行模块8对完整计时驱动。
JSON还要求SR3和按父组bootstrap CI。当前训练入口选模只使用规定的SR5；通用模块摘要额外函数保留SR3、median/P90和组bootstrap语义，完整真实评测本轮不运行。几何/匹配前五指标已接原核心，Params/合成FLOPs已接原资源函数。正式Speed可由原工具包调用统一forward适配，但真实manifest选择须先确认范围。
