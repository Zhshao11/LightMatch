# LightMatch 基座固定30 epoch训练结果

**本轮完成。** 单种子2026、单固定配方、实际batch4、FP32训练30轮，共11,250次真实更新、45,000对次训练呈现；每轮完整开发验证176对。按严格SR@5px选定 **epoch25：9/176，5.113636%**。epoch26同为9/176，按平局保留较早轮次。没有追加训练、搜索、改配方或测试集预测；316对测试继续封存。结果总体较弱，不能把工程完成视为精度验收通过或最优性能。

## 身份和源码

- 已审查实际batch4基础提交：`f419880a3cd158d42465f284983fd2fed1f872d4`。
- 本轮执行提交：`564d614356c98f42247e0b4fadcf7092134f4c00`。
- 分支：`codex/foundation-train30-dev-v1`；最终交付提交仅添加本目录文档/结果，完整SHA见Git分支HEAD及最终聊天交付记录，不能替代执行提交。
- 执行源码树SHA256：`67fff9317beea7bd680a70de40f89d419cd2831d4267daf0f470565ab633da5c`。
- run_plan文件SHA256：`eb6d64bcfda06603590742155b59fe4b79d527024e016fb0cb794e4f2d42797f`。
- 配置文件SHA256：`27249a46061f8ef58128fd62e520c3ef5445a7c7b9e1fb9bf8012820402089d6`。
- 展开配置规范哈希：`dc9d89608ee95d89902a94c43b32af54582baf0fddf6e1bbbc7a4e292de7c52e`。
- 模块协议SHA256：`dca2457eb0fc0324eb6fc729dd6eb3286a59cf51523cc6c874c9dcd05131a259`。
- 八指标核心SHA256：`f8d39e34579a7b39f8cd9946813a4e81e9a18ecaa1e126255556ee2edf5c7b7d`。

权威配置来自此前指定的 `OSdataset_256模块验证配置_v3.json`，已核验与仓库module_v3字节一致。没有另造配置或重新划分。运行时git_dirty=True来自保留的未跟踪历史产物和本轮输出；运行源码已提交，tracked runtime diff为空。历史GPU验收目录、baseline_identity.json、父目录预检均保留。具体改动与审查命令见REVIEW.md。

源码只增加运行配置/调度/恢复/记录与测试，loss增加重诊断开关且默认行为不变。模型层、参数量、BN、交互、监督、辅助采样、候选筛选和局部定位规则、数据loader及指标核心均未修改。重诊断开/关的loss、梯度、候选与分母严格相同测试通过。

## 原始初始化与固定运行

初始化为新建随机模型，seed=2026，没有加载预训练、GPU合成更新权重或历史best/last。step0状态SHA256：`e2a1f99828f892409a789179ce0190a54eb4e4be9dbc6eb18b991b31c44c07a0`。step0检查点文件SHA256：`10e7de08f7fb2a30da8614e9d122feae83d7c16dbf61086c9a3fd197246daaab`。step0仅保存未接受真实更新的状态，没有额外评价step0/last来选点。

实际batch4，shuffle=True/drop_last=True，无梯度累积；每轮375步，1500可整除4，丢弃样本0。S=W=375，T=11250。AdamW统一所有可训练参数weight_decay=1e-4，betas=(.9,.999)，eps=1e-8；按用户公式一轮线性预热后余弦下降，u=0为1e-6，u=374/375均1e-4，u=11249为1e-6，每步step前设置，无叠加scheduler。没有裁剪、EMA或新增增强/正则。

模型/全局训练RNG/辅助种子2026；保留冻结数据流base_seed20261204及原8044置乱位置token，避免改变既定在线仿射。两种种子语义在run_plan中分别记录。loss维持逐pair归一化后对真实B4平均，不改成跨batch合并分母；名义几何监督不宣称物理配准真值。

设备：GPU4 `GPU-cb2b0088-8405-6617-efa1-a749f688608a`，RTX5090 32607MiB，驱动580.178.04。Python3.10.20、Torch2.11.0+cu128、NumPy2.2.6、OpenCV5.0.0。FP32，AMP/TF32关闭，确定性算法开启，cuDNN benchmark=False；Torch/OMP/MKL/OpenBLAS 4线程，OpenCV1线程。没有停止其他GPU任务。训练+逐轮验证计时合计2473.11秒（约41.22分钟；epoch计时含当轮保存/验证，非纯GPU训练时延）。训练峰值allocated505.295MiB、reserved544MiB。

## 数据身份与访问

|划分|对数|supplied512父组数|清单规范SHA256|
|---|---:|---:|---|
|module_train|1500|372|18681f0279f6f7d5135b44cb5632e59f2edb85df1f826bda0f648364d773c11e|
|module_val|176|44|687206b98e930bf76c364c2b7fba084a393dc418f03404caa7f936cc5de227ba|
|module_test（封存）|316|78|8287a8af72929bbee86782a75c9e846e165a3054ebfbca709c13de2a150990a1|

pair_id、父组及各模态文件SHA跨划分无交集；全部来自既定原始train池。未证明地理场景独立，也未新增近重复像素审计。数据身份规范哈希 `cece5ef14a72fe3dbd1ad14ffcec96c6347ce75cc57f2955157586632b9e06eb`，父plan字节SHA256 `6a982d8af5b6c186b2224a6c521faf87d50c19864a8606947f32e8f2173d4caf`。

输入灰度/255、256×256、原图整数xy中心，optical→SAR_aug。推理只使用image_valid_mask；参考支持仅用于监督及冻结公共评价过滤/probe，不进入网络。测试加载守卫在图像I/O前抛PermissionError，runner没有test模式。本轮图像访问限1500训练、176开发验证；开发资源8实例均属这176对。没有读取316对测试图像或运行测试预测。

## 锁定best的开发八指标

以下前五项来自 **开发验证全176对**，选点属于本轮训练决策；后三项来自 **固定module8工程资源代理**，并非统一测试总体或正式24对资源轨道。

|指标|值|范围/分母|
|---|---:|---|
|SR@5px (%)|5.113636|9/176；独立16×16支持probe RMSE严格<5px|
|NCM|3.028409|逐对正确目标精确去重数均值，533/176|
|Recall (%)|46.731369|逐对NCM/初始正确唯一目标数宏平均；零分母记0|
|Precision (%)|7.848637|逐对NCM/几何输出原始行数宏平均；零分母记0|
|RMSE (px)|12.451336|有限几何解176/176均值；中位12.244880，P90 18.099538|
|Params (M)|0.087361|87,361，保持原基座参数量|
|GFLOPs|1.109923|module8、动态原生完整前向，1MAC=2FLOPs|
|Speed (FPS)|69.752709|module8固定24次串行E2E；见下文计时边界|

匹配正确性严格3px，NCM由逐点真实计数而来，没有使用平均匹配数×平均正确率。初始正确唯一总数754，几何输出总行数6677，NCM总数533；41对初始正确数为0，空输出0。公共affine RANSAC固定seed20261125、重投影阈值3px、maxIters5000、confidence.999、refine10、至少6内点，未根据成绩换后端。

best全部176对有有限几何解，几何失败0；只有9对满足严格SR@5px，其余167对为配准精度失败，全部保留。SR@3px为1/176（0.568182%）；父组bootstrap条件95%区间[2.272727,8.522727]%仅描述此开发划分，不涵盖种子或场景泛化。完整逐对记录/状态见development_best_accuracy.json，30轮逐对记录见development_validation_history.jsonl.gz。

## 资源原始口径

固定8实例按协议顺序，SHA `6a285439c7b86e615fd31b801f2f0f5a3f616ed493cb983220498b8e8f4c2a4f`；单新进程、无优化器、观测关闭、FP32、B1、原生预算64、窗口9。每对E2E与resident网络预热1次，再交替各3次，总24+24计时；未挑选最快运行。设备UUID与冻结计划一致，CPU不独占。

E2E从CPU uint8预载开始，包含预处理/H2D/完整原生推理/D2H/公共过滤/affine，结束于CPU映射/失败状态可用；不含图像磁盘I/O、warp、GT误差、权重加载或观测。起止CUDA同步，perf_counter墙钟。24次E2E串行调用总0.344073秒，Speed=24/该时间；E2E均值14.333647ms、中位13.212708ms、P90 18.362279ms。resident网络CUDA事件均值11.847608ms、中位11.085152ms、P90 13.806246ms，CPU控制/发射间隙可能贡献事件时长，不称为纯算子时间。

资源峰值allocated94.916MiB/reserved116MiB；CPU进程生命周期峰值RSS1842.418MiB，含初始化，非在线增量。GFLOPs使用torch.utils.flop_counter.FlopCounterMode，完整动态原生路径conv/GEMM/attention计数；不含elementwise、归一化、softmax、插值、索引/排序、传输和CPU几何。没有不透明自定义CUDA算子。计数独立于主计时进行。resources.json保存逐次计时与每实例FLOPs算子覆盖。

## 开发观测：独立一次，不用于选点

锁定best后在完整176对执行一次scalar诊断，未注入训练辅助候选，无重跑测试诊断、全量特征或相关矩阵导出。每条观测绑定相同执行源码/协议/配置/best权重，几何结果与epoch25已保存结果逐字段一致。

1. **粗交互排名**：固定158,093个具有名义正边的有效源位置，rank1由11,408/158,093（7.2160%）变为20,980/158,093（13.2707%）；top5由26.6337%变为44.6996%。这是同一best前向中交互前后观测，不能当成不同训练版本比较。
2. **固定源覆盖/条件窗内率**：11,264个原生窗口中4,748包含合法名义目标，条件窗内率42.1520%；以全部158,093有效源位置为固定分母，覆盖4,748/158,093=3.0033%。预算有限与候选错误共同影响该覆盖，不能把条件率称为全源覆盖。
3. **原生局部定位**：全11,264窗口均输出支持有效坐标；6,516窗外或无合法目标窗口仍有坐标。4,748个合法窗内预测的误差均值5.5098px、中位5.6810px、P90 8.2841px。8,040窗口被既有诊断判为近均匀、2,883为分离双峰。窗内local_score均值0.026938、窗外/不支持0.026991，未显示有效区分。scalar统计不能给出每个双峰中间坐标的逐窗口因果证据；没有用该诊断更改定位或拒配。
4. **与最终几何逐对关联**：9成功对原生窗内率481/576=83.5069%，167失败对为4267/10688=39.9233%；固定源覆盖分别5.6789%与2.8518%。这是描述性关联，不据此调参或选点。完整逐对关联和精确局部误差pool见diagnostic_geometry_relation、development_diagnostics与development_error_pool。

基座能力边界保持：源端固定s8中心、目标单侧连续修正，方向互换可不对称；目前是粗阶段拒配加局部支持有效性检查，没有学习局部“不存在对应”的完整拒配。名义仿射监督不保证跨模态物理真值。

## 训练路径与工程核验

epoch1→30总loss均值12.4406→9.9177；粗loss6.4868→3.5258；细loss5.9538→6.3918。细项总体未随总loss一起下降，且原生有效窗口比例不断改变，因此不把混合细loss变化单独解释为局部定位改善。原生有效监督从epoch1的4,147目标增至epoch30的44,034目标；各轮辅助均24,000目标。

整个训练原生窗口2,879,306、有效目标1,067,307（37.0682%），辅助窗口/有效目标均720,000（100%）。全期count加权路径loss诊断为原生7.0627、辅助5.4712，仅为日志汇总，不能替代实际逐pair→B4归约目标。逐步各path loss/sum/count和逐轮路径曲线均保留。正常训练按授权关闭重诊断，未记录每步空间coverage；开发原生空间coverage保存在各pair诊断，不能与训练辅助混算。

59项唯一CPU工程测试通过（12次合成CPU optimizer.step，非真实训练预算）。正式训练loss/梯度/更新后参数与浮点buffer逐步有限；实际训练日志无空监督pair、无空候选pair，训练OOM/非有限/身份变更/中断/恢复均0。训练态BN按实际B4更新；每次验证检查参数与buffer未变并恢复模式/RNG。

只读事后审计核验所有11,250 lr与用户公式精确一致、30轮1500独立样本呈现/增强token顺序一致、完整176开发顺序一致、33条主要checkpoint文件哈希/身份/模型与优化器有限性/FP32正确，实际updates和恢复游标一致。首次离线审计将cos(pi*p)代数重排，造成1.36e-20浮点差异；修正为原指定的先计算p后乘pi，保持精确等号，未改训练、结果或容差。详情audit_execution.json。

![训练与验证曲线](training_curves.png)

## 检查点与交付索引

授权服务器权重目录：`/mnt/sda/zhushihao/LightMatch/.local/foundation_train30_seed2026/`。权重未提交Git。所有epoch均有完整恢复状态，另保留epoch训练结束边界、step0、recovery、best、last；模型共享卷积仍沿用原模型对象结构，state_dict加载不会重建网络或改变共享绑定。

|产物|文件SHA256|
|---|---|
|best.pt（epoch25）|49d6edc83e353d42020e818449e4eeb83f8803222dadbed4d8c7cd085d83de19|
|best模型状态|f81bb5bcc2bd970124b3d1eb707aa264093aba97eb9071ca18ba7bf710577ca6|
|last.pt（epoch30）|44a58c21fabe4ef4c8be7babffc0e071f180e031fecea92f14eb227def7f9e3e|
|step0.pt|10e7de08f7fb2a30da8614e9d122feae83d7c16dbf61086c9a3fd197246daaab|

checkpoint_identities.json列主要权重路径和哈希；storage_manifest.json列97项原始运行文件（约101.72MB），含全部checkpoint、验证逐对、原始updates和stdout。Git提交小体积文档及压缩日志，未提交数据集或权重。

run_plan.identity及evaluation_lock.identity保留初始化运行身份；best模型须使用显式best_weights_state_sha256，不能把初始化状态哈希当best哈希。identity_semantics.json给出明确best评价身份。最终manifest排除自身与Git提交自引用，完整交付SHA由Git记录。

完整交付包括：REPORT/REVIEW/REPRODUCE、run_plan/evaluation_lock、manifest、59项验收、30轮选择记录与完整开发逐对历史、实际11250步日志、曲线JSON/CSV/PNG、best开发精度逐对与失败状态、开发一次诊断/误差pool/几何关联、资源逐次数据、checkpoint/storage身份、异常/恢复/更新审计。

**未完成项/边界**：按最新授权取消测试集评价，因此没有测试成绩或正式24对资源比较。训练、完整开发评价、一次开发诊断和module8资源均完成，无配方偏差；训练重诊断关闭导致没有逐步训练空间coverage。单次单种子固定配方不等于最优，开发验证用于检查点选择，不能作为独立泛化结论。训练结果与文档交付后停止，等待代码和实验审查，不新增训练或模块。
