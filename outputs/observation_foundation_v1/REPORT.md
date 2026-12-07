# LightMatch 基础架构观测接口 v1 报告

## 交付结论与身份

只读可关闭观测接口已实现；四组观测与实际主流程对应，未修改基座匹配、监督、配置或独立指标核心。**45项唯一测试通过，0失败/0错误；新增可学习参数0；本轮真实更新0。**

- 服务器：`/mnt/sda/zhushihao/LightMatch`。
- 分支：`codex/observation-foundation-v1`，目标仓库https://github.com/Zhshao11/LightMatch.git。
- 已审基座/初查HEAD：`1a23933712b10269740caf41085140526b216261`。开始时没有中间新提交、没有基座源码差异；已有untracked `outputs/gpu_acceptance_20261206/`保持原样，未悄悄提交。
- 历史GPU验收的源码树hash已从基座Git文件重新计算并核对一致：`b54c84fd29d22cbc0952fc75ded8f77332daf20c2f9c6341fdb673d90aa48d2d`。
- **最终计算执行commit：`3af77b0a2d71845b6dde669e21bb0ed935107e83`**；CPU45测试、最终GPU无更新复核、合成产物和原4对冻结前向均在此版本执行。
- 当前计算源码树SHA256：`5c4a82f2553faed358a21cceaa9e1779c350f2634888d0c6dab6c71dfed335d7`。运行记录git_dirty=true来自输出和任务文档，已核对计算文件与该提交一致。
- 最终交付提交只加入文档/产物，不伪装成早前运行身份；完整交付commit见最终回复与DELIVERY.json侧记。

## 已实现：接口与主流程

基座粗交互前实际是prepare后的32维descriptor（含原投影/位置），不是96维骨干图。CrossContext额外可选capture不重算；matcher默认无观测，开启时detach同次两侧前后descriptor。外部ObservationRequest按ranking/candidate/local/workload选择计算，detail须显式sample白名单和上限，normal无额外诊断矩阵、保存或CPU同步。

粗读出使用相同无新增学习参数的L2 cosine、稳定目标ID并列；块式相关只处理固定可匹配集合，前后分母一致，多正取最佳rank，无正/unknown/unmatchable分别记录。它不是原生coarse分数，也不送回候选选择。原粗路径仍双向dustbin概率→互选/胜过dustbin→固定阈值→稳定预算64，未调整。

native候选覆盖与条件窗内率分开。实际支持以当前9×9/s2网格和local_allowed检查目标所需非零双线性角点，孔洞/边界/窗外均有测试；不只用外接矩形。该严格诊断与现有fine loss分母明确分开，**没有改变fine loss矩形/高斯/阈值**。4×4统计分别表示有可匹配源、原生候选源、有效覆盖源。

局部路径复用现有readout及既有置信度/近均匀/双峰诊断，报告有效/无效输出、可靠名义覆盖、监督数、失败和原目标像素误差。ErrorPool独立保存实际有限误差，以正确计算总体median/P90；零有效样本为null。已有training_loss detail可直接抽取原生/辅助loss和分母，推理没算loss时显式null，不重复执行辅助采样。

FrozenWindows外部清单绑定sample、window/source IDs、源坐标/目标中心、stride/窗口/support与hash，复用原fine.forward、只读eval，明细有界且不保留模型图。native/auxiliary/fixed分别标识，不混算。

最终几何通过未改核心关联sample和逐对结果；求解成功、SR成功、求解失败和参考不可定义分开。图像有效掩码只进模型，评价支持只进公共过滤/探针。两者不会因观测混接。

## 已测试

旧31个用例全部保留，新观测14个唯一用例，共45。最终CPU套件有7次合成更新（旧梯度1、旧恢复4、新开关对照2），逐步step归属保存在tests.json，不把重复开发执行次数累计成测试数。

|验收项|结果/证据|
|---|---|
|已审源码直接回归|test14：关闭时返回键、输出、参数/buffer严格一致；参数量仍87361|
|开关、同次捕获、RNG与BN|test01/02：候选ID/顺序/坐标/分数严格相等，捕获无grad_fn，骨干每侧只调用1次|
|CPU训练隔离|test03：同状态loss、每参数梯度、更新后参数/buffer和完整AdamW state严格一致，RNG不变|
|排名手算|test04：多正/唯一正、并列ID、小于5目标、unknown/unmatchable/可见无正；分母与rank正确|
|采样覆盖|test05/06/07：孔洞、边界、重复源、无候选、窗外、支持无效及容易窗口反例|
|局部与汇总|test08/10：零有效null、非有限预测计数、Frame像素恢复、不同分母总计、真实pooled quantile|
|固定窗口|test09：同清单重放一致、空清单、有界截断、状态不变；manifest见fixed_windows.json|
|标签隔离与按需|test11/12：标签只影响诊断，forward拒绝reference/evaluation支持；只选workload不存粗特征|
|独立几何|test13＋原回归：12点平移手算NCM12/误差近0，空/不足/无效参考不删除记录|
|原能力边界|原均匀/双峰错误中间点反例、源固定目标精化、全无效/失败及原恢复测试仍通过|

## GPU工程验收（分两次证据，不扩大更新预算）

初步版本在GPU0做256×256 off/on，各1次optimizer.step，总2次。正常输出完全相等，loss/四模块梯度范数相等，更新后参数与buffer state hash相同；原始记录preliminary_gpu_update_parity.json/log保留。初步未保存GPU更新后optimizer完整state，不夸大此项。其后收紧了观测网格、scalar和统计边界，没有改变匹配/训练运算。

最终版本在GPU4（UUID `GPU-cb2b0088-8405-6617-efa1-a749f688608a`）追加**0次更新**的严格复核：输出、loss、每一个参数的梯度、参数与buffer、CPU/Python/NumPy/CUDA RNG全部相等；四模块梯度有限且非零。峰值allocated **193.93 MiB**、reserved **246.00 MiB**。未放宽容差。final optimizer_state_equal针对空optimizer state；完整已更新AdamW state的严格比较由CPU test03完成。

本轮GPU合成optimizer.step总计2，没有因复核额外更新。两次均FP32/无autocast/TF32关闭/256×256，入场、各分支和结束时检查所用UUID无其他compute进程，不中断他人任务。内存包含两个模型/验证快照及诊断，不是正式模型速度或显存成绩，不运行8/24资源。

## 原4对真实冻结接线

从基座commit中的frozen_forward.json核对并与当前完整父流比对：6694/token1、3510/token11、143/token20、4530/token23。只解码这4对一次（8张图），各执行off/on一次，共8个model.eval/no_grad前向。四对候选ID/顺序、双侧坐标、分数和valid均严格一致；参数/buffers哈希不变。没有新增训练pair、验证或测试图像，没有真实反向、optimizer或更新。

逐对诊断、真实误差池和summary只验证接口接线，全部random initialization、名义几何，**不作为方法成绩、有效性或泛化证据，不用于选择阈值、预算或模块**。real_four_run.json保留原历史清单hash和图像SHA身份，输入使用原协议预处理，无额外修改。

## 产物与观察解释

synthetic_observations.jsonl有正常平移与全无效两条记录，synthetic_summary.json按总分子分母汇总并从误差池重算量化统计；bounded_detail_example.json上限4，fixed例子3窗口只导出2条且truncated=true。合成结果只用于检验公式/空值/串联，不据随机排名变化宣称粗交互贡献。

正常合成案例演示固定源覆盖52/64、条件有效窗52/52；这是两个不同分母，不能互称召回率。全无效例子保留0候选和几何失败记录，不删样本。手算反例在测试中覆盖了仅保留1个容易窗口时条件率升高、固定覆盖下降。整体median/P90来自实际52个误差，而不是逐对分位数平均。

## 不变项与限制

冻结JSON/清单、八指标核心、骨干、粗选择、fine、监督损失/阈值、LR、训练辅助采样均与基座字节一致（manifest列hash）。新增可学习参数0、新依赖0。旧已跟踪历史交付与GPU验收原件未覆盖；此前未跟踪GPU目录与baseline_identity.json也不自动纳入Git。

可靠性目前只有名义仿射支持，不能称物理真值召回；缺少外部known标签时不推断物理可靠性。固定窗口只验证合成复用，不做不同局部模块比较。保留源固定、目标精化与粗拒配＋局部支持检查，没有语义/槽位/动态预算/救援模块，没有真实训练/过拟合/参数搜索。额外诊断成本与原生工作量分列，不报告正式资源提升。

报告中的最终执行版本为3af77b0a2d71845b6dde669e21bb0ed935107e83；最后交付提交只添加本报告等产物。完成同步与推送后停止，等待代码审查。
