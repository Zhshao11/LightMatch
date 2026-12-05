# LightMatch foundation v0 交付报告

## 交付身份

- 服务器：`/mnt/sda/zhushihao/LightMatch`，独立新目录，未覆盖其他工作区。
- GitHub：`https://github.com/Zhshao11/LightMatch`，分支`codex/lightmatch-foundation-v0`。远端初查为空；无强制推送或重写历史。
- 实际最终运行代码commit：`ab9059a726fa5c9867b331e49ad3e2234c437536`。
- 最终交付commit在聊天和交付后生成的`DELIVERY.json`记录；后续交付提交只增加文档/日志/hash记录，与运行版本无计算代码差异。文件不把自身commit递归写入自身提交。
- 计算源码树SHA256：`53abe2843e2f049a60a190f66d475977c45f0456b1344cb57e6db96df7006240`。
- 协议SHA256：`dca2457eb0fc0324eb6fc729dd6eb3286a59cf51523cc6c874c9dcd05131a259`。
- canonical配置SHA256：`427f105b457eed0ddae63965411a4889dac850cdaa56c9acff5ffc8ae990624e`，原始配置文件hash另见HASHES.json。
- 全部模型运行记录绑定代码、源码树、协议、配置、数据身份、权重state身份；最终运行git_dirty=true来自尚未提交的输出文件，不代表计算源码有未记录差异。本地计算树与服务器记录逐项hash核对一致。

## 已实现

独立双分辨率LightMatch主流程：双模态独立stem、共享trunk卷积但独立BN统计与affine；24/48/96通道、stride2/4/8；s2浅层cache；一层32D普通双向cross context；32D全局粗相关、dustbin拒配、稳定互选与预算64；候选后双线性窗口采样、局部CNN增强与target期望定位；原坐标source/target/confidence/valid/coarse_ids/status。推理无GT参数。

只vendoring ELoFTR的RepVGG文件，实际运行只用RepVGGBlock，文件字节保持原样。未调用完整ELoFTR forward、未复用全图fine FPN、未加载或下载学习权重。实际许可证/来源声明/文件hash见复用审计。默认未融合形态，总参数 **87,361（0.087361M）**。

训练链有在线数据流、双向多正/忽略带/dustbin监督、局部CE+SmoothL1、明确标识的训练专用辅助窗口、AdamW/常数scheduler、有效batch4累积、checkpoint/RNG/完整父游标、2轮future训练与SR5验证选模入口。默认仅安全预检，formal配置开关false。语义仅定义契约，默认关闭。

评价侧保留独立核心字节不变，adapter恢复并保留RANSAC前原生匹配；提供原生forward资源bundle和模块SR3/5、父组bootstrap摘要。没有真实八指标成绩表。

## 已测试

最终测试 **19项通过，失败0，错误0，跳过0**，耗时约0.799s（工程测试，非模型吞吐）。`tests.log`列出逐项结果。

|覆盖|证据|
|---|---|
|构建、保存加载、无教师依赖|test01|
|双侧不同尺寸、padding/部分/全无效|test02|
|resize/crop/pad/feature/original坐标往返|test03|
|平移、仿射方向、多正/ignore标签|test04|
|候选互选去重、并列排序、预算、dustbin、空候选|test05|
|边界窗口与窗口外真值不裁剪|test06|
|粗/细有效梯度和更新后各预期模块参数变化|test07|
|推理不接受/读取GT、外部标签改变不影响推理|test08|
|未选中位置不执行候选后CNN|test09|
|12点手算平移与独立核心adapter逐项一致、5px严格边界|test10|
|空匹配、点不足、几何退化及全分母|test11|
|val/test访问及超过4个训练pair在读图前拒绝|test12|
|协议/配置/checkpoint数据身份不符显式失败|test13|
|卷积共享与统计/BN affine独立|test14|
|原样复用RepVGG块eval融合回归|test15|
|语义契约shape/mask/identity校验|test16|
|在线seed复现及完整父置乱token|test17|
|全无效监督有限且零损失|test18|
|模块分母/bootstrap及资源forward接口|test19|

独立工具包`verify_implementation.py --resources`通过：严格3/5px边界、精确目标去重、宏/微平均区别、失败保留、固定probe、公共几何、18参数手算卷积4,718,592 FLOPs、自定义opaque补计/恢复、实际串行FPS公式。该工具使用演示合成图像，不读真实验证图像或历史10176对缓存。其toy FPS只验证公式，不能当LightMatch成绩。

最终合成64×64平移冒烟1次更新（另有1次无更新forward/backward预热）：loss=11.129095；backbone/context/coarse/fine梯度范数分别为 7.356376, 3.744972, 1.935773, 0.895393，均有限非零。变化的参数张量数分别{'backbone': 32, 'context': 18, 'coarse': 3, 'fine': 4}。最终权重state SHA256 `fe8170ac7b7cce1daebf86ec47c39764f8ebbf2802295e3f06be04758e2a2c6d`，只保留在服务器.local，不提交权重。

整个会话共 **5次合成optimizer.step**（初步2步+初步测试1步+最终测试1步+最终冒烟1步）；真实数据0次更新，未进行真实过拟合。见EXECUTION_LEDGER.json。无正式训练/后台作业。

真实冻结前向只访问4个不同module_train身份：osdataset/256/train/6694, osdataset/256/train/3510, osdataset/256/train/143, osdataset/256/train/4530。初步/最终各一遍，合计8次成对冻结调用；未增加其他训练pair。最终valid输出数[20, 19, 13, 17]，这些是随机初始化输出数量，不代表正确匹配/准确率。两遍均未反向、未创建优化器，最终模型参数与buffers state hash不变。val/test图像解码0。

## 工程资源诊断（仅合成CPU）

一对256×256随机图，batch1，FP32，Torch/OMP/MKL/OpenBLAS线程4，OpenCV1，CPU不独占。2次预热、3次无插桩整体前向，耗时ms：[44.265, 35.849, 25.796]。另一次插桩阶段耗时：

|阶段|ms（单次诊断，不是正式速度）|
|---|---:|
|feature_extraction|7.809|
|coarse_context|5.848|
|coarse_correlation_selection|9.540|
|window_sampling|1.183|
|local_enhancement|1.133|
|local_correlation_readout|1.362|

实际粗矩阵1024×1024；每侧cache1×24×128×128，middle1×48×64×64，coarse1×96×32×32；上下文1024×32；实际K=21，总窗口张量[42, 24, 9, 9]，局部logits21×81。预算上限64，不补GT推理候选。

约定已注册主要算术量 **0.88500392 GFLOPs**，1MAC=2FLOPs，仅合成接线诊断。excluded元素、归一化、softmax、双线性gather、索引/排序、搬运和OpenCV；没有opaque自定义CUDA核。observed packet列表含可分解wrapper，conv2d/linear/matmul的主要算术已在convolution/addmm/mm/bmm计数，不能按该列表重复补计。完整分解见diagnostic_cpu.json。

GPU检查时8张卡均有其他计算进程（gpu_inventory.txt/gpu_processes.txt），未占用其GPU、未中断别人任务。GPU阶段时间、训练步时间及峰值allocated/reserved **未测，值为null，不是0**。GPU正反向及跨设备数值一致性仍未验证。CPU最终合成训练步（预热后）约34.314ms；包含forward/loss/backward/step，是有限冒烟，不能宣称正式加速、FPS或与历史提升比例。

## 协议接入与限制

JSON、指标说明、指标Python核心、zip目录均先读取。protocols/SOURCES.json记录来源/复制时间/hash，eloftr_source_audit记录来源源码身份，HASHES.json绑定最终计算树。1500/176/316的canonical哈希、372/44/78父组及冻结evaluation_instances哈希完全符合JSON。pair_id、父组、模态文件hash跨角色无交叉，角色内文件hash重复为0。只有metadata审计，不证明地理scene独立。

原始光学/SAR只有名义配准，无官方逐点物理GT。Lc的6px多正/10px忽略带及细标签2px sigma/beta是本实现待审方案，不是原协议强制值；共同可见支持不等于真实可靠对应。未规定项目在extracted_fields.json单列。离散硬索引不可微；GT辅助仅在训练loss端，不能用于推理召回或测试选方案。

八指标文档与核心公式一致。模块JSON与八指标完整轨道的样本范围、资源清单和RMSE主报告口径不同：模块8对/1轮资源 vs 完整24对/3轮资源，模块median/P90 vs 八列均值。两者分开命名；保留原核心，不自行拼表。正式资源轨道与合并成绩结论暂停待review。本轮只验证接线。

## 静态实现、未完成与阻塞

- 静态实现：2轮正式训练、完整module_val选模、按父组CI、长程中断恢复；只做了合成checkpoint往返，尚未运行真实训练/验证。
- 未实现（按本轮范围排除）：真实教师、语义学生/蒸馏、动态分区、成员恢复、预算路由、救援分支；未构造真实语义标签。
- 被阻塞：GPU独占诊断；正式资源清单冲突未决；原始scene身份和物理逐点可靠性缺失；上游真实Git清洁状态无法核验（使用实际源码hash补足身份）。
- 待审：复用许可证适用范围、窄骨干容量、代理监督与候选阈值、source anchor固定和目标soft期望的定位限制、正式训练/验证运行授权。无训练效果/收敛/泛化声明。

最终推送状态及完整交付commit见DELIVERY.json与聊天。完成后停止，等待code review。
