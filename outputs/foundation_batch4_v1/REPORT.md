# LightMatch 真正batch4适配与工程验收

## 结论与版本

**实际batch4工程验收通过。55项唯一测试全部通过，无新增未解释回归失败；GPU实际B4 FP32 off/on各一次更新通过；本轮真实图像访问/更新均0。** 参数量仍87,361，网络层/特征维度/BN类型/候选规则/损失公式未改。

服务器 `/mnt/sda/zhushihao/LightMatch`，分支`codex/foundation-batch4-v1`。起点HEAD与指定预检提交`3d2a44311bffc8cdd505c11e4c0e84cf3504d829`一致，无后续计算差异；保留已有未跟踪GPU验收目录和baseline_identity.json。没有回退覆盖工作区。

实际执行commit **`c9da909faf850df504dae682c56f8f05f15c3709`**；CPU55项、GPU2步和结构/协议审核均绑定同一源码树 `c6f26b49b4d56362517dec7026dd48ecf46a7eac9b5d165d5140fb07b7f8be8c`。最终交付提交只增加报告/测试产物/忽略规则，完整SHA在聊天与ignored DELIVERY.json侧记，不冒充先前执行身份。

## 实现与批语义

每个模态骨干一次接收`[B,1,H,W]`，随后创建逐对特征视图，context和coarse仅在同一图像对内计算；候选top64预算、互选/dustbin/阈值/稳定并列规则分别执行。局部窗口从整批cache用显式batch_indices gather，不同样本相同本地ID不串图。变长窗口按pair列表保留，空候选行保留身份和offset边界，不影响其他pair预算。

B1不传sample_ids保留旧键与旧算术；B>1明确sample_ids、batch_index、candidate_offsets和candidate_batch_indices，可无歧义拆回各样本。native/auxiliary/fixed路径都按sample_id绑定。几何适配拒绝未拆分批匹配，避免跨图RANSAC。

训练入口新增train_actual_batches，实际一次批forward/一次backward/一次optimizer.step；不是四次model循环累积。drop_last在未满batch的尾部加载前处理，日志记录丢弃数。原legacy累积函数保留只供旧恢复回归，formal入口改调用true-batch函数；本轮原配置和正式执行开关没有改，未启动正式训练。

训练态骨干BN真实看到B张同模态图，统计跨B与空间；每个模态更新一次running stats，保留原独立光学/SAR BN及共享卷积。训练B4不要求等于四次训练B1，差异是预期统计行为。eval隔离使用固定running stats。

## 损失归约

完整定义、sum/count与测试见LOSS_REDUCTION_zh.md。原batch1粗项是双向有效行CE的sum/count，细native/aux各自是有效局部目标CE+SmoothL1的sum/count，再在同pair内按目标数合并，权重均1。原训练循环对每个归一化pair loss除以组长度，因此batch推广保留`L_batch=Σ_b L_b/B`，没有改成`Σ_b S_b/Σ_b N_b`。

没有添加窗口/样本padding，人工加的全无效窗口不计有效count、不稀释单对项。真实全空监督pair仍为0并占一个真实样本位，沿用旧目标；不擅自剔除困难样本或改除以非空pair数。批日志显式记录real_empty_supervision_pairs，不能把这种batch标为全部有效监督。

## CPU验收

原45项全部通过，新增10项（test_batch4.py），共55唯一用例，失败0、错误0、跳过0。只读预检与正式执行不重复累计用例数。完整CPU验收optimizer.step实际8次，原7次＋真实batch入口测试1次，均合成数据；无其他CPU更新。

|新增用例|覆盖与结果|
|---|---|
|test01|B1训练/eval分别动态加载适配前matcher与loss源码，相同权重/输入下输出、候选、loss、每参数梯度及状态严格相等|
|test02|B1/B2/B4骨干实际batch hook、eval对独立B1逐对比较，候选ID/顺序/数量/valid严格相同，top64逐对，offset正确|
|test03|batch置换后输出随ID置换；修改一对不影响其他对eval输出，严格相等|
|test04|同local ID读取不同raster，显式batch gather、零边界、不合法索引拒绝|
|test05|coarse/fine手算sum/count；全无效窗口不稀释有效项；真实空pair沿用原均值规则|
|test06|actualB4含一个全无效pair，off/on loss、每参数gradient/状态/RNG严格一致；四模块均有有限非零gradient；观测和辅助身份不混|
|test07|骨干BN hook见B4，一次批更新num_batches_tracked=1；四次B1为4，running mean预期不同，类型不变|
|test08|sample_ids长度/重复校验，聚合batch预测拒绝直接进入单对几何|
|test09|四个sample共享local固定窗口ID但按sample_id/batch_index隔离|
|test10|训练循环骨干只见两次B4（两模态），一次step；第五条尾部在load前drop，cursor更新正确|

预先声明连续量容差FP32 atol1e-5、rtol1e-4，离散候选/顺序/计数/valid必须精确。没有测试失败后放宽容差、修改阈值或换输入掩盖问题。B1适配前对照和同形状off/on使用严格torch.equal，不套上述容差。

## GPU FP32实际batch4原始结果

设备：4, GPU-cb2b0088-8405-6617-efa1-a749f688608a, NVIDIA GeForce RTX 5090, 580.178.04, 32607 MiB。先做eval B4与四次独立B1比较，本组候选数 **[0, 30, 26, 27]**，包括全无效空候选、部分支持、边界和变长窗口；候选ID/顺序/valid完全相等，源/目标/置信度最大绝对误差分别{'source_xy': 0.0, 'target_xy': 0.0, 'confidence': 0.0}（本次均0）。

两训练分支从完全相同初始state `0731e4faabc5bc07098a93a0af9aa10927dcf49e674743de0bdc810b5afcb17c`开始，真实输入`[4,1,256,256]`，未启用AMP、TF32。hook记录两分支每模态输入均B4：[[4, 1, 256, 256], [4, 1, 256, 256], [4, 1, 256, 256], [4, 1, 256, 256]]。观测关闭和开启各做一次backward/step，GPU本轮总2次更新，未追加其他GPU更新。

- 输出/候选批索引、loss、每参数梯度、BN buffers以及Python/NumPy/Torch/CUDA RNG检查全部通过严格比较。
- 两分支loss均10.32610226，只用于有限性/等价性，不作训练效果结论。
- 各预期模块均有有限非零梯度，且参数确实更新：

|模块|梯度L2范数（两分支相同）|改变的参数Tensor数|
|---|---:|---:|
|backbone|1.75605196|32|
|context|1.68214557|18|
|coarse|0.89371822|3|
|fine|0.67221766|4|

- 更新后所有参数、浮点buffer及AdamW状态均有限；两个模型和**完整非空optimizer state**严格相同。
- 最终state SHA256 `a528fc0e298226cf119365e1f8b7eaf1b819c0932e3549a174b294908d75df34`。该合成更新权重不保存为正式初始化，不复用为未来step0。
- 峰值allocated **526.64 MiB**，reserved **560.00 MiB**，设备可见内存32109 MiB。包含两模型、梯度/optimizer和验收快照，仅说明本组合成B4可容纳，不是正式训练/资源成绩。
- GPU运行前、各分支、每次step前、结束后检查所选UUID无其他compute进程；没有停止其他任务、抢占或后台轮询。进程退出释放CUDA上下文。

原始gpu_result.json/gpu.log保留全部检查、逐对loss detail、梯度和身份，不以文档摘要替代。

## 结构、协议和身份审核

structure_and_protocol_audit.json比较模块类型/层超参数、named_parameters shape、buffers shape/type签名，原/新完全一致；参数均87361，无新增层、学习参数或依赖。原BN为BatchNorm2d，未冻结或替换。context、coarse matcher/selection原文件未改；fine只增加采样batch参数传递，增强/相关/精定位未改。

粗/细loss默认返回与旧算术保留，仅增加原sum/count日志和明确batch均值dispatch；losses/sampling.py、losses/diagnostics.py、独立八指标核心、原配置和全部冻结协议/清单字节不变。历史已跟踪交付未覆盖；旧测试生成物由验收runner重定向到本目录。

仅核查元数据：module_train1500、module_val176、module_test316及父组372/44/78；角色哈希、父plan规则和严格SR@5选点身份保留，没有重新划分。真实图像访问0，真实backward/step0，验证/测试读取0，没有正式test预测。

## 已执行、未执行及风险

已执行：batch维度适配、B1回归、B2/B4 eval隔离、batch loss sum/count手算、CPU训练入口一次合成更新、GPU2次实际B4更新对照、结构/协议元数据审核。源码执行提交为c9da909faf850df504dae682c56f8f05f15c3709，后续文档提交不改计算链。

未执行：30epoch训练、小样本真实过拟合、开发验证选点、正式测试/八指标与8/24资源评测；本轮不因通过而自动进入上述任务。未实现此前新30epoch配方/LR计划或测试解封流程，此处只解除实际batch4能力阻塞。

风险/范围：批内每模态需统一尺寸，CPU/GPU连续量采用预声明容差；将来不同环境/内核若改变离散选择，必须报告而不能调阈值。本实现优先正确，context/变长候选/局部增强/监督仍逐对循环，有性能优化余地但未改变算法。真实空监督pair对BN及批均值的影响明确保留，需要未来正式训练按原规则监控，不能将空监督日志当正常有效监督。批训练长程恢复与真实数据表现本轮未验，旧B1累积恢复测试不能替代它们。

推送后停止，等待代码审查，不启动正式训练。
