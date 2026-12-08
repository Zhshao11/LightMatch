# ProtoTrim训练前正确性审计：设计与实际实现

范围：只读代码及元数据、必要最小修复、合成测试和CPU合成计时。不读任何真实图像、不访问开发验证或测试图像、不正式训练。原始服务器HEAD为c68a301、dirty实现完整保存为d787a0f；新运行在独立worktree，原工作区及历史产物未覆盖。

## 六个优先问题

|问题|实际实现与结论|证据/最小处理|
|---|---|---|
|1. 原型softmax沿哪维，分配与聚合是否混用？|输入logits[B,Kp,N']，softmax(dim=1)，每个有效token跨Kp分配和为1。A用于token分配/广播；聚合另用A/sum_token(A)，得到每原型的特征加权均值。两个归一化没有混用，也不是原型query对token直接softmax的另一算法。|proto_trim.py router forward；测试01验证列和、invalid零、手算聚合。保留现有定义，明确归一化公式。|
|2. 负载损失能区分退化分配吗？|只取每侧有效token的原型边际频率，KL(marginal||uniform)加原型正交。能区分单原型独占与均衡使用；不能区分每token都相同的均匀分配与均匀的一对一/one-hot覆盖。批处理外层逐对调用，再均值，所以实际为per-pair而非全batch频率。|测试02：均衡one-hot=0、全token均匀=0、单原型独占≈1.38625（K4）。只把float负舍入clamp为0并修正文档；不擅自加入逐token熵损失或新模块。不能再宣称“彻底防坍缩”；正交只约束P，不能自动保证经Wq投影后的query仍正交。|
|3. 背景代表是否进入最终匹配和细化？|是。keep与bg拼接后全体进入router→GlobalMatcher；anchor_mask仅记录身份，没有限制候选只能选锚点。bg被选中后按质心在原1/2结构图裁窗口，LocalRefiner源固定/目标期望。|测试04强制一个合法bg代表成为候选，证明实际进入细化并使用其连续质心。它不是仅用于上下文的隐藏摘要。|
|4. 压缩坐标、有效掩码与GT如何对接？|keep保留stride8原网格坐标；bg为剩余有效token的权重质心。matcher替换coarse_xy/coarse_valid后，以相同坐标做GT投影及6/10px监督，再传fine.sample(stride2)。预测只接收image-valid支持；监督支持独立，仅loss可见。|修复bg质心可能落入支持孔洞：压缩后用image mask核验质心，不用GT支持筛候选。修复新增matchability/distill源/目标监督支持遗漏。测试03/05/08覆盖孔洞、连续坐标和全空。|
|5. 分数门控经过归一化还有效吗？|纯x乘正标量后立即cosine归一化会抵消，不能把该形式当梯度保证。当前完整路径还有带bias投影、非线性原型路由、加权背景特征/质心，因此实际粗损失到预测头并未完全断开。|测试06的双精度纯标量控制梯度<1e-12；完整v1仅粗损失反传预测头L1≈0.400015，未加入BCE/正则/蒸馏。额外切断背景特征/坐标梯度后，保留token门控梯度L1≈0.049858仍非零。保留门控，不靠一个非零总loss梯度宣称该乘法本身有贡献，也不据fixture推断真实训练充分。|
|6. 哪些张量仍二次规模？|GlobalMatcher logits/valid/row/col/conf及粗监督cdist均O(N'0*N'1)，并未去掉softmax；matchability监督的未压缩full-grid cdist是O(N0*N1)，正反各一次；蒸馏关系O(M²)，M≤128，学生双线性查找线性于栅格；原型cross-attn O(Kp²)，assignment O(N'Kp)。外置DINO训练教师的自注意力另有O(T²)，不计入推理模型。|256：N1024、N'320，匹配矩阵102400元素；512：N4096、N'1280，1638400元素。未压缩matchability cdist分别1048576/16777216元素。v0 CrossContext还另有原分辨率N0×N1的score/prob，v1原型上下文没有这项全图cross-attention。只路由可称O(N'Kp)，整网不能称线性。|

其中bg weights为`(1-m+.05)*remaining_valid`，没有额外特征相似度/同质性判定；“同质背景”是未验证假设，不能据模块名当作成立。bg坐标是特征摘要的代理位置，不保证区域几何可由质心点准确代表。

## 已做的最小修复

1. DINO按显式resize_hw创建timm模型，按目标patch网格插值pos_embed；支持默认252和合法非方形252×280。限定唯一可省略的官方非推理mask_token并验shape，之后strict=True，不再忽略load结果。
2. 输入坐标→teacher patch坐标统一半像素resize和patch14中心：`(xy+.5)*[tw/W,th/H]-.5`；patch中心包围域外采用明确的边界复制。修复原端点对齐偏移。
3. 学生目标语义在相同投影连续坐标上做stride8双线性采样，替代nearest-grid量化；过滤无效插值stencil，并在关系矩阵两轴使用相同eligible集合。共享骨干会受到蒸馏梯度，所保证的是结构切片没有直接蒸馏目标，不是完全梯度隔离。
4. 配置启用且distill_weight>0时缺teacher/images直接报错；显式关闭时不调用teacher，不再把缺教师伪装成正常0蒸馏。
5. TopK改稳定降序argsort后取固定K，平分时按原网格ID升序，去掉FP32不足以严格分辨索引的epsilon。预算、候选规则、窗口和路由层数不变。
6. bg质心核验image support、监督两侧支持核验；原损失权重和负载定义保留，仅数值负舍入clamp0。

未新增网络层、原型数、路由层、语义模块或增强。GlobalMatcher/LocalRefiner/原v0模型结构和协议未改；本轮fixed源before-after哈希回归证明v0合成64状态、候选/坐标/置信度、coarse logits、loss和所有梯度逐项相同。不是对所有输入数值等价的数学证明。

## 实现边界及命名

|设计材料|当前被审计版本|
|---|---|
|光学RGB、D128、sem64/struct64|两侧灰度，D64、sem32/struct32，保持现有基座边界|
|MambaVision线性复杂度|自定义MambaVision-style门控行列递推，Hillis–Steele工作O(N(log H+log W))，并非正式MambaVision等价实现|
|旋转/尺度不变性|原型路由不含显式XY，但前CNN/轴扫描/4×4背景分块不保证图像旋转尺度不变|
|1/4、1/2两阶段细化|仍用原LocalRefiner，1/2结构特征、源固定、9×9目标softmax期望；未增加新精化模块|
|推理跳过归一化|仍用原行/列softmax+dustbin+MNN，不改候选定义以避免混入消融变化|
|共视门控|learned gate加原型有效质量检查；不是已监督或已验证的语义共视判定|
|地物语义原型|32个潜在原型没有地物类别合同；DINO关系蒸馏不是像素地物分割监督|

## 测试与阶段结论

18项定向合成测试（原5+新13）在CPU通过，optimizer尝试0、图像文件读取尝试0。包含实际本地DINO权重严格加载及两个尺寸合成特征前向、teacher state/RNG不变、连续坐标、coarse-only评分头梯度、原型退化反例、B1/B2/B4隔离、全无效支持、bg进入细化及扫描与串行递推等价。单独v0回归也通过。

这是允许开展小规模真实研究验证所需的**CPU源码/接线正确性证据**，不证明教师在SAR的关系可靠、背景代表定位准确、原型不退化或精度改善。GPU全被占用，本轮不启动GPU上下文；GPU FP32合成反向与训练显存验收尚未完成。正式或小规模真实训练均未执行，也没有因审计通过而获得自动授权。最终是否可立即开训须连同资源关口及独立预算一起审查。
