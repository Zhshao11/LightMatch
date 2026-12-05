# LightMatch 真实训练前修复与验收报告

## 本轮结论

已修复辅助采样空间偏置，并将参考支持移出网络输入。保持原架构、粗候选预算64、辅助预算16及6/10px、sigma2px、beta2px数值不变。当前准确能力描述为“粗阶段拒配＋局部支持有效性检查”，源固定、目标连续精化；没有新增局部拒配头或双侧精化。

服务器 `/mnt/sda/zhushihao/LightMatch`；GitHub分支 `codex/lightmatch-foundation-v0`。本轮计算代码最终commit `8f5e6e6a2d51525ccf89d6a40ff200be10050616`；完整训练/恢复套件运行commit `f710770ffea478fc7893f08fe39e08fb9d3648d7`。其后计算修改只涉及资源adapter和新增资源掩码测试，训练/监督/模型/配置文件没有改变，对受影响接口单独回归通过。后续文档/证据提交不改变计算代码；完整交付commit在最终回复和未提交DELIVERY.json中记录，避免自引用commit哈希。

当前计算源码树SHA256 `b54c84fd29d22cbc0952fc75ded8f77332daf20c2f9c6341fdb673d90aa48d2d`；canonical配置SHA256 `2109efce845b8949f7eeee05066b17e01eee53ec04c1b6778801461570162885`；原协议SHA256 `dca2457eb0fc0324eb6fc729dd6eb3286a59cf51523cc6c874c9dcd05131a259`。原JSON、独立八指标核心、vendored RepVGG字节未改；HASHES.json列出当前计算文件与运行身份。

## 一、辅助窗口采样

按4×4源图空间格分层，在有正边的**唯一源位置**中无放回取样；每个源位置最多1个窗口，再从其合法正目标均匀选择1个。每轮随机打乱非空格顺序，稀疏格耗尽后跳过，合法源不足16时返回更少窗口，不重复补满。

局部numpy.default_rng使用SHA256(seed/pair_id/完整父流presentation_token/LightMatch-aux-v1)的前8字节little。既不消耗全局Python/NumPy/Torch RNG，也不依赖过滤后rank；同身份可重放，token变化可改变采样。推理ids、排序、预算和GT禁入forward均保持不变。分层采样优先空间均衡，不声称是全体正边等概率采样。

下表是固定合成几何的采样对照，仅比较标签/空间，不评价模型效果：

|合成几何|旧唯一源数/16|旧重复源比例|旧占据空间格/16|新唯一源数/16|新重复源比例|新占据空间格/16|
|---|---:|---:|---:|---:|---:|---:|
|identity|16|0.00%|2|16|0.00%|16|
|half_coarse_translation|9|43.75%|2|16|0.00%|16|
|known_affine|9|43.75%|2|16|0.00%|16|

训练日志新增native_path/auxiliary_path两套独立统计：窗口数量、有效监督数及比例、各自loss、唯一源位置、重复源比例、占据4×4格及覆盖率、xy范围。辅助还报相对于有正边格的覆盖；原生报目标窗内/窗外分组的local_score和最终confidence原始分布。总细损失仍按实际有效目标数合并，不能据总细损失下降推断原生路径改善。

## 二、reference_support核查与接口修复

已直接读取核心函数体：cv2.warpAffine对全1图应用A_forward、线性插值、常数0，再以>0.999阈值得到SAR_aug边界支持；源支持全true。它不是另算的跨图交集，但确实依赖生成矩阵。旧9344e7a调用链确实让该支持进入输入乘掩码、粗交互和局部读出；“推理不接收矩阵”不足以说明没有参考支持辅助。因此旧记录只能标为当时的参考支持辅助条件，不能当当前默认部署输入条件。

JSON明确规定支持的生成、监督/公共过滤及探针有效性，未明确批准将矩阵生成支持作为通用网络推理先验。本轮采用清晰的默认策略：

|字段|来源与用途|进入模型？|
|---|---|---|
|image_valid_mask0/1|当前未额外裁剪/填充的256输入栅格，全true；未来仅接外部可知采集/预处理有效性|是|
|supervision_support_mask0/1|reference_support独立副本，限定名义几何监督及细标签有效支持|否，仅loss读取|
|evaluation_support_mask0/1|reference_support另一个独立副本，保持指定指标的公共过滤/探针支持|否，仅独立评价/公共后端读取|

不按黑色像素猜NoData，不由参考矩阵生成image_valid。forward已移除含混mask0/1关键字；prediction_inputs为显式allowlist，只有image0/1与image_valid_mask0/1。修改外部reference、监督支持或评价支持而保持图像和image_valid不变时，准备输入与预测结果逐项相同；把监督/评价mask直接传forward会TypeError。

**网络输入无参考支持不等于整个评价协议不使用参考支持。** 原核心公共过滤仍在RANSAC前使用evaluation_support，这是指定共同评价条件，不能改核心来获取更好结果，也不能声称是无先验通用部署。未来所有对照须统一网络输入掩码条件与公共过滤条件，历史模型若在网络中使用参考支持，不直接与当前设置混排。

资源适配额外补强：ResourcePair显式分开图像有效与评价支持，只有兼容未改核心公共过滤API的mask0/1属性映射evaluation_support；prepare_image_pair只读取image_valid字段。模块8实例bundle校验有序身份、保存实例manifest哈希、图像有效全栅格和与冻结A_forward一致的评价支持，避免准确率与计时公共过滤不一致。旧含混InferencePair不能直接作为模块8正式bundle输入。新增测试用合成uint8数组及真实元数据身份检查契约，没有读取8实例影像。

## 三、标签几何与细路径诊断

审计只用identity、(4,4)平移、固定已知affine三组256合成输入，没有阈值搜索或真实训练。按每个源位置保存positive_targets_per_source，并记录直方图、ignore边比例、dustbin行比例、共同可见却没有正目标的忽略行、正标签空间覆盖及细监督比例。

|几何|正目标数直方图（个数:源数）|ignore边比例|dustbin行比例|共同可见无正目标行|正标签覆盖格/16|
|---|---|---:|---:|---:|---:|
|identity|{'1': 1024}|0.3784%|0.0000%|0|16|
|half_coarse_translation|{'1': 4, '2': 120, '4': 900}|0.0000%|0.0000%|0|16|
|known_affine|{'0': 95, '1': 290, '2': 608, '3': 25, '4': 6}|0.3163%|8.3008%|10|16|

ignore分母是有效源×有效目标的边数，dustbin分母是有效源位置数；不混淆边/行比例。距离单位为各方向输入目标像素；当前真实协议无额外resize，等于原256目标像素。6px正半径、10px忽略半径、细Gaussian sigma2px和SmoothL1 beta2px保持原取值并记入配置，是固定待验证代理超参数，**不因本审计自动成为物理真值或最优参数**。

|几何|原生窗口数|目标在窗内|原生有效细监督|辅助窗口数|辅助有效细监督|原生Lf|辅助Lf|
|---|---:|---:|---:|---:|---:|---:|---:|
|identity|64|64|64|16|16|4.86316|4.49606|
|half_coarse_translation|22|16|16|16|16|6.58518|7.38664|
|known_affine|27|11|1|16|16|6.97605|5.78059|

上述是随机初始化模型在合成任务中的诊断。特别是known_affine原生27窗仅1个有效监督，而辅助16窗均有效，直接说明两条训练分布需要分开记录；本轮不能宣称原生路径已经改善或局部标签充分覆盖。窗内只表示坐标落在局部范围，尚需源/目标监督支持才能计有效；逐窗source_supported/target_supported也保留。

固定粗标签在三例中均覆盖全部16格，没有全空或只训练顶部的结构性退化；这不证明真实跨模态监督正确、所有变换分布正常或训练会收敛。实际可靠性仍标“名义几何监督”，本轮不搜索/调整阈值。

局部诊断已补目标窗内/窗外置信度分布、归一化熵≥0.95的近均匀标记、排除近均匀后相隔≥4输入px且高度至少为主峰80%的两个局部峰标记。它们只用于诊断，不参与拒配、候选排序或调阈值。均匀概率与两个分离峰的可手算反例，期望均落(16,16)，名义目标为(8,16)，误差8px但valid仍true；双峰local_score可达0.5。因此文档已明确没有完整粗细两级拒配。窗外窗口的细坐标监督继续忽略，不强行裁边，也未训练局部无匹配判定。

输出为源固定s8中心、目标连续修正的非对称对应。正反交换可能得到不同结果，且需要正确的模态入口；以后不能把这部分差异全部归因于粗特征或语义。本轮不改为双侧精化。

## 四、合成中断恢复验收

完整LightMatch使用与正式训练同一个train_presentations累积循环；合成effective_batch=2（生产参考仍4），在完整8044父置乱中过滤4个合成身份。逐次图像生成实际消耗Python/NumPy/Torch全局RNG，仿射来自确定性在线协议，辅助采样绑定父token，因而不只是空状态save/load。

比较连续2次更新与“更新1次→保存→重建对象→恢复→更新1次”：

- 模型所有参数及buffers逐Tensor bitwise相等。
- 优化器全部state/param_groups与scheduler状态逐项相等。
- 完整父游标、呈现数、累积数、更新数相等。
- 样本顺序、token、增强矩阵、图像digest、辅助索引及逐步loss/诊断相等。
- Python/NumPy/Torch RNG状态相等，加载后共享trunk Parameter对象仍共享。
- accumulation非0或有pending梯度时禁止保存，非边界状态禁止恢复。

checkpoint新增同目录临时文件原子替换，防止写到一半覆盖有效文件。只保存模型实际使用的CUDA设备RNG；CPU checkpoint不调用CUDA RNG getter，不给其他占用GPU初始化上下文。该项有mock断言。

恢复结果的最终模型state SHA256：`ac095d246ca1f93fc56780283a5b6ad3c1d343eefdff7b26b3a6092bed8c9659`。这是同软件环境CPU合成恢复证据，不是跨设备、跨版本、GPU或两轮真实训练的等价性证明。

## 五、8实例资源轨道与GPU

本阶段确认使用module_train_partition_quick8_v3；24对留之后完整对比轨道，不混表。已核对原JSON原始用途为“module_val内固定8对，均来自官方train”，实例按保存矩阵构造，顺序为：

- `osdataset/256/train/6857`
- `osdataset/256/train/5581`
- `osdataset/256/train/3201`
- `osdataset/256/train/5941`
- `osdataset/256/train/4833`
- `osdataset/256/train/2909`
- `osdataset/256/train/1109`
- `osdataset/256/train/857`

保存实例manifest SHA256 `6a285439c7b86e615fd31b801f2f0f5a3f616ed493cb983220498b8e8f4c2a4f`。每对1次预热、E2E与驻留network交替各3次，1轮，两类各24次测量。原JSON enabled=false未改，本轮仅元数据审计，没有加载这些验证图像、执行真实资源测量或提供正式FPS/GFLOPs成绩。原工具包24对CLI不等于模块8对交替计时驱动，后者本轮未实施/执行。

GPU合成检查独立于资源轨道开放，已实际尝试；当前状态`blocked_no_exclusive_gpu`。8张卡均有其他计算进程，脚本在构建模型/导入Torch前退出，0次CUDA分配、0次更新。没有中断他人任务；GPU正反向仍未验证。脚本在有空闲GPU时可执行一次合成forward/backward，仍不创建优化器或step。

## 六、测试、身份与执行边界

- 完整套件29项通过，失败0/错误0（commit f710770ffea478fc7893f08fe39e08fb9d3648d7）。
- 资源补强新增2项测试＋2项相关回归，共4次通过，0更新（commit 8f5e6e6a2d51525ccf89d6a40ff200be10050616）；当前共有31项唯一测试覆盖。
- 本轮实际合成optimizer.step共5次：原分支梯度更新1次、连续恢复对照4次。run_tests的计数器记录每次所属test并在超过5前拒绝更新。前期27项只读预检0次，资源回归0次、几何审计0次、GPU尝试0次。
- 本轮真实影像解码0，真实反向/更新0，module_val/module_test影像解码0；没有正式训练、真实过拟合、超参搜索或后台任务。初始foundation轮的5次合成更新属上轮历史，账本分开保存。
- 两轮真实训练、验证选模、真实长程恢复、真实/完整8实例测速仍未运行；局部拒配、双侧精化按要求未加入。许可证按本轮意见暂不处理，不列作新增阻塞。

当前formal开关仍false，完成本轮工程审查后停止。没有把“可以开展小规模训练”的建议解释为本轮启动真实训练授权。

## 复现

```bash
cd /mnt/sda/zhushihao/LightMatch
PY=/home/zzvr/miniconda3/envs/compared/bin/python
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
$PY scripts/run_tests.py                  # 31项；总5次合成更新，勿叠加额外smoke
$PY scripts/audit_pretraining.py          # 3组合成几何+8实例metadata，0更新
$PY scripts/gpu_review_smoke.py           # 只用空闲卡，forward/backward但0更新
$PY scripts/train.py                     # 默认安全预检，不是真实训练
```

详见docs/PRETRAIN_REVIEW_zh.md和docs/REPRODUCE_zh.md。新API/采样/配置身份变化后旧checkpoint会拒绝恢复，不自动迁移。后续如需要真实小规模训练，应另行确定执行预算；本轮已经停止。
