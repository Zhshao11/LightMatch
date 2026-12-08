# 独立教师适配契约与实现边界

状态：**审查草案，真实执行关闭**。`class_mapping.json`中SAR五通道均未证实，接口必须拒绝真实语义映射。实际SAR/光学教师包装器、旧TensorFlow移植、完整权重加载均未在本轮实现/运行；本轮只提供无文件读取的后处理/状态核查契约及合成测试，避免为未知类别编造可运行适配器。

## 单幅输入隔离

适配器公开入口只能接收`image_uint8`、该图自身`image_valid_mask`、本模态教师ID/配置；不得接收另一模态图像、GT矩阵、匹配结果或对齐结果。每模态单独进程、依次执行。父进程可在像素I/O前审计first2清单，但不把成对几何信息传入教师。教师的输入图就是各自原生256图，本次拟议冒烟不做SAR几何增强。

不调用LightMatch，不改其灰度loader、模型、候选、损失或纠偏算法。原语义界面提取仍使用现有四邻域规则，接口只交付明确类别图、semantic_valid、image_valid、几何支持与原生输出身份。

## 两侧固定的输入路径

|项目|SAR候选|光学候选（路径B）|
|---|---|---|
|权重|已接收指定5输出HDF5，SHA固定|OpenMMLab FCN-HR18-small LoveDA指定任务权重，尚未下载|
|原生输入|单幅uint8灰度256×256；不读取另一侧|当前PNG确为单通道灰度256×256；不虚构RGB|
|3通道形状|按作者SAR图加载格式复制3通道，仍需确认显示域/极化|灰度显式复制3通道，只作数值兼容性候选|
|数值|float32 `x/127.5-1`|原uint8/0…255尺度，RGB mean=[123.675,116.28,103.53]、std=[58.395,57.12,57.375]；按官方色序处理，不重复除255|
|输入resize|无，256×256|固定官方test resize1024×1024，保持既定实验坐标256；承认灰度与尺度域风险|
|crop/pad/TTA|均无|均无；实现意外产生padding必须停，不能临时改变边界|
|原生→输入矩阵|I|半像素中心`[[4,0,1.5],[0,4,1.5],[0,0,1]]`|
|网络内部|候选factory `classes=5, OS=16,middle_repeat=16`，尚未严格证实与文件逐层匹配|固定官方commit配置，head7类；不自动加载任意骨干代替任务头|

SAR三个通道不是三种极化。光学归一化后通道值即便不同，也可能仅由RGB不同mean/std造成，不能当作颜色恢复。

## 输出恢复与映射顺序

### SAR

作者factory内部将head的5通道score按bilinear、`align_corners=True`恢复到输入尺寸，再softmax；本例输入就是实验256，**不再额外resize输出**。先保存完整5通道概率和native argmax ID，再按经证实的类别合同映射。当前类别合同未证实，真实执行闸门关闭，不靠删通道绕过。

这只是公开factory的拟用计算路径。严格加载需确认每个层名/shape、所有参数与BN变量，无随机遗漏；既有HDF5张量完整性不能替代该检查。不得采用忽略不匹配层的宽松加载。

### 光学

保留原`ori_shape=(256,256)`，遵循官方[BaseSegmentor.postprocess_result第153—197行](https://github.com/open-mmlab/mmsegmentation/blob/b040e147adfa027bbc071b624bedf0ae84dfc922/mmseg/models/segmentors/base.py#L153-L197)：去除已知padding/翻转（本计划均无），对**全部7通道logits**双线性恢复至原尺寸，再全通道argmax。该head[align_corners=False](https://github.com/open-mmlab/mmsegmentation/blob/b040e147adfa027bbc071b624bedf0ae84dfc922/configs/_base_/models/fcn_hr18.py#L55)。不能先argmax1024再随意双线性插值类别ID，也不能把官方已回映的输出再resize一次。

confidence定义为**恢复后logits的全通道softmax最大值**，是新增诊断，不用于筛选或视作校准置信度；它不改变官方argmax。若接入方只提供类别图，显式用最近邻映射并声明与官方logits路径的差异，不能混用同一结果身份。本拟议冒烟固定采用官方logits路径，不临时换为该替代路径。

### 共同输出合同

- `native_class_id[256,256]`：完整通道argmax结果，保留未知/不支持ID。
- `labels[256,256]`：统一类ID，未知/不支持/无效为-1。
- `semantic_valid[256,256]`：image_valid AND 几何采样支持 AND 胜出通道被映射为已知共同类。
- `confidence_raw_max[256,256]`：完整通道最大概率；未知胜出时仍保存其原置信度，但semantic_valid=false。
- `identity`：权重SHA、模型代码commit、预处理矩阵、完整通道表、样本单侧身份和配置哈希。

先对完整通道argmax，再映射；**禁止去掉unknown后在已知类中重新取最大或归一化**。不加置信度阈值（null），不把零灰度等同NoData，不用GT造可见掩码。unknown和不支持类别变无效是实验适配层政策，须与最终官方五类合同单独对照，不冒称官方已有此政策。

无效区域相邻边不作为地物界面；原`extract_interfaces(ignore=-1)`已排除。所有输出通道必须有明确共同ID或ignore，不能缺一行后跳过。

## 本轮隔离代码与验证

`adapter_contract.py`不构建教师、不读图、不导入Torch/TensorFlow，仅提供：

1. `gray_to_rgb_shape_only`：明确的uint8灰度复制，名称不暗示模态适配已解决。
2. `postprocess_native`：接收已按官方路径回映到实验坐标的logits/probabilities；类别未验证或有未覆盖通道即拒绝。映射来自合成fixture时也不能转写到真实class_mapping。
3. `snapshot_named_state`/`assert_state_unchanged`：对调用方提供的完整named state记录key/dtype/shape/张量字节SHA，逐项比较，变化立即失败；调用方仍必须证明其状态目录完整。

`test_adapter_contract.py`的11项测试只用合成数组与临时假PNG头：未认证类别阻塞、unknown胜出保持无效、通道覆盖/掩码、非有限拒绝、灰度复制、参数/BN/计数buffer变化探测、ignore不产生界面、最近邻坐标恢复、文件头只请求33字节，以及大数logits/损坏CRC/状态dtype-shape变化。**不是实际教师BN不变的验收，也不是实际教师已可加载的证明。**

## 零更新契约

真实教师后续必须按SMOKE_PLAN执行：Torch `.eval()`、全部参数`requires_grad_(False)`、inference/no_grad；完整state_dict及所有named_buffers前后逐项精确相同，包括BN running_mean/var/num_batches_tracked。

原SAR候选是Keras/TensorFlow，没有`.eval()`方法，必须实现等效推理模式：learning_phase=0、调用training=False、所有层trainable=False，不创建optimizer、不compile训练，不运行UPDATE_OPS、train_op或梯度。完整全局/局部模型变量、非训练变量和BN moving_mean/variance都需逐项快照。只改trainable=False但仍走training=True不能验收。

两框架均禁止TTA、自适应、伪标签更新、BN重估、EMA、在线统计改写或缓存入模型buffer。加载初始化完成后才立基线；每次前向后逐key/dtype/shape/bytes比较。实际教师权重/缓冲区检查本轮未执行，只有合成状态变化检测测试通过。
