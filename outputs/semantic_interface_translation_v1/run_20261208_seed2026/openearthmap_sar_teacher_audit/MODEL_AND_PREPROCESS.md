# 模型构建、依赖和预处理

证据等级严格区分：**仓库表格已关联到具体Drive ID**；**以下可执行代码是公开SAR伪标签基线**；**两个Mix5检查点内部结构均未核验**。本轮没有构造或执行教师。

## 模型与加载合同

|字段|公开SAR基线已核实|SAR Mix5具体权重|光学Mix5具体权重|
|---|---|---|---|
|入口|[train.py93—101](https://github.com/cliffbb/OpenEarthMap-SAR/blob/e1c99716e4d53f12795e978a9c4407d37053ec3a/src/Semantic_Segemtation/train.py#L93-L101)、[test.py105—115](https://github.com/cliffbb/OpenEarthMap-SAR/blob/e1c99716e4d53f12795e978a9c4407d37053ec3a/src/Semantic_Segemtation/test.py#L105-L115)|表格同架构；缺对应运行配置|表格同架构；分割目录无RGB入口|
|框架|`segmentation_models_pytorch.Unet`，不是source/unet.py自定义类|版本/参数需核验|版本/参数需核验|
|encoder_name|`efficientnet-b4`|表格支持B4，state_dict未查|表格支持B4，state_dict未查|
|encoder_weights|`imagenet`（构建时）|`UNKNOWN`：不能反推实际训练初始化|`UNKNOWN`|
|in_channels|1，读取SAR首波段|代码支持1；具体文件未查|`UNKNOWN`，3是RGB候选假设，不能据“SAR-only”或“RGB”标题替代合同|
|classes|`len([1,…,8])+1 = 9`|代码支持9；具体文件未查|`UNKNOWN`，8/9及顺序未关联到该文件|
|activation|None，输出logits|待核验|待核验|
|decoder_attention_type|`scse`|待核验|待核验|
|其它隐式默认值|依赖版本决定，原版本未固定|待补|待补|
|存储/加载|[train.py76—78](https://github.com/cliffbb/OpenEarthMap-SAR/blob/e1c99716e4d53f12795e978a9c4407d37053ec3a/src/Semantic_Segemtation/train.py#L76-L78)保存`model.state_dict()`；test.py115直接`load_state_dict(torch.load(...))`，默认严格|实际顶层、DataParallel前缀、张量结构 `UNKNOWN`|同左|

公开train.py115—120可使用DataParallel，故保存dict可能含`module.`前缀；不是已经发现候选文件具有该前缀。未来只可记录后按统一前缀作一一键规范化，并对完整模型strict=True，禁止任意丢键、strict=False、随机分割头或替换首层。

## 依赖版本与尺寸

[requirements.txt](https://github.com/cliffbb/OpenEarthMap-SAR/blob/e1c99716e4d53f12795e978a9c4407d37053ec3a/src/Semantic_Segemtation/requirements.txt#L1-L12)固定torch1.10.2+cu113、torchvision0.11.3+cu113、numpy1.23.4、opencv4.6.0.66、tqdm4.64.1、matplotlib3.6.1、PyYAML5.4.1；SMP没有版本号。代码另import rasterio、albumentations但该列表未列出版本；README称实验Python3.8+，根徽章3.9+不构成确切环境锁。

为理解隐式参数，仅只读检查历史SMP v0.2.1对应固定提交 `a288d337821716ad67125127b5dd96a1cd833391` 的[unet/model.py50—96](https://github.com/qubvel-org/segmentation_models.pytorch/blob/a288d337821716ad67125127b5dd96a1cd833391/segmentation_models_pytorch/unet/model.py#L50-L96)：encoder_depth=5、decoder_channels=(256,128,64,32,16)、decoder_use_batchnorm=True、aux_params=None，head为3×3卷积。**这只是带版本的参考实现，不是已确认原训练使用v0.2.1，也不是已经批准的复现环境。** 当前最新版行为没有被拿来替代。

公开脚本训练crop512、验证resize1024，推理按高度取下一个2的幂并转为同边长正方形，不是固定512输入。256×256与depth5候选的32倍数尺寸相容；没有实跑验证，更不能断言其他尺寸任意可用。严格加载前应固定实际SMP版本及所有构建默认参数；当前不能生成声称原始可复现的完整环境lock。

## SAR：按代码顺序追踪

公开路径来自[dataset.py13—15](https://github.com/cliffbb/OpenEarthMap-SAR/blob/e1c99716e4d53f12795e978a9c4407d37053ec3a/src/Semantic_Segemtation/source/dataset.py#L13-L15)、[test.py61—86](https://github.com/cliffbb/OpenEarthMap-SAR/blob/e1c99716e4d53f12795e978a9c4407d37053ec3a/src/Semantic_Segemtation/test.py#L61-L86)：

`rasterio打开tif → read(1) → astype(uint8) → 不复制通道 → 没有额外log/功率转换 → 没有截断/拉伸 → cv2.resize至2^ceil(log2(h))正方形（默认线性） → 四种翻转 → torchvision0.11.3 TF.to_tensor(uint8)转CHW并/255 → float → 模型 → softmax → 逆翻转概率均值 → 全通道argmax → 最近邻恢复原尺寸 → 原ID存PNG`。

不存在ImageNet均值/标准差标准化、逐图minmax、直方图均衡或额外dB转换。`astype(uint8)`是数值转换，不是把任意物理幅度正确标定为显示强度。四翻转是固定预测集成，不是在线参数适配；本轮也未运行它。

训练路径[dataset.py47—55](https://github.com/cliffbb/OpenEarthMap-SAR/blob/e1c99716e4d53f12795e978a9c4407d37053ec3a/src/Semantic_Segemtation/source/dataset.py#L47-L55)、[transforms.py11—27、80—85](https://github.com/cliffbb/OpenEarthMap-SAR/blob/e1c99716e4d53f12795e978a9c4407d37053ec3a/src/Semantic_Segemtation/source/transforms.py#L11-L27)：读SAR首波段并转uint8 → 训练常数0 padding后RandomCrop512，验证Resize1024 → image转float32/255再TF.to_tensor。ToTensor收到float，不会再次/255；[torchvision0.11.3固定实现101—150行](https://github.com/pytorch/vision/blob/05eae32f9663bbecad10a8d367ccbec50130e2f5/torchvision/transforms/functional.py#L101-L150)仅ByteTensor执行该缩放。训练实际选择train_augm3，不能把文件中未被调用的颜色/噪声增强当作已启用。

论文[II-A](https://arxiv.org/html/2501.10891v2#S2.SS1)描述训练数据为Umbra Spotlight、0.15—0.5m、主要VV或HH幅度、提供商预处理后8bit。没有要求推理同时输入VV和HH，也没有代码中的额外光学输入；但提供商辐射处理、幅度/功率到8bit的完整公式、逐图统计及标定参数 `UNKNOWN`。不能声称OS imadjust显示幅度与其相同。

## 光学：已知与缺失

论文说明是可见光三波段、DN转反射率后8bit；其“red, blue, green bands”列举**不是已经确认通道顺序为RBG**。公开分割目录只有SAR loader，`load_multiband`虽读取全部波段并moveaxis/uint8，但训练/测试没有调用它。不能用函数存在推断Mix5光学loader、RGB/BGR顺序或归一化。

|需核实项|本轮证据|
|---|---|
|RGB/BGR及文件band顺序|`UNKNOWN`，缺Mix5光学运行入口|
|输入范围、/255、均值方差|原数据8bit可证；模型前预处理 `UNKNOWN`，不自动套SAR /255或ImageNet标准化|
|crop/resize/padding/TTA|SAR入口可证，光学Mix5是否相同 `UNKNOWN`|
|灰度支持或训练增强|未在已审范围找到该具体权重灰度训练/验证依据；SAR train_augm3无灰度增强，不能移植为光学证据|
|灰度复制|仅待验证shape方案；不恢复RGB、不证明语义准确|

因此：**SAR有明确公开数值路径可供候选严格核验；光学具体数值合同仍需补足。两侧都没有当前OS语义可靠性证据。** 这两类问题分开处理，不因灰度/SAR域差异直接宣布数值冒烟不可能，也不因前向有限宣布语义适配成功。
