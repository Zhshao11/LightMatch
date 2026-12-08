# 配套基线教师：一次性准入结论

**结论：可以申请下载核验。** 公共代码→具体权重入口→模型/预处理/类别的对应关系已经达到下载前准入要求；不声称检查点内部结构或严格加载已经通过。原实验继续 `BLOCKED_TEACHER`，本轮只完成核查，没有下载、安装或推理。

起始HEAD `56f48f4244980c4a7f61b85fa4cb0dbfedffdbc6`；分支 `codex/paired-baseline-teacher-gate-v1`。原未跟踪GPU验收及观测身份文件保留。本轮仅新增本目录，没有修改旧审计、主网络、纠偏算法或冻结清单；停止追查两份Mix5，不扩建合成测试。

## 1. SAR：直接配套关系闭合

[官方OpenEarthMap Code页](https://open-earth-map.org/code.html)直接链接 `cliffbb/DFC2025-OEM-SAR-Baseline`。固定提交 `672f2e8bc55a8bcdbf537ccccc429314e1d84278` 的[README45—60行](https://github.com/cliffbb/DFC2025-OEM-SAR-Baseline/blob/672f2e8bc55a8bcdbf537ccccc429314e1d84278/README.md#L45-L60)给出下载ID `1Myd8b2KVFRuYVPyjB6EAv70OsNmjtgB9`并明确运行test.py。该[权重页面](https://drive.google.com/file/d/1Myd8b2KVFRuYVPyjB6EAv70OsNmjtgB9/view)HTTP200，显示 `SAR_Pesudo_u-efficientnet-b4_s0_CELoss.pth`，与[test.py默认加载文件126行](https://github.com/cliffbb/DFC2025-OEM-SAR-Baseline/blob/672f2e8bc55a8bcdbf537ccccc429314e1d84278/test.py#L124-L126)一致，不是由另一个训练场景表格推测。

[test.py105—115](https://github.com/cliffbb/DFC2025-OEM-SAR-Baseline/blob/672f2e8bc55a8bcdbf537ccccc429314e1d84278/test.py#L105-L115)：SMP Unet、EfficientNet-B4、in_channels=1、classes=9、activation=None、scSE，直接load_state_dict。SAR只读本侧首波段，uint8/255；无log、逐图minmax、均值方差标准化或光学输入。普通图推理按高度上取2的幂resize为正方形、四翻转概率平均、全9通道argmax、最近邻恢复原尺寸。256输入无需改变尺寸。

这给出**源码与配套权重的公开合同**。文件SHA、实际state_dict/首层/分割头、完整严格加载，仍必须下载后检验。requirements中SMP未固定，后续先按下述明确兼容环境做一次严格加载，不循环搜索环境/模型。

## 2. 光学：只选官方Colab配套的pretrained文件

[官方Code页的U-Net-EfficientNet-B4项](https://open-earth-map.org/code.html)直接链接[OEM_230725文件夹](https://drive.google.com/drive/folders/1hQNzryBg7Mx8JU3IBxXt82FhkCvT5ZOn)。其中包含[OEM_demo.ipynb](https://drive.google.com/file/d/1l-wESF82_fV5tLeTrcYgbM0JC2t2OKA8/view)、source、segmentation_models_pytorch和weight。读取的notebook仅作源码文本，未执行任何cell；Drive没有Git提交，故用原始notebook及源码SHA冻结本次版本，证据在source_evidence.json。

- notebook Cell7：classes=[1,…,8]、n_classes=9；Cell13构建Unet/EfficientNet-B4、None激活、scSE；随附unet/model.py50—61行明确默认in_channels=3、depth5、decoder BN和通道配置。随附__version__.py为SMP **0.2.0**。
- Cell13生成 `network_fout=u-efficientnet-b4_s0_CELoss`；Cell19明确load `weight/{network_fout}_pretrained.pth`。[weight目录](https://drive.google.com/drive/folders/12qHN4foTk2A2jEFKhirwRwF9seykNe6o)列出完全同名文件，对应[Drive ID 1j6Os_c4RmiJlJd6EsPTGhJizVlfLeiZv](https://drive.google.com/file/d/1j6Os_c4RmiJlJd6EsPTGhJizVlfLeiZv/view)。另一个不带_pretrained的演示训练输出不是本次候选，不比较二者。
- Cell19和source/dataset.py8—10行：rasterio读取原波段顺序→HWC→uint8→resize→TF.to_tensor转CHW并/255→四翻转概率平均→全部9通道argmax→最近邻还原。没有OpenCV BGR重排、额外ImageNet均值方差、逐图标准化。RGB物理波段顺序沿发布文件约定，不凭论文列举顺序改成RBG。
- source/transforms.py16—22行与losses.py40—48行确认训练target构造和CE。Cell15显式class_gray编号，不依赖调色板推断。Cell19最终存的是调色RGB图；后续必须保留其着色前的整数ID，不把RGB颜色重新猜回类别。
- **采用Cell19普通图入口；不采用Cell21大图滑窗入口。** 后者会把0号概率设为0；本计划保留0，禁止删除背景通道后重取argmax。没有同时混入两种后处理。

演示训练说明只提Tokyo/Kyoto；预训练文件的完整训练清单未公开核实，不把演示5epoch或两区域说明冒充该pretrained的精确训练履历。这不是当前“代码是否直接配套权重”的阻碍，也不作泛化性能保证。

## 3. 共同类别与剩余风险

两侧默认classes=[1,…,8]；ToTensor按该顺序one-hot并前置background=complement；CE取target.argmax，没有标签减一，0目标没有被忽略。普通图后处理保留全9通道。两侧源码的transforms和losses逐字节一致。

|输出channel/目标ID|两侧原始label值|共同类别|界面用ID|
|---|---|---|---|
|0|所有不属于1…8的值|background/complement，非地物类|-1（保留原预测0，仅另建ignore掩码）|
|1|1|Bareland|1|
|2|2|Grass|2|
|3|3|Pavement|3|
|4|4|Road|4|
|5|5|Tree|5|
|6|6|Water|6|
|7|7|Cropland|7|
|8|8|buildings|8|

明确的一对一映射，不合并Road/Pavement或Grass/Cropland。8类最多28种无序类别对，但前2对/30对实际共有几种界面未知；单一共同类别对不能证明类别身份贡献。语义同名也不保证SAR散射边缘与光学边界物理共址。

当前30张光学PNG已由旧头审计确认8bit灰度，本轮未重扫。复制3通道后可进入**数值兼容性检查**，不是RGB恢复或语义适配成功。两侧没有当前OS分割准确性证据。SAR当前极化、标定未知，显示幅度处理及标称1m尺度与OEM-SAR有域差；不为救结果新增log、拉伸、首层修改或微调。

## 4. 唯一下一步与终点

按DOWNLOAD_VERIFICATION_PLAN.md，申请仅下载**上述两份配套文件**、做结构检查和strict=True完整加载。当前不申请真实像素读取或教师前向；加载通过后报告，再由用户决定是否做固定前2对零更新冒烟。若这两个配套文件不能按冻结合同完整加载，保留失败证据并结束这套现成教师路线，不回Mix5、不换教师、不继续同类文档追查。

代码/权重/数据许可分开：SAR根代码MIT记录已存在；光学Drive没有核实到独立权重许可，不能将项目其他仓库MIT外推。两个view页匿名HTTP200仅证明元数据可读，实际下载配额/确认条件及权重许可仍需在下载时记录，不据此保证下载成功。

本轮实际操作：真实图像像素0、真实文件头0、教师推理0、纠偏0、参数更新0、权重/数据集下载0、安装0；只获取公开notebook/源码文本和目录/权重页面元数据。没有读取开发验证或测试图像，没有上传项目数据。
