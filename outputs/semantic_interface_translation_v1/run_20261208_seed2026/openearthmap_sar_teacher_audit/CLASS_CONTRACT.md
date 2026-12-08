# 类别合同：保留0通道与权重级缺口

**下表完整描述公开SAR基线代码，不冒充两个Mix5检查点已经核实的通道合同。** 表格关联了具体文件的任务/模态，尚未关联逐通道语义。光学没有独立运行配置，不能宣称两侧输出顺序已经一致。

## 读取→目标→输出→后处理

[dataset.py47—48](https://github.com/cliffbb/OpenEarthMap-SAR/blob/e1c99716e4d53f12795e978a9c4407d37053ec3a/src/Semantic_Segemtation/source/dataset.py#L47-L48)读取原标签首波段为uint8；[transforms.py16—19](https://github.com/cliffbb/OpenEarthMap-SAR/blob/e1c99716e4d53f12795e978a9c4407d37053ec3a/src/Semantic_Segemtation/source/transforms.py#L16-L19)按classes=[1,…,8]逐值构造one-hot，前置`background=1-sum`。没有减一操作。凡原值不在1…8，包括0或其它未列值，都会进入目标0。

[losses.py40—48](https://github.com/cliffbb/OpenEarthMap-SAR/blob/e1c99716e4d53f12795e978a9c4407d37053ec3a/src/Semantic_Segemtation/source/losses.py#L40-L48)使用CE(target.argmax(dim=1))，没有显式ignore_index；[PyTorch1.10.2固定实现](https://github.com/pytorch/pytorch/blob/71f889c7d265b9636b93ede9d651c0a9c4bee191/torch/nn/modules/loss.py#L1143-L1148) CrossEntropyLoss默认ignore_index=-100，**目标0没有被忽略**。模型输出9通道。[metrics.py27—47](https://github.com/cliffbb/OpenEarthMap-SAR/blob/e1c99716e4d53f12795e978a9c4407d37053ec3a/src/Semantic_Segemtation/source/metrics.py#L27-L47)的mIoU仅遍历1…8，是指标不统计背景，不能反解成训练或推理没有0通道。[test.py77—86](https://github.com/cliffbb/OpenEarthMap-SAR/blob/e1c99716e4d53f12795e978a9c4407d37053ec3a/src/Semantic_Segemtation/test.py#L77-L86)softmax/全通道argmax并直接保存ID，没有+1、-1或删除0。

|输出通道|目标ID|原始标签值（公开读取后的值）|类别名称（代码class_gray）|背景/unknown/ignore规则|证据|
|---|---|---|---|---|---|
|0|0|0及任何不在1…8的值|background/complement；不保证每个原值都是物理背景|有效训练目标和可预测通道；非八种地物；用于界面时映射-1忽略，保留原预测0|transforms16—19；losses44—48；test105—115|
|1|1|1|Bareland|地物有效类|test32—41；classes默认124；ToTensor|
|2|2|2|Grass|地物有效类；论文称rangeland，外延措辞差异需留存|同上|
|3|3|3|Pavement|地物有效类；论文称developed space，不能自动泛化为所有不透水面|同上|
|4|4|4|Road|地物有效类，与Pavement保持不同|同上|
|5|5|5|Tree|地物有效类|同上|
|6|6|6|Water|地物有效类|同上|
|7|7|7|Cropland|地物有效类；论文称agricultural land|同上|
|8|8|8|buildings|地物有效类；论文称building|同上|

类别名称证据为[class_gray显式数值字典](https://github.com/cliffbb/OpenEarthMap-SAR/blob/e1c99716e4d53f12795e978a9c4407d37053ec3a/src/Semantic_Segemtation/test.py#L31-L41)，不是只靠调色板。原始数据包所有标签值的分布、是否只有0…8，本轮未读数据，`UNKNOWN`。astype(uint8)在one-hot前发生；不能凭代码把任意其它原始dtype/取值当成受支持标签。

## 两侧共同映射：条件方案，未准入

|光学原类别|SAR原类别|拟统一类别/ID|是否语义等价|限制|
|---|---|---|---|---|
|待确认Bareland|代码1 Bareland|1 bareland|若同一任务字典得到确认则可一对一|光学输出通道及SAR Mix5合同未关联|
|待确认Grass|代码2 Grass|2 grass（保留原命名）|条件相同|不擅自把任意rangeland标签重编码为Grass|
|待确认Pavement|代码3 Pavement|3 pavement|条件相同|不能与Road或全部impervious surface合并|
|待确认Road|代码4 Road|4 road|条件相同|不并入3|
|待确认Tree|代码5 Tree|5 tree|条件相同|不泛化为所有vegetation|
|待确认Water|代码6 Water|6 water|条件相同|不据共同名称保证岸线共址|
|待确认Cropland|代码7 Cropland|7 cropland|条件相同|不与Grass合并|
|待确认buildings|代码8 buildings|8 building|条件相同|SAR散射结构边缘不等同光学屋顶边缘|
|待确认background/0|代码0 complement|-1 ignore|不是共同地物类|保留原0；不删除通道后重新argmax|

这是等待官方光学/Mix5合同确认的**候选映射**，结构化文件中的admitted_mapping=null。即使未来张量头有9输出且strict加载成功，也只能确认形状与键匹配，不能证明第i通道的地物含义。

## 是否能支持原对照

同一8地物类别体系若被两个具体权重证实，最多有C(8,2)=28种无序地物类别对，理论上足以定义保留身份C和去身份轮廓B；0不增加类别对。真实前2对/30对是否出现多个双方共有类别对 `UNKNOWN`，本轮没有预测。

只有一个共同类别对时，可以检查轮廓作用，不能证明类别身份贡献；没有共同界面也必须保留该样本失败状态。多类别字典不保证实际覆盖、分割正确或跨模态边界物理共址。当前只确认**体系有潜力**，没有确认具体权重的完整共同输出合同，不能解除BLOCKED_TEACHER。
