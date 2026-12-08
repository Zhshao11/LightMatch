# 光学／SAR像素级语义教师核查

**总状态：`REQUIRES_EXTERNAL_ADAPTATION`。原实验继续保持`BLOCKED_TEACHER`。** 已找到可核实的SAR分割任务权重文件列表和光学分割任务下载入口，不再只是“只有骨干”的线索；但尚未核实出可直接用于**当前输入且支持多类别身份对照**的双侧教师组合。保留2个最相关候选，均深入核查，不为数量加入明显不兼容模型。

日期：2026-12-08。审查基准`c68a3011a74978cba5d70475392f03d7fdb83ba7`，分支`codex/semantic-teacher-audit-v1`。当前工作区原有两个未跟踪历史产物保留。仅新增teacher_audit的四份文档/JSON，不改主网、诊断、配置、冻结30对清单或旧报告。候选JSON是新审计记录，不覆盖旧teacher_manifest，也不自动变更旧状态。

## 核查结论的强度

|已核实|仍未核实|
|---|---|
|FUSAR-Map作者项目页与仓库相互链接，确实研究GF-3单极化多类别像素分割|四个公开checkpoint分别对应哪版标签编码、输出类别数与顺序、任务权重许可|
|作者发布的百度分享提取码成功验证，目录包含4个HDF5权重文件，不只是空链接或骨干|没有下载文件，所以没有文件SHA、HDF5内容/头部shape/层覆盖核验，也未证明完整下载链无需账户/客户端|
|OpenMMLab模型索引明确对应LoveDA七类FCN-HRNet任务，指定权重HEAD返回200及16,138,903字节|其RGB训练域与本轮光学的灰度接口/未知原PNG颜色模式是否相容；未加载权重核验|
|当前SAR分发前经历显示拉伸与量化；本轮仅确认输入合同/元数据|实际极化、原辐射量恢复、两侧类别图质量、界面共址和覆盖率|

“任务权重入口被文档与目录证明”不等于“教师可用”。因此本轮未将整个组合提升为DOCUMENTED_CANDIDATE；即使后续达到该文档状态，也不会自动解封实验。外部适配是有依据的**后备路径**，不表示现在已经证明必须训练，也不授权训练。

## 候选1：FUSAR-Map作者DeepLabv3+（优先SAR）

### 身份、任务与实际权重

- 论文：[Object-Level Semantic Segmentation on the High-Resolution Gaofen-3 FUSAR-Map Dataset](https://doi.org/10.1109/JSTARS.2021.3063797)，2021。Crossref DOI记录作者Xianzheng Shi、Shilei Fu、Jin Chen、Feng Wang、Feng Xu；与仓库引用及作者项目页对应。论文出版CC-BY不自动等于代码/权重许可。
- [作者项目页](https://shixianzheng.github.io/FUSAR-Map/)列作者及复旦机构，直接链接[fudanxu/FUSAR-Map](https://github.com/fudanxu/FUSAR-Map)代码；代码README再链接回项目页。官方性依据是**作者/论文/双向项目链接**，而非仓库名字或搜索排名。
- 固定源码提交：`dfa658b6cb9a01f5d189486555eead80dbc35bcb`。
- [README第6—10行](https://github.com/fudanxu/FUSAR-Map/blob/dfa658b6cb9a01f5d189486555eead80dbc35bcb/README.md#L6-L10)把“2020 Gaofen Challenge”和“FUSAR-Map”分成不同权重入口。本候选只用后者，不把Challenge权重混为同一任务。
- **实际入口**：<https://pan.baidu.com/s/1c9Pd_6UuwImG_s3jX04gEQ>，公开提取码`elif`。本轮只读取网页和分享目录元数据；公开码验证errno=0，目录查询errno=0，目录标题“FUSAR-Map-模型权重”。没有请求权重下载URL或文件体。

|目录中的实际文件名|公开size（字节）|确认范围|
|---|---:|---|
|deeplabv3_val_acc.hdf5|166,081,984|文件存在于公开分享列表；SHA/内容未下载核验|
|deeplabv3_val_loss.hdf5|166,081,984|同上|
|deeplabv3_val_acc_5.hdf5|166,083,008|后缀`_5`含义**未确认**，不能据名称自动当成5类纯净输出|
|deeplabv3_val_loss_5.hdf5|166,083,008|同上|

访问条件：公开分享+公开提取码；目录元数据无需新增账户授权即可查看。本轮未测试完整大文件下载，百度账户/客户端/限速/风控对下载的影响未核实。仓库根目录未见LICENSE，README与已读文件没有明确独立任务权重许可，记`UNKNOWN`；不把文章CC-BY当权重授权。没有额外购买/私有申请证据，也不保证以后链接持续有效。

### 输入、预处理、训练范围与独立性

项目页说明FUSAR-Map含610幅1024×1024 GF-3**单极化**SAR，8区域、6省、总范围超过4500km²。标签为building红、vegetation绿、water蓝、road黄、unknown黑；SAR发布patch为uint8，SAR_geocode另有single浮点版本。**这不是当前OSdataset的多通道恢复证据**。精确单极化HH/VV及每幅GSD，本轮未确认，不凭GF-3模式字符串推断。

实际测试代码[deeplab_256_test.py第43—59行](https://github.com/fudanxu/FUSAR-Map/blob/dfa658b6cb9a01f5d189486555eead80dbc35bcb/Model/FUSAR-Map/deeplab_256_test.py#L43-L59)只读取单侧SAR，用Keras`load_img`→`img_to_array`得到256×256×3张量，数值`x/127.5-1`，加载任务HDF5。训练代码[deeplab_whole.py第58—99行](https://github.com/fudanxu/FUSAR-Map/blob/dfa658b6cb9a01f5d189486555eead80dbc35bcb/Model/FUSAR-Map/deeplab_whole.py#L58-L99)同样读单侧SAR及标签，不把光学/配准信息作为推理输入。原图是单极化SAR显示图，3通道是模型加载格式，不是三种极化；此处有**SAR任务训练来源**，但依然不能据复制通道证明OSdataset已适配。

项目README要求Python3.6、tensorflow-gpu1.15；现有LightMatch环境为PyTorch新版本，不能直接安装覆盖共享环境。后续需要隔离环境或经验证的导出/移植，当前没有执行。测试`load_weights(...,by_name=True)`不能保证所有层都实际加载；下一阶段必须严格审计层名/shape/遗漏，不能接受静默随机分割头。

训练完整scene划分、每个checkpoint的训练版本、与OSdataset源场景是否重叠均`UNKNOWN`。已读代码含内部路径和变量名，不据此推导完整训练曝光或跨scene泛化。

### 最关键的类别合同问题

网页“4类+unknown”不能直接代替具体checkpoint类别语义：

1. [DeepLab one_hot_lab，第28—42行](https://github.com/fudanxu/FUSAR-Map/blob/dfa658b6cb9a01f5d189486555eead80dbc35bcb/Model/FUSAR-Map/deeplab_whole.py#L28-L42)：`other=road+bare_land`后写末通道，把黑色像素并入末类。
2. 代码先逐通道比较颜色，再把`road`与`bare_land`逐通道相加，最后`floor(sum/3)`，对红/绿标签也会得到末通道1。**纯代码算术**可得红→`[1,0,0,1]`、绿→`[0,1,0,1]`、蓝→`[0,0,1,0]`、黄/黑→`[0,0,0,1]`；不是干净互斥one-hot。这里只评价公开函数的数学行为，没有调用模型或读取图像。
3. [U-Net one_hot_lab，第28—41行](https://github.com/fudanxu/FUSAR-Map/blob/dfa658b6cb9a01f5d189486555eead80dbc35bcb/Model/FUSAR-Map/Unet_whole.py#L28-L41)却将black并入vegetation；不能把不同架构脚本互换解释DeepLab权重。
4. 实际测试默认`num_class=4`并加载`deeplabv3_val_acc.hdf5`；目录另有`_5`权重，但本轮未找到与之明确绑定的5类训练合同。不能猜测它把unknown独立出来，也不能依据30对纠偏成绩再挑val_acc/val_loss或四/五类。

上述问题不证明公开权重一定有同样错误：文件可能来自未同步的训练版本。它证明**当前公开代码与权重之间缺少可确认的一一对应**。这必须先补足，不能悄悄修改代码、重新解释类别或通过测试纠偏择优掩盖。

与当前输入的匹配：GF-3、单幅SAR幅度显示图、uint8与256推理尺寸具有合理关联。缺口：OS极化未知、不同显示增强/尺度域、头部/类别合同、权重许可、独立环境。候选保留为`TASK_WEIGHTS_LISTED_BUT_CONTRACT_UNRESOLVED`，不是可用教师。

## 候选2：OpenMMLab FCN-HRNetV2p-W18-Small / LoveDA（光学）

### 身份与任务权重

- 框架官方仓库：[open-mmlab/mmsegmentation](https://github.com/open-mmlab/mmsegmentation)，提交`b040e147adfa027bbc071b624bedf0ae84dfc922`。这是**OpenMMLab官方复现任务权重**，不是冒称LoveDA数据集作者训练的那个具体模型。
- 作者数据集仓库[Junjue-Wang/LoveDA](https://github.com/Junjue-Wang/LoveDA)，固定提交`ef294f40c1c29f24fbc010bc794ef148742af4dd`，明确链接MMSegmentation；[LoveDA论文arXiv:2110.08733v6](https://arxiv.org/abs/2110.08733v6)作者与仓库一致。模型骨干论文[HRNet arXiv:1908.07919v2](https://arxiv.org/abs/1908.07919v2)与框架索引相连。骨干论文存在不是任务权重证据，下面的模型索引才是。
- [固定metafile.yaml第587—610行](https://github.com/open-mmlab/mmsegmentation/blob/b040e147adfa027bbc071b624bedf0ae84dfc922/configs/hrnet/metafile.yaml#L587-L610)明确`Task: Semantic Segmentation`、`Dataset: LoveDA`、`decode FCN`，给出完整task checkpoint，而非`pretrained backbone`。
- **实际下载入口**：[fcn_hr18s_512x512_80k_loveda_20211210_203228-60a86a7a.pth](https://download.openmmlab.com/mmsegmentation/v0.5/hrnet/fcn_hr18s_512x512_80k_loveda/fcn_hr18s_512x512_80k_loveda_20211210_203228-60a86a7a.pth)。只发送HTTP HEAD，返回200、`Content-Length=16138903`，`application/octet-stream`；文件体读取0，SHA256未核验。文件名尾部校验片段不是本轮计算的全SHA256。
- 不需账号/token即可请求该入口响应头；没有“需微调后才有头”的问题。未下载/加载验证内部结构或当前环境兼容性。

### 输入、类别与预处理

LoveDA有5987幅0.3m高分辨率光学图，来自南京、常州、武汉，城市/乡村两域。训练标签有7个地物类别和独立NoData；[官方数据集说明](https://github.com/Junjue-Wang/LoveDA/blob/ef294f40c1c29f24fbc010bc794ef148742af4dd/README.md)及[框架LoveDADataset第8—28行](https://github.com/open-mmlab/mmsegmentation/blob/b040e147adfa027bbc071b624bedf0ae84dfc922/mmseg/datasets/loveda.py#L8-L28)对应：background、building、road、water、barren、forest、agricultural。原标注1…7，0为ignore；`reduce_zero_label=True`后模型输出0…6。不能把background与NoData混用。

任务配置[hr18s子配置](https://github.com/open-mmlab/mmsegmentation/blob/b040e147adfa027bbc071b624bedf0ae84dfc922/configs/hrnet/fcn_hr18s_4xb4-80k_loveda-512x512.py#L1-L9)继承[LoveDA父配置](https://github.com/open-mmlab/mmsegmentation/blob/b040e147adfa027bbc071b624bedf0ae84dfc922/configs/hrnet/fcn_hr18_4xb4-80k_loveda-512x512.py#L1-L8)，7类decode head。[预处理基类第1—13行](https://github.com/open-mmlab/mmsegmentation/blob/b040e147adfa027bbc071b624bedf0ae84dfc922/configs/_base_/models/fcn_hr18.py#L1-L13)为3通道可视颜色输入，BGR→RGB，mean=[123.675,116.28,103.53]、std=[58.395,57.12,57.375]，按0…255尺度。不是LightMatch的灰度/255。训练crop512；[数据配置第18—24行](https://github.com/open-mmlab/mmsegmentation/blob/b040e147adfa027bbc071b624bedf0ae84dfc922/configs/_base_/datasets/loveda.py#L18-L24)测试resize1024×1024；将256图盲目放大不等于恢复0.3m纹理，必须预先定义尺度与回映。

推理只需单幅光学图，不需要SAR或跨模态真值。框架代码Apache-2.0；具体checkpoint独立许可证未在元索引单独说明。LoveDA README和Zenodo描述要求学术、非商业、CC-BY-NC-SA4.0并尊重Google Earth条款；但Zenodo API结构化`license.id`又填`cc-by-4.0`，**存在来源内部不一致**。不以API宽松字段抹去作者显式限制，后续须确认用途许可。

与当前输入匹配：光学可视图像、像素级七类、多种类别名称可与SAR讨论共同映射。缺口：当前文件是否真RGB `UNKNOWN`、当前灰度输入没有颜色域适配证据、0.3m训练对1m标称域差异、任务环境/权重完整加载未验。状态`TASK_WEIGHT_ENDPOINT_VERIFIED_INPUT_ADAPTATION_UNRESOLVED`。不能因为复制灰度成RGB就标记兼容。

## 共同类别与独立预测

以下只是**语义合同的拟映射审计**，不修改冻结配置，也不是已批准的运行映射。SAR列“名义输出序号”来自四类公开代码，**不等于已确认的HDF5内部语义**。

|光学LoveDA原类别（模型ID）|SAR公开代码名义类别（ID）|拟统一类别|是否语义等价|限制/结论|
|---|---|---|---|---|
|building（1）|building（0）|building|名义上是；checkpoint语义未认证|地面建筑/屋顶投影定义、SAR layover和上述multi-hot需核查；仅有名称不证明边界共址|
|water（3）|water（2）|water|名义上是；checkpoint语义未认证|水岸时相、阴影/低散射混淆与阈值未验证|
|road（2）|road/other混合末通道（3）|**ignore**|否|不能把包含unknown、且可能multi-hot的通道当纯道路|
|forest（5）、agricultural（6）|vegetation（1）|暂不统一，**ignore**|未充分确认|forest+agriculture不是所有vegetation；U-Net还混入unknown，DeepLab头亦有编码异常；不为增加类别强合并|
|barren（4）|网页unknown黑 / 代码bare_land|**ignore**|否|“未知”不是裸地；变量名bare_land不能覆盖发布者unknown定义|
|background（0）|other或unknown|**ignore**|否|两侧背景集合含义不同，LoveDA背景也不是ignore|
|原NoData（0，reduce后ignore）|unknown|**ignore**|只作无监督域处理|不能制造“ignore—地物”界面|

保守候选只剩名义building和water两个共同类别，理论上仅`{building,water}` **1种类别对**，是否实际邻接完全未知。只有一种共同界面时，B/C按当前实现等价：**可以检查轮廓作用，但不足以支持当前多类别身份对照。**

若作者能证明某一指定5类权重独立输出building/vegetation/water/road/unknown且没有上述混合，才有依据重新讨论building、water、road三个共同类，理论最多3种类别对。**不把`_5`后缀当证明**；也不要求用真值投影光学标签补SAR。两候选架构均支持单幅推理这一结构条件，但当前输入/类别准入未完成。

## 外部有标签数据的最小后备路线

|外部数据|已核实内容/入口|访问与许可缺口|适配价值及训练需求|
|---|---|---|---|
|FUSAR-Map|610幅GF-3单极化、water/road/building/vegetation+unknown；作者项目页Baidu `1DvnesAGs4zmRoIw77IwMog`、提取码ae39；作者仓库另给[Google Drive数据入口](https://drive.google.com/file/d/1dfr2YRFppjoPZi3KKlnd-m6ko-o20sNM/view?usp=sharing)|本轮没有下载数据或验证整个档案；独立数据/权重许可需确认，文章许可不自动替代|若现有任务头合同不能补足，可在其**已有公开人工标签**上重训一个单侧SAR分割头/模型，固定unknown=ignore或独立类。需要额外训练授权，当前无预算，不要求用户标注|
|LoveDA|[作者仓库](https://github.com/Junjue-Wang/LoveDA)和[Zenodo记录5706578](https://zenodo.org/records/5706578)，公开RGB七类标注|结构化许可与正文不一致；按作者学术非商业限制审慎执行并确认|若当前光学确为灰度，可在外部RGB和标签保持几何一致的前提下做固定灰度转换后适配，而不是把复制通道宣称解决。需要训练与独立外部验证授权|

这是可以研究的外部适配路径，不保证适配后在OSdataset成立。仍需独立检查极化/辐射域、尺度、共同类别边界定义、分割头完整性，以及后续**单独授权**的冻结30对零更新冒烟。外部训练/验证不使用这30对纠偏误差选教师、类别映射或参数，不接触176/316图像。

当前并不建议立刻训练两个教师：先解开现有SAR权重的类别合同和许可，可能避免不必要的训练。唯一推荐下一步见NEXT_ACTION.md。

## 检索范围与排除记录

先SAR后光学。通用检索词包括“SAR semantic segmentation pretrained weights”“FUSAR Map”“SAR land cover segmentation”“SAR segmentation single channel checkpoint”。只发送公共关键词，未发送项目路径/样本ID/私有结果。GitHub仓库搜索与Hugging Face模型索引用于定位，最终事实只采用作者页/固定代码/模型索引/直接权重入口/Crossref/arXiv。没有要求“最新论文”，不据搜索排名做模型推荐。

- FUSAR作者项目与任务权重是最相关SAR线索，进行了文件级目录、预处理、标签函数核查。
- WHU-OPT-SAR作者仓库声明RGB+NIR与SAR联合数据、city/village等土地利用标签；其数据/预测结果入口不等于独立单侧SAR任务权重，不用city/village冒充building；不保留为本轮候选。
- DOFA/TerraMind先前证据仍表明需要区分骨干、下游微调配置及双极化/任务输入；本轮不把它们重复列为可用候选。
- GeoSeg README的明确下载块是“Pretrained Weights of Backbones”，不足以证明一个具体LoveDA分割checkpoint；因此改查OpenMMLab明确任务索引，不把GeoSeg骨干文件夹当分割权重。
- 油膜/道路/洪水等单类或二分类线索、不具作者身份的个人演示、同时输入配准光学的融合模型，不凑入候选。DINO、SAM、无类别mask、聚类不直接视为地物教师。
- GitHub API部分请求403限流；对已定位官方仓库用`git ls-remote HEAD`固定提交，再读取公开raw代码。普通搜索部分返回无关页面/连接失败，不作为任何事实证据。没有使用SourceMux。

此范围内**未核实出满足当前全部约束的组合**，不代表世界上不存在可用模型，不代表语义界面机制无效。旧BLOCKED_TEACHER仍成立，新增的是更具体的任务权重线索与可检查的缺口。

## 操作记录与边界

真实图像读取：**0**；教师推理：**0**；参数更新：**0**；权重/数据集下载：**0**；依赖安装：**0**。公开代码、README、论文/数据**元数据**读取不包含数据集内容。百度只做公开码解锁与目录查询，没有请求权重下载；OpenMMLab权重只请求HEAD，没有读取文件体。未运行任何模型、训练脚本或诊断测试，也未新增算法代码。

冻结30清单文件SHA256仍为`f2247fe7150050dc08dc97f0e339d3f226cb849c225405e558cf9ff6469330e9`。此前所有运行产物保持原样。本轮结构化清单还记录官方固定提交、文件SHA、关键行与访问结果，方便后续核查。
