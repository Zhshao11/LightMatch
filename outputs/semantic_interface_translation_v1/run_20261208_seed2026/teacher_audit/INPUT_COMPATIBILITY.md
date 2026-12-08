# 当前输入兼容性核查

核查日期：2026-12-08（Asia/Shanghai）。工程基准：`c68a3011a74978cba5d70475392f03d7fdb83ba7`。本轮不打开任何真实图像文件，连文件头/EXIF/像素哈希也没有重新读取。下表严格区分**代码实际输入**、**发布者数据制作说明**与**当前存储文件尚未确认的属性**。

## 可证明的输入条件

|项目|光学|SAR|证据与限制|
|---|---|---|---|
|来源|发布者称来自Google Earth，重采样至1m|发布者称来自GF-3 C波段聚束模式|[OSdataset官方README固定提交，第9—12行](https://github.com/xym2009/OSdataset/blob/6763787332536785b79122114f122da3e0ef3be8/README.md#L9-L12)。不是逐patch传感器/地理精度认证|
|当前实际使用通道|1，`cv2.IMREAD_GRAYSCALE`|1，`cv2.IMREAD_GRAYSCALE`|[工程loader，第42—56行](https://github.com/Zhshao11/LightMatch/blob/c68a3011a74978cba5d70475392f03d7fdb83ba7/src/lightmatch/data/osdataset.py#L42-L56)；独立诊断读图入口也灰度化，[semantic_access，第37—52行](https://github.com/Zhshao11/LightMatch/blob/c68a3011a74978cba5d70475392f03d7fdb83ba7/src/lightmatch/experiments/semantic_access.py#L37-L52)|
|存储PNG实际通道数/颜色模式|`UNKNOWN`：代码灰度读取不能证明PNG原本不是RGB/调色板/灰度|`UNKNOWN`：发布者描述灰度幅度图，但未检查当前PNG编码通道数，RGB封装也不等于独立极化|冻结plan/subset/sample_manifest只有路径、身份和内容哈希等；没有当前PNG逐文件channel/color_type元数据。不能从.png扩展名推断通道|
|原始可用波段|Google Earth可视图像来源已知；当前文件是否保存真RGB为`UNKNOWN`；NIR/多光谱可用性`UNKNOWN`且没有对应文件映射|可用于当前代码的是单幅灰度强度图；独立HH/HV/VH/VV通道、I/Q、相位、协方差矩阵均无已核实文件映射|不能把邻近WHU-OPT-SAR四波段原图或OSDataset2.0的其他RGB512子集当成本轮30对的RGB来源|
|极化|不适用|`UNKNOWN`。GF-3是可多极化的卫星，不证明这批patch使用哪一个极化或保留多极化|官方README没有给当前patch的HH/VV等字段；项目清单也没有|
|当前解码dtype/允许数值域|解码后强制uint8，允许0…255|同左|loader第47—48行；[冻结协议第43—55行](https://github.com/Zhshao11/LightMatch/blob/c68a3011a74978cba5d70475392f03d7fdb83ba7/protocols/module_v3.json#L43-L55)。**不是本轮观测到的实际min/max**，逐图min/max未读，记`UNKNOWN`|
|当前网络预处理|float32除255，无额外ImageNet标准化|先既定仿射warp，再float32除255；不在当前loader额外做log/minmax|loader第51—56行；[协议第169—173行](https://github.com/Zhshao11/LightMatch/blob/c68a3011a74978cba5d70475392f03d7fdb83ba7/protocols/module_v3.json#L169-L173)。不能把当前“无log”解读为此前发布处理不存在|
|发布前数据转换|发布者称全部patch转unsigned8；是否另有彩色量化/显示处理细节`UNKNOWN`|发布者明确：幅度范围先归一到0…255，再MATLAB默认`imadjust`显示增强，幅度以linear scale表达|官方README第11行。线性幅度字样**不表示当前8bit值是已标定sigma0/gamma0/beta0**|
|物理量保留/可逆性|当前可视图像不是可验证的原传感器反射率；标定/曝光/色彩处理`UNKNOWN`|原幅度标度参数、辐射标定、噪声底、incidence angle、每patch拉伸参数均`UNKNOWN`；归一化、增强、量化使原物理幅度不能由现清单唯一恢复|不能凭uint8“反算”双极化、dB后向散射或相位；不伪造这些输入|
|当前原生patch尺寸|256×256|256×256|loader断言及冻结协议；本轮未重新读取文件核实，属于受执行合同约束的已核验规格|
|实验尺寸|256×256，无新增resize/crop/pad|256×256，既定SAR仿射输出仍256×256|当前坐标审计和loader；教师若resize需独立记矩阵并恢复坐标，本轮不实现适配|
|更大来源尺寸|发布者描述1000×1000处理后截中心512×512，再产256×256|同左|官方README第11—12行；不把更大父图元数据当成新的授权输入|
|空间分辨率|**标称1m**（发布者称光学重采样1m）；逐patch真实GSD/有效解析力/CRS `UNKNOWN`|**标称1m**；逐patch实际解析力、投影/地理精度 `UNKNOWN`|协议`nominal_resolution_m=1`并附精度限制；不能由标称值证明每像素物理意义完全一致|

## 元数据核查范围

1. 读取指定交付的REPORT、REPRODUCE、teacher_manifest、coordinate_audit；没有继承其中“原始文件一定灰度”的过强说法。本审计将其收紧为“**当前解码为灰度，存储颜色模式未确认**”。旧交付文件保持原样。
2. 读取`protocols/module_v3.json`、`protocols/subsets/subset_plan.json`以及冻结30对`sample_manifest.json`；没有改变抽样、样本、种子或哈希。
3. 仅读服务器既有`data_config.json`与`freeze.json`，确认uint8/255和原仿射合同；这两份元数据没有通道/极化/辐射字段。
4. 仅读以前的OS家族来源清单，确认额外RGB512子集曾被隔离、不属于当前native256池。其sample_manifest记录native_size/grouping，不含当前文件可用RGB的证据。其他数据集的多波段、float32 SAR信息不移用于OSdataset。
5. 读取当前OSdataset作者README固定提交，补足显示增强、量化和标称GSD来源。官方来源仅用于公共数据说明，没有向公开站点发送本地路径、样本ID或私有配置。

## 对教师准入的直接影响

- 要求VV/VH两物理通道、时序或PolSAR矩阵的权重，当前没有可验证输入；复制同一灰度不补足物理通道。
- 在GF-3单极化**显示幅度图**上训练的FUSAR-Map，是值得核查的相近域；但不能跳过极化/显示拉伸/分辨率及类别合同差异。
- LoveDA RGB教师有明确任务权重，当前却没有真RGB可恢复的证据。复制灰度只能解决shape，不能认证光学域适配。若后续获准仅查PNG头并确认有真RGB，可另审计单侧读取，不自动扩大到其他数据子集；若确为灰度，则需考虑外部有标签光学数据的灰度域适配。
- 不以缺失元数据推出“模型必然无效”，也不以同卫星/同dtype推出“可直接使用”。本轮无输入兼容性实测。

操作计数：真实图像读取0；教师推理0；参数更新0；模型权重/数据集下载0；依赖安装0。
