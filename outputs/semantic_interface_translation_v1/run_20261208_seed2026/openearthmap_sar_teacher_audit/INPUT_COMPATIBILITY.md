# 当前OS输入与候选兼容性

只复用原审查记录、loader和清单元数据，**没有再次扫描PNG头、读取图像字节或解码像素**。

|项目|当前OS证据|OpenEarthMap-SAR候选要求/已知|判断与未知项|
|---|---|---|---|
|光学可用通道|既有30张PNG头审计：全部color_type0、8bit、256×256；单通道文件不能恢复独立RGB|论文可见光3波段；具体Mix5通道顺序和预处理未公开关联|灰度复制只是待验证数值shape方案，语义可靠性无依据|
|SAR可用通道|loader灰度uint8单幅；未核查SAR文件原生band个数，不能仅由解码模式宣称存储必为单通道|公开SAR基线read(1)、in_channels1；具体Mix5待核验|已有单幅输入可作为候选首通道，无双极化重建依据|
|SAR极化|`UNKNOWN`；GF-3可多极化不等于当前patch极化已知|论文主要VV或HH，单幅代码无需另一极化输入|不能验证当前极化/传感器域匹配|
|SAR物理量/显示处理|OS作者说明幅度归一0…255、MATLAB默认imadjust、uint8量化；原标定/拉伸参数不可恢复|论文提供商预处理、幅度、转8bit；详细变换 `UNKNOWN`|同为uint8不证明辐射输入同分布；不新增log/minmax“修正”|
|光学来源|Google Earth，当前冻结文件灰度；原反射率/色彩处理 `UNKNOWN`|NAIP/IGN/GSI可见光，DN→反射率→8bit|复制不恢复颜色或标定|
|数值类型/范围|loader断言uint8、允许0…255，除255；真实min/max `UNKNOWN`|SAR公开基线uint8/255；光学模型前缩放/标准化 `UNKNOWN`|可比较数据表示；未验证具体数值分布|
|尺寸/空间尺度|原分发256×256；更大来源1000中心512后产256；标称1m，逐patch实际解析力/GSD `UNKNOWN`|OEM-SAR1024×1024，0.15—0.5m；公开训练crop512、推理2的幂|256可作候选数值输入，但视野/解析力有域差，不自动上采样到1024救语义|
|几何/有效区|原工程SAR会做名义仿射增强；监督支持不属于单侧教师输入|SAR-only公开推理只读SAR图，无光学或几何真值|未来前2对烟测读原生两侧各自图像，A_O=A_S=I；不调用OSData.load避免同时读另一侧/GT增强|

## 可追溯证据

- [当前loader固定身份](https://github.com/Zhshao11/LightMatch/blob/2b916374791a3c2cc9f0c1a204bf39d7b097d566/src/lightmatch/data/osdataset.py#L42-L56)：IMREAD_GRAYSCALE、256/uint8、既有SAR warp及/255。这里引用本轮实际本地源码身份，而非凭旧报告假定。
- 原审查 `../teacher_adaptation_review/OPTICAL_INPUT_AUDIT.md` 与 `optical_png_headers_unbuffered.json`；后者SHA256 `cd091ef0bf94a92ee581a0543ad5f66cb8f35c91038faa12a85f0e0afc01a711`。证据仅覆盖冻结30张光学文件，本轮不新增SAR头部结论、不推广到整个训练池。
- [OS作者README固定提交第9—12行](https://github.com/xym2009/OSdataset/blob/6763787332536785b79122114f122da3e0ef3be8/README.md#L9-L12)，本轮复用既有审计的出处，不新增数据访问。
- [OEM-SAR论文II-A](https://arxiv.org/html/2501.10891v2#S2.SS1)、公开SAR路径见MODEL_AND_PREPROCESS.md。
- `../coordinate_audit.md`说明像素中心整数xy、数组row/col、半像素resize，以及名义几何不等同物理配准真值。

## 两个不同的准入问题

**数值接口**：SAR已有足够明确的公开基线路径可作后续候选合同；具体权重仍需严格加载。光学三通道灰度复制有望满足张量形状，但构建、RGB顺序、归一化和输出ID尚需补足，当前还没有冻结的双侧冒烟配置。

**可靠地物语义**：光学灰度没有对应官方适配证据；SAR存在传感器、极化、强度变换与尺度域差。即使数值合同补齐并冒烟有限，也不解决这些问题。本轮不推断教师必然有效或无效，不请求为了合同核查先训练或新增人工标注。
