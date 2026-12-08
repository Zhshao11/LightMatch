# 两份配套检查点：下载核验授权方案

当前结论为“可以申请下载核验”，**尚未获准执行下载**。该阶段仅核验文件与完整模型加载，不读取真实图像、不运行教师前向，也不执行训练或纠偏。不会整本运行包含训练cell的官方notebook。

## 固定对象与成本

|侧|精确入口|页面显示文件|页面大小字段（未下载校验）|
|---|---|---|---|
|SAR|https://drive.google.com/file/d/1Myd8b2KVFRuYVPyjB6EAv70OsNmjtgB9/view|SAR_Pesudo_u-efficientnet-b4_s0_CELoss.pth|82054400字节|
|光学|https://drive.google.com/file/d/1j6Os_c4RmiJlJd6EsPTGhJizVlfLeiZv/view|u-efficientnet-b4_s0_CELoss_pretrained.pth|82046841字节|

合计约164.1MB（156.5MiB），实际以下载后字节数/SHA256为准。权重保存新的隔离目录，不入Git，不覆盖旧hdf5或已有产物。下载限这两个ID，不下载数据集、ImageNet编码器或其它候选。

若现有环境不能满足，需要新增授权创建独立CPU环境和下载必要依赖，预留约3GB总空间（环境、权重、记录）；不修改训练环境，不使用GPU。固定第一尝试：Python3.8系列、torch1.10.2 CPU、torchvision0.11.3 CPU、numpy1.23.4、SMP0.2.0、pretrainedmodels0.7.4、efficientnet-pytorch0.6.3、timm0.4.12。后四项来自官方光学随附SMP版本及该发布版requirements；torch/vision/numpy取配套SAR固定requirements。本组合是**明确的加载兼容性尝试，不宣称原始训练环境已精确复原**。

完整依赖解析版本、源码快照/包SHA须在构造模型前保存。若锁定组合不可安装或冲突，停止报告，不静默切最新版、不尝试一串版本。无需安装rasterio/albumentations/OpenCV或旧TensorFlow来做纯结构加载；当前也没有安装任何包。

## 一次性执行步骤

1. 建立独立运行目录，绑定实际执行commit、当前pair_contract.json、两份公开入口源码与清单哈希。只访问权重公开下载入口；记录许可/条款、重定向、大小及SHA256；若需要登录或新增授权则停止，不绕过。
2. 限量完整下载两文件，识别下载到的是权重而不是HTML错误页；保留失败记录。页面大小与实际不同需解释，不能拿未知SHA当事先真实性保证。记录文件来源只能证明由指定入口获取，不证明其内部内容可靠。
3. 在隔离环境优先受限/weights-only方式做CPU反序列化和张量清单。旧torch1.10.2不提供现代weights_only时，使用另行固定的受限检查工具处理，禁止静默unsafe pickle降级；如需额外工具包则计入环境授权。输出顶层类型、全部键、shape/dtype、首层、分割头与BN清单，不执行checkpoint携带的对象代码。
4. 冻结构建两模型：SMP Unet、efficientnet-b4、depth5、decoder_channels=(256,128,64,32,16)、decoder BN=True、scSE、activation=None、classes=9、aux_params=None；SAR in_channels=1，光学=3。**加载构建时encoder_weights=None**，禁止自动获取额外预训练；这与原训练入口imagenet初始化参数的差别必须记录，完整权重覆盖后应没有缺失参数。原始训练初始化来源不由本次加载反推。
5. 核对首层通道、9类分割头、scSE以及全部buffer。仅允许所有键一致的DataParallel `module.`统一前缀一一规范化，保存原键和映射；strict=True必须全量成功。禁止strict=False、删0通道、随机补头、换首层或任意键重命名。
6. 模型eval()，不执行forward；核对加载后的每个state_dict张量与对应权重一致，保存哈希和完整missing/unexpected结果。不得创建optimizer、backward、训练、BN重估或在线适配。记录加载资源占用即可，不输出分割或配准指标。
7. 一次性提交两侧通过/失败与剩余风险。若文件/依赖/结构/完整加载失败，停止这套现成教师路线；不退回Mix5、不改合同救加载、不增加同类教师搜索。

## 通过之后也不自动执行

通过只表示检查点与构建合同一致，实验仍为BLOCKED_TEACHER。固定前2对冒烟必须另获授权；仍为原清单 `osdataset/256/train/1118`、`osdataset/256/train/1545`，每侧独立原图，光学gray复制3通道、两侧/255、原256不变、全部9通道argmax保留0，0另映射ignore=-1，不读另一侧/几何真值。

若后续授权要求复现普通图官方路径，两侧均用固定四翻转集成（它不是参数适配）；若仅单视图接口冒烟则须显式说明与官方集成的差别，不能临时选择对自己有利的一套。前后全部参数、持久buffer、BN统计必须不变。保存数值/类别分布/有效掩码/可视化，不运行纠偏或报告配准指标。

数值正常、状态不变和可视化可读，只支持接口验收，不证明灰度语义准确或界面可用于配准。本轮不再为这些风险补新合成测试。
