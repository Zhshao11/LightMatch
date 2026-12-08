# FUSAR任务权重接收、转存与静态检查

**权重接收及静态检查完成。用户无需再次下载或转存。** 本轮只检查预先指定的`deeplabv3_val_acc_5.hdf5`；不比较其他权重，不运行模型、纠偏或训练。原语义实验仍为`BLOCKED_TEACHER`，本报告不覆盖此前审计结论。

## 文件身份与保存位置

公开来源为作者仓库链接的百度分享`https://pan.baidu.com/s/1c9Pd_6UuwImG_s3jX04gEQ`，提取码`elif`。自动浏览已进入目录并仅选此文件，下载页面提示“下载内容超50mb，请使用百度网盘客户端保存”；用户随后提供本机下载文件。没有使用其他网盘解析服务，没有联系外部作者。

- 文件名：`deeplabv3_val_acc_5.hdf5`。
- 大小：**166,083,008字节**，与此前公开分享目录记录一致。
- SHA256：**`395f3a7dafabff83c79ba472cb42eb5df5c4a6656ce8c3d970bbfa9cc57ea152`**。
- 原始用户文件：`/Users/shihao/Downloads/deeplabv3_val_acc_5.hdf5`，保持原样。
- 本地工程副本：`/Users/shihao/Documents/ChatGPT/LightMatch/.local/semantic_teacher_weights_v1/deeplabv3_val_acc_5.hdf5`。
- 服务器副本：`/mnt/sda/zhushihao/LightMatch/.local/semantic_teacher_weights_v1/deeplabv3_val_acc_5.hdf5`。

三份文件大小与SHA一致；服务器只读检查前后SHA不变。HDF5签名为`89 48 44 46 0d 0a 1a 0a`。作者未提供已核验的官方全SHA256，因此上述检查证明**副本一致与格式有效**，不冒称完成发布者签名/哈希认证。权重位于`.local`，不提交Git。

## 文件内实际结构

|项目|检查结果|
|---|---|
|格式|Keras HDF5权重文件|
|根属性backend|tensorflow|
|根属性keras_version|2.2.4-tf|
|layer_names记录数/根group数|412/412|
|张量dataset数|732|
|存储元素总数|41,254,101，包含权重及BN等统计，不等同全部可训练参数量|
|数值检查|全部数值张量有限，逐张量shape/dtype/min/max/SHA见hdf5_inventory.json|
|首层卷积kernel|`entry_flow_conv1_1/entry_flow_conv1_1/kernel:0`，`[3,3,3,32]`|
|分割头kernel|`custom_logits_semantic/custom_logits_semantic/kernel:0`，`[1,1,256,5]`|
|分割头bias|`custom_logits_semantic/custom_logits_semantic/bias:0`，`[5]`|
|model_config|不存在|
|training_config|不存在|
|optimizer_weights|不存在|
|类别名称/通道语义表|没有发现；根属性只有backend、keras_version、layer_names，group属性只有weight_names|
|外部/软链接|已遍历group未发现；本次未访问外部文件|

现在可以确认`_5`文件的**头部输出维度是5**，这比此前只看文件名更进一步。输入卷积接收3个数值通道，但它不能证明当前数据具有3个真实极化或可直接适配；语义任务来源仍须结合原SAR训练代码解读。

## 仍不能据此认定的内容

1. 五通道分别代表什么、顺序是什么、unknown是否独立、是否采用此前发现的标签混合版本，**仍未确认**。不能直接假定`[building,vegetation,water,road,unknown]`。
2. 文件没有模型图、输出激活或完整预处理合同，不能从权重文件单独重建可信推理链。公开4类测试入口与这个5输出文件不一致；不能直接照4类配置加载或使用宽松加载掩盖差异。
3. 未构建TensorFlow/PyTorch模型，因此尚未完成“所有层严格完整加载”的动态工程检查，也未验证输入/输出坐标、分割能力或跨模态界面质量。
4. 没有实测当前光学/SAR图片，当前光学存储颜色模式、SAR极化/显示域兼容性仍保留此前UNKNOWN；本轮没有读取PNG文件头或像素。
5. 权重独立许可、训练scene曝光与完整训练版本仍未因下载而自动澄清。

原来的13项合成验收没有重跑，真实30对清单、纠偏算法和基座均未改动。不据这次静态检查挑其他val_loss/val_acc权重，也不新增教师训练。

## 执行环境和复核

已有`compared`环境没有h5py；复用服务器已存在的`/home/zzvr/miniconda3/envs/xoftr/bin/python`读取HDF5，没有安装或修改依赖。Python3.8.20、h5py3.1.0、NumPy1.24.4；执行进程没有导入Torch或TensorFlow。`backend=tensorflow`仅为文件内字符串，不代表启动TensorFlow。

静态检查脚本`inspect_hdf5.py`以`h5py.File(...,'r')`打开，仅读取属性和张量，记录文件前后SHA，拒绝覆盖既有检查结果。它不执行文件中可能存在的模型配置、不反序列化模型、不构建任何网络或训练优化器。完整记录在hdf5_inventory.json和receipt.json。

复核命令（另选新JSON输出路径，避免覆盖本轮结果）：

```bash
cd /mnt/sda/zhushihao/LightMatch
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
/home/zzvr/miniconda3/envs/xoftr/bin/python \
outputs/semantic_interface_translation_v1/run_20261208_seed2026/teacher_audit/weight_static_20261208/inspect_hdf5.py \
.local/semantic_teacher_weights_v1/deeplabv3_val_acc_5.hdf5 \
--output .local/semantic_teacher_weights_v1/recheck_inventory.json
```

## 本轮边界

用户提供下载权重1个，本地与服务器转存各1份；没有下载其他模型、光学权重或数据集。真实图像读取0、教师前向0、匹配器前向0、模型构建0、参数更新0、依赖安装0。没有改变原教师清单的历史0下载计数；本报告是该历史审计之后的新增接收记录。

下载与转存工作到此完成；不自动进入真实推理或训练。
