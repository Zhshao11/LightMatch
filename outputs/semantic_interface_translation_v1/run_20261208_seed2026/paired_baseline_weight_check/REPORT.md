# 配套SAR／光学权重下载与严格加载核验

**两份检查点均通过：`STRICT_LOAD_PASSED_PENDING_REAL_SMOKE`。** 原实验仍为`BLOCKED_TEACHER`，没有自动进入前2对冒烟或纠偏。用户“可以下载”承接前一条明确授权申请，本轮执行范围为两权重下载、必要隔离CPU环境、结构检查与strict=True完整加载；不含真实像素或模型前向。

## 实际结果

|对象|文件字节数|首层输入通道|分割输出|严格加载|状态一致性|
|---|---:|---:|---:|---|---|
|SAR伪标签基线|82054400|1|9|PASS；缺失0、额外0|826/826项张量逐项SHA一致|
|官方光学pretrained|82046841|3|9|PASS；缺失0、额外0|826/826项张量逐项SHA一致|

两侧均为原始OrderedDict，无DataParallel前缀，无任意键改写。全部张量有限；各508项参数张量、318项持久buffer（包含BN running_mean/var/num_batches_tracked）完整加载，逐项与原检查点hash相同。SAR参数量20,303,414，光学20,304,278；数值仅描述加载结构，不作为新模型性能或资源指标。每个加载进程峰值RSS约819.9/816.9MiB，CPU单线程；不是推理速度或GPU显存指标。

构建为SMP0.2.0 Unet/EfficientNet-B4，depth5、decoder BN、scSE、decoder_channels=(256,128,64,32,16)、classes9、activation=None、aux_params=None；SAR/光学输入分别1/3。构建时encoder_weights=None，禁止网络与额外ImageNet获取；没有随机分割头残留，因为全部状态与原权重逐项一致。模型eval()，没有forward。

## 文件身份与存储

|对象|SHA256|
|---|---|
|SAR|`c772452dfd4c1411a47b308fa654a2a49b058d79f62abd7206a2639886d7ebaa`|
|光学|`a10b97b4b0caeed02aa292e822e702d21f9b99aa0a3d1d759dba57e93cf5f3ea`|

原入口分别为[公开SAR基线](https://drive.google.com/file/d/1Myd8b2KVFRuYVPyjB6EAv70OsNmjtgB9/view)和[官方光学pretrained](https://drive.google.com/file/d/1j6Os_c4RmiJlJd6EsPTGhJizVlfLeiZv/view)，不是Mix5。两份下载字节数与此前view页面字段一致，匿名下载，经过公开确认页，无登录或凭证。独立权重许可仍UNKNOWN；没有从根MIT或数据/论文许可推定权重条款。

- 本地目录：`/Users/shihao/Documents/ChatGPT/LightMatch/.local/paired_baseline_weights_v1/`。
- 服务器目录：`/mnt/sda/zhushihao/LightMatch/.local/paired_baseline_weight_check_v1/weights/`，文件名见download_receipts.json；复制后重新核对SHA，保持相同。
- 新隔离环境：`/mnt/sda/zhushihao/LightMatch/.local/paired_baseline_weight_check_v1/env/`。
- 权重、neutral NPZ、wheelhouse和环境保存在Git忽略目录，未提交Git。旧hdf5、旧审查记录、训练环境和结果未覆盖。

## 如何避免不安全加载和版本漂移

原检查点只由已有Python3.10/torch2.11环境在CPU执行`torch.load(weights_only=True)`，没有allowlist或unsafe fallback。得到纯张量dict后，记录所有键、shape、dtype与逐张量SHA，导出无对象dtype的neutral NPZ。旧环境以`numpy.load(allow_pickle=False)`读取，再逐项SHA确认与原检查点一致，才strict=True加载。旧torch没有直接不受限反序列化原pickle。

新环境固定Python3.8.20、torch1.10.2+cpu、torchvision0.11.3+cpu、numpy1.23.4、SMP0.2.0、pretrainedmodels0.7.4、efficientnet-pytorch0.6.3、timm0.4.12。完整14包清单在environment_v2.lock.txt；包分发文件SHA及263份模型依赖Python源码SHA在environment_snapshot_v2_before_load.json。安装的Unet源码SHA与此前官方光学随附源码完全一致。**这是固定加载兼容环境，不声称精确还原原始训练环境。**

## 保留的异常与处理

1. 初版检查器误查`.scse.`键名，官方实现实际为`cSE/sSE`；修正检查器后重做受限检查，原失败sar/optical_inspection.json保留。没有改变scSE模型合同或放松strict。
2. 服务器下载同一CPU wheel较慢，停止仅本任务下载器后改本地获取并传入，SHA一致，版本不变；两套传输日志保留。
3. 原包pretrainedmodels0.7.4使用six但元数据未声明，初次导入在模型构建/加载前失败。只补齐six1.16.0，重新freeze并快照；原失败sar/optical_strict_load.json及初版环境快照保留，成功记录为*_strict_load_v2.json。无模型/torch/SMP版本轮换。这是缺失工具依赖补齐，不是权重不匹配后的模型改造；作为环境计划补充明确披露。
4. Mac tar伴随._文件使一次辅助glob尝试误选sidecar，被受限unpickler拒绝；正式检验始终使用两个显式文件名，无unsafe降级。execution_notes.json保存细节。

## 源码与交付身份

下载执行commit：`4504243c0d027a316593236676c099dea85f6d66`（下载receipt写入短SHA4504243，完整值在此对应）。成功张量检查与严格加载执行commit：`e91326cbe20ac3c5b4897f4f0e2b62e71e3bac12`。环境v2快照脚本提交773bc46。最终交付commit只加入结果、复现与说明，由本分支最终Git HEAD/交付回复给出，不在自身文件内自引用。

本地新分支codex/paired-baseline-weight-check-v1。服务端checkout仍为c68a3011a74978cba5d70475392f03d7fdb83ba7，没有切分支/重置；实际执行已提交脚本的隔离副本，hash与本地执行源一致。主模型、训练、协议、冻结30清单、历史记录没有更改；原未跟踪GPU验收及baseline_identity文件保留。

## 边界、交付与唯一后续

本轮通过只证明下载文件与公开构建的结构和状态完整一致。没有验证输入输出数值、分割准确性、灰度复制语义、SAR域适配、共同界面覆盖或几何共址；类别语义依据上轮配套源码，不由张量形状新推定。0号仍保留，不删除后重新argmax。

唯一后续是**另行授权固定前2对、零更新接口冒烟**，不是直接跑30对或纠偏。未获该授权，本轮到此停止；不追加教师搜索、Mix5追查或训练。无需用户再次手工下载这两文件。

```text
真实图像像素读取：0
真实教师推理：0
纠偏实验：0
参数更新：0
权重下载：2（约164.1MB；另外复制到服务器）
数据集下载：0
```

报告与summary为入口；*_inspection_v2.json含完整张量清单；*_strict_load_v2.json含全部加载SHA及BN键；download_receipts和storage_receipt记录存储身份；环境快照/lock/日志与首次失败产物一并保留。复核方法见REPRODUCE_zh.md，文件SHA见manifest.json。
