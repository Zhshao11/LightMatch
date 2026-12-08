# 五输出SAR权重类别证据链

结论：**五通道维度已确认，五通道类别顺序与unknown训练/推理合同仍未确认。** 本轮追溯了作者仓库当前公开main可达的全部6个提交及全部14份Python源文件，没有找到能把已下载文件SHA绑定到明确五类训练版本的证据。不猜顺序，不修改已有权重或训练代码。原实验保持`BLOCKED_TEACHER`。

## 锁定文件

|项目|已核实事实|
|---|---|
|发布位置|作者仓库[README第6—10行](https://github.com/fudanxu/FUSAR-Map/blob/dfa658b6cb9a01f5d189486555eead80dbc35bcb/README.md#L6-L10)指向FUSAR-Map任务分享，区别于另一个2020GaofenChallenge分享|
|来源URL|https://pan.baidu.com/s/1c9Pd_6UuwImG_s3jX04gEQ ，公开提取码elif|
|指定文件|deeplabv3_val_acc_5.hdf5；在查看输出/纠偏成绩前选定，不比较其他checkpoint|
|文件SHA256|`395f3a7dafabff83c79ba472cb42eb5df5c4a6656ce8c3d970bbfa9cc57ea152`|
|字节数|166,083,008|
|本地工程副本|`/Users/shihao/Documents/ChatGPT/LightMatch/.local/semantic_teacher_weights_v1/deeplabv3_val_acc_5.hdf5`|
|服务器副本|`/mnt/sda/zhushihao/LightMatch/.local/semantic_teacher_weights_v1/deeplabv3_val_acc_5.hdf5`|
|既有静态检查|首层kernel `[3,3,3,32]`，`custom_logits_semantic` kernel `[1,1,256,5]`、bias `[5]`；732张量均有限；根属性backend=tensorflow、keras_version=2.2.4-tf|
|没有的元数据|model_config、training_config、optimizer_weights、类别名称/顺序表均不存在|
|身份限制|文件接收时三副本SHA一致；没有作者独立全SHA可比对，不冒称作者签名认证|

上述内容来自上一交付`59bde5fc7eb26a0888ad9f2e6d726befaa1a4913`的`teacher_audit/weight_static_20261208/receipt.json`、`hdf5_inventory.json`。本轮复用已有结果，没有新下载或重新加载模型。

架构候选为作者Xception系DeepLabv3+。公开factory允许`classes=5`，但默认训练入口是4类；可以生成5输出图不等于找到了训练这份文件的确切图和配置。尚未执行严格全层加载测试。

## 历史版本范围

官方性沿用作者项目页→代码仓库、仓库→项目页及论文DOI的对应证据，非搜索排名。读取仓库为https://github.com/fudanxu/FUSAR-Map ，当前HEAD `dfa658b6cb9a01f5d189486555eead80dbc35bcb`。通过`blob:none`、`no-checkout`获取Git提交/树，随后只读取Python源码blob；未读取仓库里的示例TIFF、PDF、XLSX或数据集图像。详细提交列表、源码SHA与行数在`public_history.json`。

|提交|作者时间|核查意义|
|---|---|---|
|c17bf3007cb3969af4cb7550c7ecbca66bf7cac2|2021-03-02 10:25 +08|初始化|
|7d763f614d1909d303724287f64b3574546857c9|2021-03-02 13:27 +08|首次加入全部9份Model/FUSAR-Map Python文件|
|7ed80ba671494aef288a1361eb8311920663add2|2021-03-02 13:29 +08|其他文件/说明上传，不修改上述FUSAR源码|
|1c33a5c4d927ccddc25d875b2a10bfa315e1b760|2021-03-02 13:30 +08|其他上传，不修改上述FUSAR源码|
|4239e41ba027d72fcc0cf720508a991ded528dd9|2021-03-06 10:32 +08|其他上传，不修改上述FUSAR源码|
|dfa658b6cb9a01f5d189486555eead80dbc35bcb|2025-04-29 11:44 +08|README增加GoogleDrive数据链接，不修改上述FUSAR源码|

`git diff 7d763f... dfa658b... -- Model/FUSAR-Map`为空；没有公开Git tag。核查范围是当前公开main的可达历史，不包含不可达/已删除/私有历史。分享目录时间和`_5`文件名都不能绑定训练版本；本轮没有找到与具体HDF5全SHA对应的发布标签或训练记录。

## 标签→通道链路：哪里可证，哪里断开

1. **原始标签定义**：作者[项目页](https://shixianzheng.github.io/FUSAR-Map/)说明红 `[255,0,0]` building、绿 `[0,255,0]` vegetation、蓝 `[0,0,255]` water、黄 `[255,255,0]` road、黑 `[0,0,0]` undetermined/unknown。调色板只是数据集标签定义，不是这份权重的输出顺序证明。
2. **读取与重编码**：[DeepLab四类训练源码第28—44、58—88行](https://github.com/fudanxu/FUSAR-Map/blob/7d763f614d1909d303724287f64b3574546857c9/Model/FUSAR-Map/deeplab_whole.py#L28-L88)用Keras读取RGB标签，再逐通道颜色比较。活动代码向0/1/2/3通道写building/vegetation/water/other；`other=road+bare_land`，第五通道赋值处是**注释**。
3. **四类代码内部问题**：相加发生在逐通道比较结果上，红/绿颜色的末目标位也可能为1。纯代码算术得到红`[1,0,0,1]`、绿`[0,1,0,1]`、蓝`[0,0,1,0]`、黄/黑`[0,0,0,1]`。这不是干净互斥标签，不自行修正后继续解释旧权重。
4. **训练目标与损失**：[同文件第91—120行](https://github.com/fudanxu/FUSAR-Map/blob/7d763f614d1909d303724287f64b3574546857c9/Model/FUSAR-Map/deeplab_whole.py#L91-L120)活动代码`classes=4`、categorical_crossentropy；没有独立ignore_index、reduce_zero_label或按unknown屏蔽的sample_weight。**只能据此描述该四类源码**中black并入末目标且正常参与损失，不能据此断言五输出文件也如此训练。
5. **分割头**：[factory第186—204行](https://github.com/fudanxu/FUSAR-Map/blob/7d763f614d1909d303724287f64b3574546857c9/Model/FUSAR-Map/deeplab_weights_xception_65.py#L186-L204)参数化Conv2D(classes)，内部bilinear resize `align_corners=True`后softmax。已下载HDF5的head形状可证明5输出，但不能补全上面缺失的五类训练配置。
6. **官方推理**：[DeepLab测试第18、43—78行](https://github.com/fudanxu/FUSAR-Map/blob/7d763f614d1909d303724287f64b3574546857c9/Model/FUSAR-Map/deeplab_256_test.py#L18-L78)默认4类、加载无`_5`的val_acc文件、全通道argmax输出ID，再保存MAT，没有专门unknown掩码或五通道图例。**不是已确认对应下载文件的推理脚本**。

### 其他源码为什么不能补空白

- [U-Net第28—41行](https://github.com/fudanxu/FUSAR-Map/blob/7d763f614d1909d303724287f64b3574546857c9/Model/FUSAR-Map/Unet_whole.py#L28-L41)把black并入vegetation，与DeepLab不同，且第五标签仍是注释；不能借其类别顺序解释DeepLab HDF5。
- [SegNet测试第21、60—63行](https://github.com/fudanxu/FUSAR-Map/blob/7d763f614d1909d303724287f64b3574546857c9/Model/FUSAR-Map/segnet_256_test.py#L21-L63)虽声明num_class默认5，实际调用`segnet(4)`并加载另一SegNet权重；不是五类DeepLab绑定。
- [GaofenChallenge训练第53—62、173—189行](https://github.com/fudanxu/FUSAR-Map/blob/7d763f614d1909d303724287f64b3574546857c9/Model/2020%20Gaofen%20Challenge/train.py#L53-L62)有标签减一和one_hot，但它是另一任务、活动head为7类；其调色板和后处理也不同。不能把减一/ignore语义移植到FUSAR文件。
- factory里的`classes=9`默认值或任意classes参数，不是五类训练证据；源码注释出现5也不是证据。

## 必交类别表：未知保留为未知

|输出通道|训练目标ID|原始标签值|类别含义|unknown/ignore关系|对应版本与证据|
|---:|---|---|---|---|---|
|0|UNKNOWN|UNKNOWN|UNKNOWN|未确认|仅HDF5位置0可证；无匹配训练版本|
|1|UNKNOWN|UNKNOWN|UNKNOWN|未确认|同上|
|2|UNKNOWN|UNKNOWN|UNKNOWN|未确认|同上|
|3|UNKNOWN|UNKNOWN|UNKNOWN|未确认|同上|
|4|UNKNOWN|UNKNOWN|UNKNOWN|未确认|HDF5确有第五输出；注释不能证明它是unknown|

表内不写“可能顺序”作为可执行映射。`class_mapping.json`中SAR五行全部null/UNKNOWN，`channel_semantics_verified=false`、`execution_allowed=false`。光学LoveDA七类顺序可由官方dataset代码确认，但与SAR的统一映射没有冻结成可执行版本。

## unknown的五个独立问题

|问题|这份五输出权重的答案|已知的范围/拟议规则|
|---|---|---|
|unknown是不是五个通道之一？|**UNKNOWN**|输出数5不证明其中存在同名类|
|训练时正常参与loss还是被忽略？|**UNKNOWN**|只有公开四类代码可证black混入末类、无独立ignore；不能外推|
|是否等同background、未标注、NoData？|**未确认，不等同处理**|作者用undetermined/unknown；不能因变量名bare_land就称裸地，也不能自动当采集无效域|
|官方五类推理如何处理？|**UNKNOWN**|已读官方四类脚本全argmax，无unknown后处理；缺五类文件绑定|
|本实验拟如何输出标签/掩码？|**先等待身份确认**|确认后对完整通道集合argmax，unknown/不支持类别胜出则label=-1且semantic_valid=false；保留native_class_id及原最大概率，不删unknown、不对剩余通道重新归一化|

最后一项是**实验适配层拟议策略**，不是冒称官方原策略；必须与最终确认的官方合同对照并明确差异。image_valid、几何支持和semantic_valid分开保存；ignore附近不提取地物界面。当前映射未确认时接口直接拒绝，不能“全部映成ignore”后继续跑真实实验制造完成状态。
