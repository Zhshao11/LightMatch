# 固定配方训练 v1：开训前阻塞报告

状态：**按本轮任务第四节要求，开训前停止。** 本轮没有真实图像读取、反向、optimizer.step、训练任务或测试预测，未使用历史/GPU合成更新权重。

## 已核验

本地和zzvr HEAD均为指定参考提交 `7207cac4cd78cdd4f21f32e2c3f47def77259f80`，没有后续源码差异。保留已有未跟踪GPU验收目录与baseline_identity.json；不覆盖、不自动提交。已在本地新建`codex/foundation-train-v1`，本次只保存预检证据。

指定JSON定位成功，与protocols/module_v3.json字节一致，SHA256 `dca2457eb0fc0324eb6fc729dd6eb3286a59cf51523cc6c874c9dcd05131a259`；完整父plan哈希符合JSON。1500/176/316角色的canonical哈希、372/44/78父图组、evaluation_instances哈希均通过元数据核验。没有pair ID、已知父图或模态内容hash的跨角色交叉；原始地理scene身份仍无法证明。没有重新划分或扩大训练池。

唯一选点指标为独立probe RMSE严格<5px的SR@5，以完整176个module_val样本为分母，失败计入、并列保留较早epoch。模型输入为单图image_valid，名义监督和公共评价各使用独立reference支持；optical→SAR_aug、256灰度/255、xy及公共仿射后端保持冻结协议。八指标核心未改。

seed2026重新随机初始化、30epoch和新AdamW配方是本轮明确授权，并非缺少定义。本次未提前创建step0或假定现有合成更新权重可复用。

## 已复现的实质冲突

现有基座只支持**实际batch1**，既有有效batch4由四次单对前向/反向累积实现。服务器仅用合成全零张量验证：

```text
image0/image1: [4,1,256,256]
ValueError: Expected one finite grayscale [1,1,H,W] in [0,1], sides >=16
```

不能只改DataLoader或删除入口检查：

- `models/matcher.py:19`要求batch/channel=(1,1)，mask也限定batch1。
- `models/context/simple.py:15`用`[0]`取第一对特征，直接放开入口会丢掉其他三对。
- `geometry.py:27`明确限定局部采样batch1。
- 粗匹配和候选窗口没有batch维/索引，旧training.py逐样本反向是梯度累积，不满足本轮实际batch4。

真正batch4需要明确适配batch维、同批骨干/BN统计、逐对粗相关/候选/局部采样及保持每对损失归一化，不能把四次单对循环包装成“实际batch4”。

本轮任务第四节明确要求“发现与本配方实质冲突时，开训前停止报告”。因此本次不自行改变batch或偷偷采用累积，也不在冲突未说明时扩展已审模型接口后开训。继续前需解决真实batch4工程适配的范围，保持网络层、损失公式和候选规则不变，并先验收batch隔离/BN与损失分母。

## 未执行及产物

`preflight.json`保存服务器代码身份、实际batch4报错、完整元数据审核、设备与磁盘快照。检查时GPU4…7无compute进程，磁盘约2.1TiB可用，资源不是此次阻塞原因，也不据此预约设备。

`run_plan.json`明确标记`blocked_not_frozen_not_executable`，不是已批准可执行的冻结运行计划。按已核验1500训练对/实际batch4推算S=375、W=375、T=11250、每epoch尾部丢弃0；这些仅为未执行计划值。LR实现和端点单元测试尚未开展。

未保存step0、best/last、epoch状态，未生成evaluation_lock、训练曲线、测试结果或八指标表。没有任何真实训练/验证/测试图像访问或后台任务。源码、原配置、冻结协议和历史交付保持原样。本次报告提交仅保存预检证据，不能伪装为实际训练执行版本。
