# Batch维度、身份与计算映射

## 输入和骨干

`LightMatch.forward(image0[B,1,H0,W0], image1[B,1,H1,W1], image_valid_mask0[B,H0,W0], image_valid_mask1[B,H1,W1], sample_ids=...)`支持B>=1，至少已测B=1/2/4。每个模态在批内共享张量尺寸；两侧尺寸可不同。B>1必须给长度B、非空、唯一的sample_ids，禁止隐式把行号当数据身份。frame0/1可给共用Frame，也可给长度B的逐样本Frame列表。

骨干每个模态调用一次，输入就是B张图，不是在整个model外循环。stem与trunk原层及共享关系不变：optical/SAR各独立stem和BN，trunk卷积共享；BN保留类型、训练模式、affine及running统计。每侧256输入的批张量是coarse `[B,96,32,32]` 和fine cache `[B,24,128,128]`，有效粗掩码`[B,1024]`（B1保留原`[1024]`接口）。每个模态的BN一次统计跨B和空间，不把模态拼到同一BN。

`split_features`在**整批CNN之后**创建每行的保梯度视图，带batch_index；coarse_xy是每张图内的共同s8网格，没有跨样本拼接位置。每个视图进入现有context/粗关联/局部读出，context仅能看当前图像对的两个序列。

## 候选与局部索引

每对继续调用原GlobalMatcher/select_candidates：相同阈值、双向互选、dustbin拒配、稳定排序和top64；不存在跨batch topK或候选竞争。每对coarse_ids仍是`[K_b,2]`的本地源/目标索引。

原生局部采样读取整批浅层cache，`batch_indices[K_b]`显式填入当前b，`positions[K_b,9,9,2]`仍为原s2采样坐标。sample_map_indexed将`b*H*W`加到gather偏移；没有按窗口复制全特征图。四个角点、零边界和权重计算与旧sample_map相同。相同local ID在不同样本只定位各自的raster。B1保持旧sample_map路径以锁定旧算术。

空候选行返回空逐对输出，K_b=0不调用昂贵局部增强，不占其他样本名额。全部候选为空时聚合字段仍是有确定形状的空Tensor；每个pair仍存在，不能删样本。局部CNN无BN/跨样本统计，变长窗口允许逐样本调用。

训练辅助路径只从相应pair的cache视图采样，视图在split_features时绑定batch_index；每个loss detail及native/auxiliary路径都记录sample_id和batch_index。辅助采样算法/种子token/预算16及正边定义不变，不并入原生输出。

## 输出与安全拆分

|字段|含义|
|---|---|
|B1无sample_ids|保持旧输出字典与旧键，无新增batch字段|
|B1带sample_ids|原逐对字典额外带sample_id和batch_index=0|
|B>1：pair_outputs[b]|完整旧逐对结果字典，加sample_id、batch_index；保留各自features/coarse/fine/observation_capture|
|sample_ids|输入顺序的唯一ID tuple|
|candidate_offsets[B+1]|累计K_b的边界，首0末ΣK_b|
|candidate_batch_indices[ΣK_b]|每行对应的b，空样本在offsets中保留重复边界|
|coarse_ids[ΣK_b,2]|按输入顺序拼接的本地ID，必须联用candidate_batch_indices/offsets|
|source_xy/target_xy/confidence/valid|按同一边界拼接；不是跨pair的几何对应集合|

正常消费优先使用pair_outputs。`pair_outputs(output)`兼容单对/批输出；`batch_prediction_arrays`返回`sample_id→原生valid预测数组`映射。单对prediction_arrays拒绝整个批输出，防止把多对匹配直接交给RANSAC。attach_geometry同时核对记录ID、指定ID和带身份预测的ID。

## 观测和固定窗口

`build_batch_observations`按输出ID顺序逐对连接references[B,3,3]、监督支持[B,H,W]和可选data_identities映射；training_detail的pair_details必须同ID。外部已算监督的原生/辅助detail不会混到另一对，ErrorPool继续按唯一sample_id记误差。forward不新增reference或监督/评价支持参数。

固定窗口使用`fixed_window_batch_diagnostic(model, batch_output, manifests, image_masks)`，FrozenWindows.sample_id选择唯一pair，验证source整数ID/坐标后复用原fine路径；返回同sample_id和batch_index。manifest中相同local window ID可属于不同样本，不冲突；同一样本重复manifest明确拒绝。

## 训练入口

新增`train_actual_batches`：先按既定数据流取得B个sample，collate成实际[B,1,H,W]，一次model.forward、一份批目标、一次loss.backward、一次optimizer.step；没有梯度累积。drop_last在读取不足B的尾部图像前执行并记录丢弃数。训练游标仍含epoch/完整父流位置/呈现数/更新数；返回边界accumulation=0。

scripts/train.py的formal入口已调用此函数；旧train_presentations保留并明确标记为legacy累积路径，只供旧恢复测试，不用于新formal入口。本轮未修改optimizer/LR/epochs配置，没有把旧两轮/旧LR入口假装实现了此前30轮新配方。默认formal开关仍false，本轮不启动正式训练。

训练态BN的batch统计与四次batch1有合理差异，不将其视为串扰；eval才逐对比较。预声明容差见PREDECLARED_TOLERANCES.txt，离散选择始终要求精确一致，不以调阈值修正数值差异。
