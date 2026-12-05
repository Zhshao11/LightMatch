# 真实训练前审查修复说明

完整结果、逐案例数量、掩码审计、测试与限制见[当前报告](../outputs/pretrain_review_v1/REPORT.md)。本文件说明调用变化。

## 调用链

1. 数据生成按指定JSON warp SAR；生成矩阵和参考支持保留在监督/评价侧。
2. sample显式区分image_valid_mask、supervision_support_mask、evaluation_support_mask；当前256栅格image_valid全true，不按黑色像素猜无效区域。
3. `prediction_inputs(sample,device)`只返回image0/1、image_valid_mask0/1，供LightMatch.forward。旧mask0/1关键字不再接受。
4. `training_loss(...,sampling_identity={seed,pair_id,presentation_token},supervision_support_masks=...)`显式提供监督侧信息；其GT辅助只返回训练日志，不改变原生推理ids。
5. 训练辅助在4×4空间格中无放回选唯一源，再为每源选1个正目标；最多16，不重复补满。训练种子绑定完整父流token，不是过滤rank，不消耗全局RNG。
6. 评价仍按原核心把evaluation_support用于公共匹配过滤和独立探针。它是共同协议条件，不是无先验部署声明；未来对照须统一此条件和网络输入掩码条件。
7. 资源用ResourcePair分别存图像有效与评价支持；prepare_image_pair只取图像有效，核心公共过滤的兼容mask属性只取评价支持。模块8bundle校验清单/保存实例哈希和支持，禁止旧含混InferencePair直接作为正式module8输入。

## 训练日志

training.jsonl逐呈现记录native_path和auxiliary_path的总窗口、有效目标与比例、各自loss、源唯一数/重复比例、4×4占据格及空间范围；native另分窗内/窗外local_score、最终confidence。几何审计另保留每源正边数、ignore/dustbin比例及可见但无正目标行。诊断基于名义几何，不回写推理或用于本轮调参。

## 边界与恢复

只有粗拒配和局部支持检查。source固定s8，target连续修正；窗外不作为坐标标签，也未学局部拒配。均匀或双峰分布能产生错误中间坐标，报告有8px误差的可手算案例。保持6/10px、sigma2px和beta2px，不做搜索。

正式入口与合成等价测试共享train_presentations循环。只在累积边界、梯度已清空时原子保存checkpoint，恢复模型/优化器/调度器、父游标及实际使用的RNG。CPU保存不触碰CUDA RNG。已验证同环境CPU合成连续与恢复严格相等；不延伸为GPU、跨环境或真实长程恢复声明。

资源阶段按本轮意见固定为模块8实例工程proxy；24对留完整对比。只核查metadata，原JSON enabled=false未改。GPU合成检查不依赖真实资源轨道，但当前所有设备被占用，未运行GPU计算。真实训练和验证图像本轮均未加载。许可证按用户要求暂不处理。
