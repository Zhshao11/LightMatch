# 审查入口与改动范围

优先阅读REPORT.md的最终结论、DESIGN_IMPLEMENTATION_AUDIT.md的六问题对照、performance_summary.csv与stage_summary.csv，最后核对原始cpu_benchmark_01和acceptance_01记录。历史GPU表仅在historical_claims_preserved.json保留为用户提供记录，不与本轮CPU实验合并。

## 版本关系

- d787a0f完整固化原服务器dirty ProtoTrim实现与三个已改写历史产物副本。
- 0e6e96a进行最小源码修复、定向测试与新计时脚本；2ed7144增加独立测试入口/原v0回归计划，主验收和全部CPU性能执行绑定2ed7144。
- 215fe9f与98a5665仅增强测试反例（及回归脚本float取值detach，不改变模型/loss计算），用独立validation_v2工作树验证；未改正在计时的worktree。
- 计时中遇到512扫描开启融合后的压缩ID顺序差异，c6d533f只改计时控制流：保留失败、跳过该融合配置，不放宽容差，并从已完成记录继续，未改模型、输入或重复次数。
- 最终交付提交包含文档与原始小产物。主模型、loss、两个v1配置与2ed7144逐文件hash相同；代码/产物身份不按最终提交反向改写。

## 最小计算改动

1. distill.py：DINO固定目标尺寸创建、目标网格pos_embed插值、明确唯一mask_token排除、strict=True；教师采样遵守半像素和patch中心。
2. proto_losses.py：两侧supervision support被正确使用；student语义在目标连续坐标双线性取值，移除teacher/student采样点偏差；负载项只修复float负舍入和说明，无新损失/新权重。
3. supervision.py：启用蒸馏时缺外部teacher/images显式失败，关闭时不执行教师。v0路径不变。
4. proto_trim.py：稳定tie排序、bg质心的image-valid支持检查、full_hw元数据、router层数下限保护和准确复杂度注释。没有改原型分配softmax轴、路由层、候选定义或细化。
5. no_scan配置：唯一差异mamba_layers=0；其它值完全相同。

没有新增网络模块、head、teacher参数、数据增强或训练课程。新增测试和脚本是工程验收代码；旧profile_prototrim.py完整保留，不用新结果覆盖其历史含义。v0原架构、协议/指标、候选/LocalRefiner未改，并完成合成权重/输出/loss/grad精确回归。

## 性能记录解读

纯前向关闭diagnostics和hooks，诊断计时为独立pass；内层compression/routing/projection/scan属于context总项，不能相加重算总延迟。候选数可能随模型输出变化，预算保持64；细化对数为K、每侧K窗口、两侧共2K窗口；固定64窗口是另外的微基准，不是替换实际pipeline。CPU shared host的测量顺序/噪声在order_summary.csv逐块保留。

融合后的backbone卷积对应不同BN，可能不再共享同一Parameter对象；参数量应按测量状态报告，训练保持原结构，不以融合结果恢复训练。CPU RSS不是GPU显存，未GPU实测不能宣布GPU收益。全部速度数字仅是合成模型性能，没有配准精度或系统吞吐结论。

## 保护与剩余事项

原服务器main工作区保持原dirty状态，不恢复/覆盖用户已有改动；历史产物先存副本，本轮新输出只写独立worktree。未读真实图像，未访问开发验证/测试数据，未optimizer.step，未安装依赖/下载模型或数据，未新增GPU上下文。

负载损失不区分全token均匀退化、DINO在SAR的语义可靠性、bg质心的真实定位有效性仍是研究限制；本轮没有通过添加新模块“解决”。CPU工程验收通过不等于已有真实精度。GPU全被占用导致GPU合成反向/显存和GPU性能仍未验收；小规模真实训练需先过该资源关口、明确运行入口/预算并另行授权，不会自动开始。
