# 组件复用审计

## 来源身份与许可

服务器来源：`/mnt/sda/zhushihao/registration_benchmark_os8044_v1/third_party/EfficientLoFTR`。外层和内层均没有.git，不能证明干净工作区，不能将来源声明当作本次验证过的Git commit。`source_snapshot.json`声明来自zju3dv/EfficientLoFTR main zip，commit `07e9c1401e71e9c556b1fda9d86d060af36ba176`，归档SHA256 `6b52a9d7eee7b88b01d0dd0b335c56fcbccb3b22d983a674636249ea166b3e42`。本轮对实际审计文件逐个SHA256，见 `protocols/eloftr_source_audit.json`，以实际文件hash作为复用身份。

实际根许可证是 **Project Registration License (PRL) v1.0**，不是默认假定MIT。其文字允许学术研究/教育/个人用途免登记，实体项目用途要求登记，随复制件保留许可证。repvgg.py文件头另声明原始RepVGG MIT来源；此轮保留两项原始声明，不对其兼容性做法律认证。许可证全文保存在骨干目录，非学术使用前需核对适用条款。

|原文件|实际范围|接入/修改理由|
|---|---|---|
|src/loftr/backbone/repvgg.py|原文件完整vendoring，运行只调用RepVGGBlock|原文件字节不改；LightMatch adapter新建3块24/48/96通道，替代原深骨干；融合方法用于独立回归测试|
|LICENSE|原样复制|保留根版权和限制|
|backbone.py、backbone/__init__.py|只审计，不复用|原接口返回x1/x2/c为64/128/256、stride2/4/8；不直接使用原深度2/4/14|
|loftr.py|只审计，不复用|原同尺寸双侧拼接共享BN、原完整主流程不适合作为独立方法|
|loftr_module/transformer.py|只审计，不复用|原四组self/cross和聚合RoPE；v0自行实现一层普通cross context|
|utils/coarse_matching.py|只审计，不复用|原dual softmax/MNN及训练GT填充；v0新增独立dustbin、稳定预算选择，GT采样留在loss端|
|loftr_module/fine_preprocess.py|只审计，不复用|原inter_fpn先全图融合s8/s4/s2并上采样s1，再unfold选窗；不能将其声称候选后增强|
|utils/fine_matching.py|只审计，不复用|原局部双相关及3×3二阶段读出；v0用固定source anchor与局部target期望|
|utils/supervision.py、src/losses/loftr_loss.py|只审计，不复用|原深度/相机几何与focal标签不匹配本仿射代理协议，重新建立双向多正/ignore/dustbin与局部监督|
|src/config/default.py|只审计，不复用|确认原stride、通道、窗口和匹配配置，未继承旧阈值/旧训练禁令|

## 训练态、部署态及依赖

RepVGG训练块为3×3+BN和1×1+BN，可选identity BN分支；当前LightMatch逐层改变通道/stride，不产生identity分支。deploy为融合单3×3含bias卷积。融合回归测试验证独立原块的eval数值一致，但LightMatch当前交付固定未融合形态；未生成融合LightMatch或混用未融合参数和融合速度。

原完整工程依赖老版Lightning、Kornia、einops、yacs、ray等，未整体迁移。复用文件实际导入torch、numpy、copy、loguru；LightMatch另需OpenCV，标准unittest无需pytest。保留文件内未调用的旧factory/分类forward，不将其作为LightMatch入口。长期运行不添加其他实验工程的可变sys.path，不需要安装ELoFTR本体。

输入灰度1通道，本协议uint8/255，RepVGG无额外均值方差要求；随机默认初始化，未加载历史训练checkpoint、公开预训练或任何大型下载。代码来源与权重来源分开记录：本次weight_reuse=false。原工程README提及的公开权重链接不构成LightMatch权重来源；历史权重训练曝光不明，均不自动复用。
