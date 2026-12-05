# LightMatch v0 架构与训练目标

## 固定参考架构

本模型不包含语义、动态分区、槽位、预算路由或救援分支。上下文接口可替换，当前使用一层32维单头双向 cross attention + FFN，两个方向使用交互前的相同输入。加入显式归一化xy位置投影。有限无效行采用安全softmax，全部无效不产生NaN。

光学和SAR各有独立 RepVGG stem。后两层的3×3、1×1卷积 Parameter 对象共享；BN均值、方差、计数、仿射参数全部独立。共享卷积与共享统计在配置中分列，v0只接受这一种审计配置，其他组合显式报错。两侧分别前向，避免同尺寸拼接隐式混合统计。未执行BN校准或加载任何学习权重。

|阶段|256输入的单侧张量|中心/步长|
|---|---|---|
|stem/cache|1×24×128×128|0+2i|
|middle|1×48×64×64|0+4i|
|coarse|1×96×32×32|0+8i|
|context/correlation descriptor|1024×32|原coarse中心|
|global scores|1024×1024|低分辨率全局搜索|
|sampled local windows|每侧K×24×9×9|fine网格步长2，中心coarse坐标|
|enhanced local windows|每侧K×32×9×9|K≤64，两个3×3卷积+GELU|
|local score map|K×81|源窗口中心query对目标81个位置|

输出的 features 字段含实际各层尺寸、通道、步长、中心偏置、细缓存、粗特征、粗网格和有效掩码。全图仅计算浅层s2细缓存，中深层仅服务粗路径；局部CNN在采样后执行。hook测试验证每侧CNN输入数量严格为K，K=0时无调用。`enhanced_shape`记录总窗口规模2K×24×9×9；两个方向分开调用CNN，不将整幅图送入该模块。

## 候选与精定位

粗描述符L2归一化，`Lij=cos(ai,bj)/0.1`。逐行和逐列各添加共享可学习dustbin logit，双向概率乘积作为粗置信度。无效中心对应的logit屏蔽。候选需双向argmax一致、两方向概率均严格高于dustbin，且置信度≥1e-5。并列argmax使用最小索引；稳定降序排序，以源索引、目标索引的行优先顺序打破分数并列，截断64。每个源/目标最多一个候选，天然去重。没有GT补充推理候选。

候选窗口9×9，目标搜索范围为粗中心±8输入像素，每个采样步长2。边界零填充，关联位置还需图像支持有效；不允许扩大成全图搜索。source坐标固定为coarse中心，target为局部softmax概率对有效位置的期望，置信度为粗置信度×局部最大概率。期望点若落在无效孔洞则valid=false。保留候选来源与valid标记，空匹配状态为all_invalid/no_valid_matches，几何失败另由独立核心返回。

`forward(image0,image1,mask0,mask1,frame0,frame1,diagnostics)`只接受图像和预处理元数据，不接收reference或配对监督。必要掩膜是单图输入支持，不是成对标签。identity frame是明确表示未做预处理；调用者若缩放、裁剪或填充必须传Frame(original_hw,P)。xy均为零基整数像素中心。卷积padding=1,kernel=3的采样中心为stride*i，不引入统一半像素。坐标回映射`P^-1`，变换恢复`P1^-1 Tin P0`。OpenCV resize若使用必须登记`(x+.5)*scale-.5`偏移。

采样用显式双线性gather，按零边界处理；这样可避开CUDA grid_sample缺少确定性backward的问题。CUDA路径本轮是否实测见报告，不能从CPU测试推断GPU数值一致。

## 监督与损失

训练只使用JSON的在线仿射：SAR_original→SAR_aug；在名义已配准假设下用于optical→SAR_aug。先依完整8044置乱并编号，再过滤1500成员，token仍为epoch×8044+完整位置。随机序列与矩阵组合严格按JSON实现。几何投影、共同可见与可靠性分开登记：source_valid是源支持，covisible是其投影进入有效目标支持；`reliability=nominal_reference_support_only`明确表示代理监督，真实跨模态物理可靠性没有逐点标注，不能声称已验证。下述6/10px和2px系数由本实现提出并冻结，仍需code review，并非JSON规定或已调优结果。

对双向每个有效粗中心，投影距离≤6输入px的目标中心作为多正样本，6<d≤10px为忽略带，d>10px为负样本。共同可见但没有任何有效正网格的行忽略；源有效但投影在目标支持之外的行监督dustbin。反向使用矩阵逆，半径单位为该方向目标图输入像素。原256输入时即原像素。

设每行有效集合含未忽略负样本、多正样本和dustbin，q为正样本均匀概率，未匹配时q在dustbin为1：

`Lc = -Σ_(双向有效行r) Σ_j q_rj log softmax(L_rj) / max(N_c,1)`。

N_c为双向被监督行数，不是N×M；忽略行和忽略带不产生标签梯度。dustbin可学习。无监督时分子为与计算图相连的0。

细标签的源锚点必须有效，其仿射目标必须在目标支持内且在当前局部窗口闭范围内；窗口外直接忽略，不裁剪到边缘。局部目标分布`qj ∝ exp(-||yj-yGT||²/(2×2²)) × valid_j`，在有效窗口位置归一化。每个有效目标损失：

`lf = -Σ_j qj log pj + (SmoothL1_beta=2px(xhat-xGT)+SmoothL1_beta=2px(yhat-yGT))/2`。

CE无量纲，SmoothL1以输入目标像素计，按2坐标均值；两项系数均1。`Lf=Σlf/max(N_f,1)`，其中N_f是所有有效native与辅助训练窗口目标总数。`L=1×Lc+1×Lf`。SmoothL1只是对名义残余误差更温和，不能把名义参考升级为精确真值。

训练单独构造最多16个GT辅助窗口，按正样本网格行优先截取，来源在日志标为training_only。辅助分支只在loss模块调用，不改变forward返回的推理ids、候选召回或评价。native和辅助可能覆盖同一位置，这是明确的训练采样权重，不在推理中合并GT候选。离散argmax/索引不传梯度；粗模块通过Lc训练，fine CNN通过Lf训练；细缓存收到局部采样的梯度，不声称梯度穿过硬候选索引。

AdamW lr=3e-4, weight_decay=.01，常数LR调度，FP32，microbatch=1，effective batch=4；尾批按实际分母，不drop。非有限loss或梯度立即失败，不跳过。checkpoint含模型/优化器/调度器、Python/NumPy/Torch/CUDA RNG、epoch、完整父游标、呈现计数和best SR。仅在累积边界保存，accumulation=0；不支持带未保存梯度的中途恢复。校验源码树、配置、协议、数据身份和权重state哈希。2轮预算的future训练入口已实现但本轮不执行，validation SR@5并列保留早者，test保持封存。

## 未来语义接口

SemanticPacket区分class_distribution/embedding、image_valid、semantic_available、reliability，绑定grid/sample/modality/preprocessing/semantic_space身份并可validate。SemanticProvider和ContextProvider是替换契约。默认无provider、无教师、无缓存依赖；enabled=true当前报错。仅合成packet单元检查，不提供真实语义学生、教师软标签生成、蒸馏或语义槽位实现，也不宣称跨模态语义已对齐。
