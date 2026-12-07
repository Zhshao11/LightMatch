# Batch1原损失与实际批处理归约

本次依据预检提交中的`losses/supervision.py`与`training.py`现有公式。旧训练循环将每对归一化后的loss除以group长度再backward，唯一可溯源的batch推广是**对实际样本的逐对目标求算术平均**。不将其改成全batch监督项加权，不剔除困难/真实空监督样本。

## 单对原始项

以实际pair b为单位，source固定coarse中心，名义仿射为A_b。

### 粗项

沿原direction_labels规则：图像/监督有效、前向/反向投影及共同可见；d≤6px多正，6<d≤10px忽略，d>10px负；不可见但源有效用dustbin，可见却无有效正网格则忽略该行。正样本权重在该行均分，softmax仍只在未忽略项和dustbin上归一化。

`S_c,b = Σ_(两方向可监督行r) -Σ_j q_rj log p_rj`

`N_c,b = 两方向实际可监督行数`

`L_c,b = S_c,b / max(N_c,b,1)`。

空监督时S=0（仍与粗图连接），N=0，loss为0；padding/无效行不计N，不向标签伪造正样本。日志`reduction.coarse_sum/coarse_count`现在直接暴露原sum/count，不改变运算。

### 单条细路径

native或auxiliary分别记t。源有效、名义目标有效且在原9×9窗口闭范围内，soft标签有效质量>0时该窗口才进入监督。**本轮未将观测接口更严格的grid-support指标替换成训练标签**；fine_target_geometry、sigma、beta规则全部保留。

`q_j ∝ exp(-||y_j-y_GT||²/(2*2²)) × label_support_j`，在局部有效位置归一化。

`ell_f = -Σ_j q_j log p_j + [SmoothL1_beta2(xhat-xGT)+SmoothL1_beta2(yhat-yGT)]/2`

`S_f,b,t = Σ_有效窗口 ell_f`，`N_f,b,t = 实际有效窗口数`，`L_f,b,t = S_f,b,t/max(N_f,b,t,1)`。

CE无量纲，SmoothL1按输入目标像素，x/y取均值。没有候选/有效目标则S=0,N=0,L=0；窗外真值忽略，不裁边。新增return_sum只把原sum/count暴露给日志；默认返回mean/count保持旧接口和旧mean算术。

### 同对native和auxiliary

沿原实现：

`L_f,b = (N_f,b,native*L_f,b,native + N_f,b,aux*L_f,b,aux) / max(N_f,b,native+N_f,b,aux,1)`。

两条路径在同对内部按有效目标数结合，保持原公式与native/aux采样权重。记录各自真实S/N，不在批维混合辅助索引。

`L_b = 1*L_c,b + 1*L_f,b`，权重仍读取原config，当前均1。

## 实际batch归约

`L_batch = Σ_(b=0..B-1) L_b / B`。

一次批forward构建整个loss，一次backward，不是B次单对梯度累积。损失内部允许对变长/不同监督数的pair循环，这是原逐对定义的直接推广；不混合其他样本的空间位置或标签。

不同样本N_c或N_f不同，不改成`Σ_b S_b / Σ_b N_b`。这会重新加权样本，偏向监督点更多的pair，已明确禁止。

### 空样本与padding的精确含义

- 没有添加窗口padding；变长列表里的无效采样点和测试构造的额外全无效窗口不进入监督count，所以不会稀释有效**单对分项**。手算测试给细路径加一个全无效窗口后mean、sum和count完全不变。
- batch没有伪造padding样本；drop_last=True时尾部不满B不进入模型，不能用全零假样本补齐。
- 若实际输入的一对本身全空监督，原实现定义该真实pair的L_b=0，但它仍占B中的一个位置。这可能降低整批算术平均值，是旧训练目标原本的行为，不是padding泄漏；**没有为了“去稀释”而静默改成除以非空pair数**。日志明确记录real_empty_supervision_pairs，避免将该批当全部有效监督。
- 真正实际batch4中的无效/全零raster仍按原BN行为影响训练态统计，本轮不冻结BN或排除该行。

## 手算与回归

`test_batch4.test_05`使用2个源粗点、零logit与dustbin：另一目标落ignore带，双向4行，每行log2，总S=4log2,N=4,L=log2。屏蔽一源/目标后N=2,L仍log2。单细窗口9个均匀logit、预测恰好真值：S=L=log9,N=1；加全无效窗口后S/N/L不变。逐对损失[1,3,0]的批目标是4/3，不是剔除空行后的2，也不是按点数重权。

`test_01`在相同权重/输入/模式下动态加载适配前batch1实现，对比正常输出、coarse_ids、loss、每参数梯度和buffers，严格相等。`test_06`检验实际batch4开关观测后相同loss/每参数梯度/RNG，四模块有效梯度有限；GPU验收进一步比较两次更新后的完整模型/optimizer状态。
