# 审查入口

审查范围：基于 `4b685c25f768515b9971cc327141899c161aa9c6` 的未融合ProtoTrim，教师显式关闭，路由2层；新增256²实际batch4完整loss合成GPU验收，不修改模型或真实训练入口。

## 源码

唯一新增执行脚本：`scripts/accept_prototrim_gpu_training.py`。

- `prepare`：拒绝覆盖输出与脏工作区；核对55份源码／配置／协议与前次交付逐字节一致；固定六例／六步预算和GPU UUID。
- `frozen_config`：只共同关闭教师和蒸馏权重，扫描开关为唯一配置间结构差异；两个配置均保留router=2。
- `run_all`：按fixture与开关运行六个新子进程，每例启动前检查指定GPU无其他计算进程，首个失败即停。
- `case_run`：原始CPU初始化、严格共享初态、纯合成图像和独立支持掩码；实际batch4 backbone hook；调用未修改的完整`training_loss`；反向；按路径核验梯度；一次AdamW更新；检查状态有限和参数变化。
- `snapshot`：在CUDA模型／输入分配前重置峰值，记录到AdamW延迟状态分配之后的allocated/reserved。
- 边界：全无效样例允许零／未使用梯度；原型正交正则及weight decay行为如实记录，不把它当正常学习。

执行提交：`56467aec431b545731185614b6e70b30b1f56e6e`。与前次交付相比，`src/`、`configs/`、`protocols/`内容无变化。本轮未运行会写历史目录的旧全量测试脚本；新增六项实际GPU端到端检查就是本轮针对性验收。没有新增模型层、损失或候选规则。

## 证据顺序

1. `REPORT.md` 与 `results.csv`：总览、显存口径、边界和不外推的范围。
2. `run_20261209_v2/run_plan.json`：开跑前绑定执行提交、全量配置身份、GPU、精度、种子、六步上限。
3. `run_20261209_v2/config_scan_{1,0}.json`：除`context.mamba_layers`外一致，原始配置文件未改。
4. `run_20261209_v2/<case>/result.json`：初始／最终状态、合成输入、配置哈希；实际backbone调用；完整loss、分路径梯度和分阶段显存。
5. 同目录 `loss_details.json`：每对粗sum/count、细原生／辅助sum/count、匹配性、原型及蒸馏零值；sample_id逐对保留。
6. 同目录 `parameters.json`、`buffers.json`：逐参数是否有梯度／非零、梯度范数、实际更新幅度、BN状态变化。
7. 同目录 `resource_before.json`／`resource_after.json`、`progress.json`：资源保护与实际执行阶段。
8. `postflight_identity.json`：CPU重新读取6份保存状态后核对哈希和每参数Adam step=1，55份运行文件未变、原始15份脏文件未变。
9. `run_20261209/`：第一次脚本身份类型错误的原始失败，不应遗漏或当作一次更新。

机器可读索引`index.json`重复内嵌各例结果，便于独立汇总；不代表重复执行。`elapsed_full_case_seconds`含同步／检查／保存开销，**不用于推理或训练速度比较**。

## 剩余边界

GPU合成门槛通过，不证明真实模态下语义可靠性、匹配精度、训练收敛或教师开启可行。没有512训练显存证据，没有融合形态验收，也没有选定真实训练的扫描设置。真实训练计划需要另行冻结；测试316对保持封存。

所有`isolated_state.pt`为隔离合成一步产物，只在服务器保存；不得拿来作原始训练初始化。没有大权重／数据进入Git。
