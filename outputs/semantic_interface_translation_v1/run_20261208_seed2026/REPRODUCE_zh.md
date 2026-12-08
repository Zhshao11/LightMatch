# 复现：独立语义界面平移诊断（教师阻塞交付）

工程服务器：`/mnt/sda/zhushihao/LightMatch`；本地镜像：`/Users/shihao/Documents/ChatGPT/LightMatch`。分支`codex/semantic-interface-translation-v1`。执行提交`96107383a218768d5b30941ae7d88bc0d5cb499e`。最终交付提交只增加输出文档，不改变通用求解核心。

## 环境

复用 `/home/zzvr/miniconda3/envs/compared/bin/python`，Python3.10.20、NumPy2.2.6、SciPy1.15.3、PyYAML6.0.3，以及已有OpenCV/Matplotlib。未安装依赖、未下载模型、未启动GPU或任何参数更新。不要运行原train.py、foundation_train30.py或会执行参数更新的历史测试套件来复现本任务。

## 运行顺序

先核对工作区/教师证据/坐标，再运行限定新测试。以下仅使用临时合成图和元数据，没有DATASET_ROOT要求：

```bash
cd /mnt/sda/zhushihao/LightMatch
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
PYTHON=/home/zzvr/miniconda3/envs/compared/bin/python
$PYTHON -m unittest discover -s tests -p test_semantic_translation.py -v
# 独立新输出目录；存在时拒绝覆盖：
$PYTHON scripts/semantic_interface_translation.py --run-id replay_metadata_only
```

正式交付运行ID为run_20261208_seed2026，不能重复覆盖。入口先运行13项合成/隔离测试，关键失败时标记BLOCKED_TESTS，不冻结后续真实流程。通过后按seed2026抽取训练30元数据、写sample_manifest、保留真实access_log为空，写BLOCKED_TEACHER状态及空真实结果表。合成演示仅写tests/和figures/，不计入真实CSV。程序有意没有允许跳过教师检查运行真实图片的CLI选项。

如执行提交checkout和最终文档交付checkout不同，run_identity应明确实际源码执行commit；不把历史run_identity的SHA静默替换为当前HEAD。

## 通用核心使用方式

`common_labels`映射共同类别，未知ignore；`restore_labels`按已审计预处理矩阵恢复类别到实验坐标；`freeze_pair`只取双侧共同类别对并冻结完整轮廓/空间查询；`run_pair`执行固定25扰动与三组；`aggregate_trials`先方向→逐对再跨对汇总。它们仅接收标签与矩阵，不认证上游教师。无共同界面返回NO_COMMON_INTERFACE，并应在真实coverage的30分母中保留；只有一个共同类别对必须单列。

核心不调用训练优化器；SciPy的二维数值优化仅更改临时几何向量u，不更新任何模型参数。每次Powell调用预算≤300，终止/失败状态和nfev保留，不以GT挑选结果。不同solver状态不等于删除试验。

## 继续真实实验前仍缺的内容

需先提供并审计两侧独立像素级地物分割教师的任务权重来源/版本/哈希/许可/训练数据、当前图像通道/范围/归一化兼容性及共同类别映射。不能只把配置status改为READY：本交付没有未经验证的教师适配器。新教师方案必须在看到30对纠偏结果之前确定，不能训练新教师或用几何投影转移光学标签来填补SAR标签。

当前无任何真实预测缓存或真实图可视化；图中SYNTHETIC标识不得去除。任何真实实施仍只允许现有冻结30对，使用Train30Access单侧读图并审计日志，不读176/316开发测试图像。

## 文件与含义

- `config.yaml`：首轮全部数值、查询/距离/求解/评价/展示规则；参数是诊断配置，未做最优性搜索。
- `sample_manifest.json`：固定30的完整行、PCG64抽样索引、记录规范哈希；是元数据，没有图像。
- `teacher_manifest.json`：不合格现有权重与官方候选证据、缺口、selected=null。
- `coordinate_audit.md`：真实loader方向、名义几何与像素中心、resize/crop/pad矩阵及插值误差。
- `tests/tests.json/log`、`tests/test_semantic_translation.py`：验收结果与源码快照。推荐从工程根目录运行原tests位置；输出副本可在显式`PYTHONPATH=$PWD/src`下单独运行。
- `results_per_trial.csv`、`results_per_pair.csv`：仅表头，没有真实试验行。
- `coverage.csv`：30条均BLOCKED_TEACHER；空界面统计表示未知，不能当覆盖率0。
- `tests/synthetic_demonstration.json`、`figures/synthetic_engineering.png`：固定工程演示，无真实语义证据。
- `access_log.jsonl`、`access_audit.json`：真实图像读0；单元测试仅在临时目录访问合成fixture。
- `baseline_protection.json`：保护文件diff为空、历史97文件SHA一致；`run_identity.json`和`manifest.json`绑定执行与产物身份。
