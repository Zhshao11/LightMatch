# 复核与复现（只检查点，不读取图像）

本轮所有结果已经存在，不要直接重跑覆盖。查看REPORT.md、summary.json和manifest.json即可核对完整身份。权重不入Git，既有存储位置在download_receipts.json/storage_receipt.json。

执行脚本固定在e91326cbe20ac3c5b4897f4f0e2b62e71e3bac12。仅在新的、获准目录进行复现；不要重新执行官方notebook，因为其中包含真实数据与训练cell。

1. 先查两文件SHA与summary一致。相同文件不必重新联网下载；如需下载，fetch_checkpoints.py只接受新目录并限两ID，源头访问失败会停止。
2. CPU现代检查器使用weights_only=True，绝不改False。命令示例（变量全部应先由审查者设成新目录）：

```bash
CUDA_VISIBLE_DEVICES= OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
/home/zzvr/miniconda3/envs/compared/bin/python verify_checkpoints.py inspect \
 --side sar --channels 1 --checkpoint /authorized/path/SAR_Pesudo_u-efficientnet-b4_s0_CELoss.pth \
 --expected-sha256 c772452dfd4c1411a47b308fa654a2a49b058d79f62abd7206a2639886d7ebaa \
 --neutral /new/run/sar_tensors.npz --output /new/run/sar_inspection.json \
 --commit e91326cbe20ac3c5b4897f4f0e2b62e71e3bac12
```

3. 复用本轮隔离env或按environment_v2.lock.txt准备新环境。前7项版本不改，six1.16.0是pretrainedmodels导入的必要补充。wheelhouse中已有安装文件，snapshot记录其SHA。torch/torchvision必须为CPU构建；禁止让pip自动拿最新版或CUDA包。现代检查器环境与旧版模型环境是分开的。
4. 构造模型前保存环境lock、包分发文件和模型源码SHA。使用snapshot_environment_v2.py时必须改为新的输出路径（脚本现记录本次路径，存在即拒绝覆盖），不得覆盖历史快照。
5. 用旧env执行load模式：

```bash
CUDA_VISIBLE_DEVICES= OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
/mnt/sda/zhushihao/LightMatch/.local/paired_baseline_weight_check_v1/env/bin/python verify_checkpoints.py load \
 --side sar --channels 1 --neutral /new/run/sar_tensors.npz \
 --inspection /new/run/sar_inspection.json --output /new/run/sar_strict_load.json \
 --commit e91326cbe20ac3c5b4897f4f0e2b62e71e3bac12
```

光学同法：side=optical、channels=3，使用光学文件及SHA a10b97b4b0caeed02aa292e822e702d21f9b99aa0a3d1d759dba57e93cf5f3ea，并换独立neutral/output名。输入仅为已校验的检查点张量，不含图片或GT；构建时的随机初始化全部由完整加载覆盖。禁止运行forward、创建optimizer或改strict=False。

通过标准：status=STRICT_LOAD_PASSED、missing/unexpected均空、all_loaded_tensors_equal_checkpoint与finite=True、state_tensor_count826、buffers318、forward_calls/network_attempts/updates均0。依赖/权重合同实际不匹配则停，不换教师/模型/版本救结果。

原始失败和补充记录是运行历史的一部分：错误scSE键谓词已改正；six缺失已补齐并留下环境v2；慢速下载仅换传输通道。复核者不应故意复现这些已记录的工程错误，也不能据此认为模型结构曾被更改。
