# Batch4工程验收复现

```bash
cd /mnt/sda/zhushihao/LightMatch
PY=/home/zzvr/miniconda3/envs/compared/bin/python
export PYTHONPATH="$PWD/src"
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
$PY scripts/batch4_acceptance.py --read-only
$PY scripts/batch4_acceptance.py
```

read-only指不执行optimizer.step，仍可做合成backward；完整验收55项唯一测试，8次CPU合成更新（原45测试7次＋新训练入口1次）。runner重定向旧测试的输出文件，保留历史产物；记录实际step归属。不要把重复执行次数加到unique_tests中。

GPU验收脚本为scripts/batch4_gpu_acceptance.py，读当前物理UUID/compute进程清单，只选没有其他compute进程的卡，随后设置CUDA_VISIBLE_DEVICES。无卡则记录未执行并停止；不抢占、不等待后台轮询、不更改其他任务。FP32、无AMP/TF32、CUBLAS_WORKSPACE_CONFIG=:4096:8、确定性算法开启。两分支使用完全相同初始状态，各一次optimizer.step，执行前后多次检查独占。

```bash
# 仅供另一次明确授权验收：本轮GPU2步已经完成，勿在本轮再次执行。
$PY scripts/batch4_gpu_acceptance.py
```

同目录已有gpu_result.json时脚本拒绝覆盖/重跑，保护本轮2步上限。脚本先做eval B4与4次B1对照，离散字段必须完全相同，连续量按PREDECLARED_TOLERANCES.txt；再做训练态actualB4 off/on对照，输出/loss/每参数gradient/BN/RNG严格相等后才更新；更新后模型/buffer/完整AdamW state严格比较。记录峰值显存与对应计算树/初始化state身份，不保存用于正式训练的权重。

正常批处理：

```python
batch_output = model(image0_B4, image1_B4,
    image_valid_mask0=mask0_B4, image_valid_mask1=mask1_B4,
    sample_ids=['pair-a','pair-b','pair-c','pair-d'])
for pair in batch_output['pair_outputs']:
    # 每个pair的coarse_ids仍是本地ID，sample_id明确
    consume(pair['sample_id'], pair['source_xy'], pair['target_xy'])
```

同一模态批内尺寸一致，支持B1/B2/B4；B1不传sample_ids时保持旧返回合同。变长候选在pair_outputs列表内保留，平铺输出必须联用candidate_offsets和candidate_batch_indices。观测用build_batch_observations、固定窗口用fixed_window_batch_diagnostic；几何用batch_prediction_arrays按ID拆开，禁止把批内对应混合RANSAC。

本轮无真实图像解码、验证/测试访问、真实更新或后台训练。formal入口虽然已接true-batch函数，但原config的allow_formal_training仍false；没有实现/运行此前30epoch新配方和正式测试，不因验收通过自动继续。
