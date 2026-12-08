# 复核与复现

这一次授权的4幅输入和4次前向预算已经使用完；本轮不要再次运行脚本。下一次真实复现仍需新授权和独立输出目录，不能覆盖results或自动读取其它样本。

先核对run_plan.json的固定权重、旧neutral/inspection、完整CPU环境、sample_manifest与源码SHA。执行源码commit为dacbe0109c75e9edfde6355c0a6c8d3f78d98710；最终交付commit只添加数值记录、图像清单及报告。

本轮实际命令（历史记录，勿直接重跑）：

```bash
CUDA_VISIBLE_DEVICES= OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
.local/paired_baseline_weight_check_v1/env/bin/python \
outputs/semantic_interface_translation_v1/run_20261208_seed2026/paired_baseline_first2_smoke/smoke_first2.py run \
--plan outputs/semantic_interface_translation_v1/run_20261208_seed2026/paired_baseline_first2_smoke/run_plan.json \
--out outputs/semantic_interface_translation_v1/run_20261208_seed2026/paired_baseline_first2_smoke/results \
--commit dacbe0109c75e9edfde6355c0a6c8d3f78d98710
```

脚本先验证固定清单hash、paired contract/严格加载结果身份，再生成两个仅本侧元数据的spec，顺序启worker；每个worker先验证环境包和263份模型依赖源码，再strict完整加载并验证全部张量，最后仅解码本侧2个已校验原文件。Pillow直接读取L模式PNG，single-view，原256不变，/255；光学复制3通道，无额外标准化。拒绝任何模式/尺寸漂移，不能默认转换成彩色或切换其它预处理。

每次前向在eval、requires_grad=False、inference_mode中执行；检查全部826项state_dict、全部named_buffers、training/grad flags、Python/NumPy/TorchCPU RNG前后精确一致。概率和误差阈值1e-5在run_plan已冻；原生9通道argmax，无置信阈值；0只另外编码为无效语义。异常停止、无重试。没有四翻转、图像增强、几何真值、匹配器、optimizer、backward或纠偏。

只做产物复核时，不需要解码原图或运行任何教师：对state_before/after JSON和rng_before/after做等值比较，对照所有worker_result/state_checks和4条source access log，按per_image_numeric.csv核对分母65536、各类计数总和及数值界限。13张PNG只在私有机器保存，按private_artifacts_manifest.json核对SHA；没有图片的Git checkout仍可复核数值与状态身份，但不能声称已经视觉审查。

单张overview中3列为原灰度、raw class预测着色、45%类别色叠加；背景0的叠加保留灰度。contact sheet只拼接这4张已生成overview并加入类别图例，不做新前向或新源图读取。

本轮结果仅支持接口验收，语义风险保留，不能把它写成分割准确率、共同界面覆盖通过或配准提升。
