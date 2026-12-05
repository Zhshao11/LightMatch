# LightMatch v0

双分辨率、无语义、可训练的光学/SAR匹配参考工程。独立主流程，只固定复用审计后的 RepVGG 块；随机初始化，不继承完整 ELoFTR forward。

`optical/SAR → separate stems → shared trunk conv + separate BN → s8 coarse / s2 shallow cache → one cross-context layer → 32D global correlation + dustbin → deterministic mutual top≤64 → 9×9 windows → local CNN → local soft coordinates → original-frame matches → independent affine evaluation`

```bash
export PYTHONPATH="$PWD/src"
python scripts/preflight.py
python scripts/train.py                     # 安全预检，无图像/优化器
python scripts/run_tests.py                 # 合成测试，含一次合成参数更新
python scripts/train.py --synthetic-smoke --steps 1
python scripts/diagnose.py                  # 合成CPU诊断
```

本轮已停止于工程交付，不运行正式训练、验证/测试图像或完整评测。未来正式训练需修改经过审查的配置并显式执行；详见 [复现说明](docs/REPRODUCE_zh.md)。数据与权重均不进 Git。

- [架构与损失](docs/ARCHITECTURE_zh.md)
- [复用审计](docs/REUSE_AUDIT_zh.md)
- [数据与八指标协议](docs/DATA_AND_METRICS_PROTOCOL_zh.md)
- [报告](outputs/foundation_v0/REPORT.md)、[待审项](outputs/foundation_v0/REVIEW.md)

依赖：Python≥3.10、PyTorch≥2.2、NumPy≥1.24、OpenCV≥4.8、loguru。实际验证采用服务器现有 compared 环境，不安装或改动共享包。单对 batch=1，正式训练通过梯度累积实现有效 batch=4。

第三方许可证见 `src/lightmatch/models/backbone/LICENSE.EfficientLoFTR`；RepVGG 文件头另声明 MIT 来源，二者原样保留。此工程当前用于学术研究，后续其他使用应核对来源许可证。
