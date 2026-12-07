# 审查入口

只做预检，训练未启动。具体冲突见REPORT.md与preflight.json.batch4_check。

- models/matcher.py:19：batch1接口。
- models/context/simple.py:15：仅取第一对。
- geometry.py:27：采样batch1限制。
- training.py:27：旧累积循环。
- run_plan.json：blocked记录，不能当冻结可执行计划。

检查版本7207cac4cd78cdd4f21f32e2c3f47def77259f80。无网络/损失/配置/评价源码改动。
