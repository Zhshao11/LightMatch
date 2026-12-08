# 审查入口

先读REPORT.md与results/summary.json，再看固定对照图（仅本地/服务器存在）、per_image_numeric.csv、各worker_result和逐次state_checks。特别注意1545两侧水体类别覆盖差异，以及1118光学建筑覆盖疑点。不要把0背景占比0或高概率当作准确性通过。

代码仅本目录smoke_first2.py，源码执行提交dacbe0109c75e9edfde6355c0a6c8d3f78d98710；run_plan在第一次读图前冻结。检查两个单侧worker只收到本侧路径、固定first2顺序、source hash、严格完整加载、no_grad/inference、全状态和RNG逐次等值、2次前向上限与失败停止。

没有改主网络、监督、候选或纠偏；没有实现语义适配/训练。本轮只有AST和元数据预检、4次真实单视图前向以及结果/状态/访问核验，没有新建合成测试或运行历史训练测试套件。

.gitignore明确排除results下所有PNG，Git只包含代码、数值、状态哈希和图像身份清单；本地/服务器完整文件清单分为manifest.json（Git小文件）与private_artifacts_manifest.json（私有预测/可视化PNG）。图片不会进入GitHub。
