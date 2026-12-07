# 复现开训阻塞

在zzvr工程目录，用已有compared Python、PYTHONPATH=src导入LightMatch，读取configs/foundation_v0.json后eval/no_grad，传入两张torch.zeros(4,1,256,256)。预期在matcher._validate报错Expected one finite grayscale [1,1,H,W]。

此验证不需要dataset、GPU、backward或optimizer。不要用旧训练入口的梯度累积作为本轮实际batch4替代。
