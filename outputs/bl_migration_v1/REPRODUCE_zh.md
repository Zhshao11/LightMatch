# bl_tunnel 工程与冻结数据的位置

目标机器：`bl_tunnel`，登录用户`bl`。

| 内容 | 目标路径 |
|---|---|
| 工程 | `/mnt/sda/zhushihao/LightMatch` |
| 训练／开发验证图像根目录 | `/mnt/sda/zhushihao/data/lightmatch_module_v3_train1500_dev176` |
| 四份原始参考元数据 | `/mnt/sda/zhushihao/LightMatch/.local/bl_transfer_20261209_v1/references` |
| 数据传输完整清单 | `/mnt/sda/zhushihao/LightMatch/.local/bl_transfer_20261209_v1/lightmatch-bl-data-manifest.json` |
| 本机路径配置 | `/mnt/sda/zhushihao/LightMatch/.local/bl_transfer_20261209_v1/environment.sh` |

图像相对路径、pair_id、文件字节和冻结矩阵不变。训练1500对、开发验证176对共3352张图像；测试316对图像没有传输。参考元数据和Git内冻结清单中包含测试记录的身份信息，不代表有测试图像或已运行测试。

代码迁移锚点为`77a673bf3ab757a2c48bcf24473d4b29cd61f141`，包含审查锚点`dbad6532`及冻结协议提交`bd2e5449`。迁移交付提交只增加本目录记录；不改变主网络、loss、配置、冻结清单或评价后端。

只检查文件位置和环境变量可执行：

```bash
ssh bl_tunnel
cd /mnt/sda/zhushihao/LightMatch
source .local/bl_transfer_20261209_v1/environment.sh
git rev-parse HEAD
git status --short
```

该环境文件只声明`DATASET_ROOT`、`FULL_REFERENCE_DIR`和`MODULE_REFERENCE_DIR`，不包含凭证、不启动训练、不自动安装依赖。

完整数据验证记录保存在`verification.json`。它按冻结清单的SHA256检查图像文件原始字节，不解码图像或运行模型。迁移不会重新划分、重采样、重生成矩阵或读取测试图像。

本轮只迁移代码、图像和元数据，没有迁移训练权重／教师权重／优化器状态或Conda环境，没有运行目标GPU合成验收。原先RTX5090上的显存记录不能直接写成目标RTX4090上的测量值。

此前训练授权与冻结配方保持有效，但不能直接运行旧`foundation_train30.py`：该入口仍绑定v0配置、目录和身份。后续在目标机真实开训前需要完成ProtoTrim专属执行接线及验证、固定执行commit、建立精确对齐的两组原始step0、绑定实际运行配置与哈希、核验目标环境和GPU资源。本次迁移未替代这些开训前工作，也未启动任何训练。
