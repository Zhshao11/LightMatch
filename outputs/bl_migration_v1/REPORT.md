# LightMatch 迁移至 bl_tunnel：已完成并通过哈希核验

日期：2026-12-09。目标SSH别名：`bl_tunnel`，主机名`ps`，用户`bl`。

工程、冻结训练／开发验证图像及四份参考元数据已传入目标机。**逐文件SHA256全部通过，没有传输316对测试图像，没有启动训练。**

| 内容 | 目标路径 | 已核验范围 |
|---|---|---|
| 工程 | `/mnt/sda/zhushihao/LightMatch` | 593份原有Git跟踪文件，与提交`77a673bf3ab757a2c48bcf24473d4b29cd61f141`相同 |
| 图像根目录 | `/mnt/sda/zhushihao/data/lightmatch_module_v3_train1500_dev176` | 1500训练＋176开发验证对，共3352张，148,127,035 bytes，约141.265 MiB |
| 参考元数据 | `/mnt/sda/zhushihao/LightMatch/.local/bl_transfer_20261209_v1/references` | `plan.json`、`groups.json`、`data_config.json`、`freeze.json`四份 |
| 路径配置 | `/mnt/sda/zhushihao/LightMatch/.local/bl_transfer_20261209_v1/environment.sh` | 只声明路径，不包含凭证，不启动任务 |
| 完整数据清单 | `/mnt/sda/zhushihao/LightMatch/.local/bl_transfer_20261209_v1/lightmatch-bl-data-manifest.json` | 每张图像的role、pair_id、模态、相对路径、字节数、SHA256 |

代码来自本地已提交的Git对象，包含审查锚点`dbad6532`和冻结协议`bd2e5449`；没有复制`zzvr`原始脏工作区中的未审查实现。分支为`codex/migrate-bl-v1`。本次最终迁移交付提交只增加`outputs/bl_migration_v1/`，网络、loss、训练入口、配置和冻结协议文件均未修改。

## 验收证据

- 源端3352张图像全部与冻结清单中的原始SHA256一致。
- 目标端3352张图像再次逐文件SHA256验证通过，字节数合计148,127,035，目录文件集合与传输清单**精确相同**。
- 目标端593份原有Git跟踪文件逐文件验证通过，代码核验时HEAD为`77a673b`且工作区干净。
- 四份参考元数据与源端字节一致；其中父计划、父分组和数据配置也与冻结协议记录的SHA256一致。原始父`freeze.json`没有独立协议哈希，按此次源端文件SHA256核对，没有把它误当成模块子集的`freeze.json`。
- 父计划8044条训练元数据与1500／176／316三个冻结子清单逐记录一致。参考文件中保留测试记录身份元数据，但没有打开、复制或预测测试图像。

`verification.json`保存目标机实际核验结果；`transfer_plan.json`保存源／目标身份、清单哈希和传输范围；`image_rsync.log.gz`保存实际图像同步进度。完整原始数据传输清单保存在目标`.local`目录，不把真实图像或大规模数据文件提交Git。

## 传输方式与异常记录

目标工程和数据目录在迁移前均不存在；新建目录后传入，没有覆盖已有用户工程或数据。图像内容没有重编码、resize、裁剪或重划分，相对路径、sample_id及原始字节保持不变。

初次代码SCP遇到隧道断连，留下不完整临时bundle，Git拒绝克隆；后续完整bundle的SHA256通过后才接受。原不完整临时包没有成为工作工程。较慢的本地中转同步停止后，图像改由目标机Linux rsync经直接SSH从`zzvr`拉取，最终退出码0。一个未使用的源端中间tar任务已停止，其不完整产物未作为传输依据。

服务器间SSH认证使用独立、本机临时agent，现有身份仅在本机加载并限时转发；没有复制私钥、修改`authorized_keys`或安装新认证环境。传输结束后该专用agent已终止，原用户agent未改。

目标系统Python缺少`Path.is_relative_to`，独立核验辅助脚本曾因此停止；改用等价的`Path.relative_to`路径约束后完成核验。这只影响`.local`中的传输核验脚本，没有改动仓库源码、放宽文件SHA256条件或重传／替换数据。

## 使用与尚未执行部分

```bash
ssh bl_tunnel
cd /mnt/sda/zhushihao/LightMatch
source .local/bl_transfer_20261209_v1/environment.sh
```

本轮没有安装或迁移Conda环境，没有复制已有基座／教师权重或优化器状态，没有运行模型、GPU合成验收、真实训练或开发评价。目标机为RTX4090，原RTX5090合成验收记录不能当成目标机实际显存／速度记录。

启动授权及双组冻结配方仍保留，但ProtoTrim正式执行入口接线、目标训练环境验收、两组对齐的原始step0及实际执行commit／配置／run_plan身份绑定仍待后续完成。旧`foundation_train30.py`绑定v0身份，不应直接换路径开跑。本次不把“文件迁移通过”写成“正式训练已经启动”。

```text
图像文件复制：3352
源端对冻结哈希核验：3352张
目标端对冻结哈希核验：3352张
真实图像像素解码：0
测试图像复制／打开：0
教师推理：0
模型构造／参数更新：0
依赖安装：0
私钥复制：0
实际训练启动：否
```

完整路径与查看方法见`REPRODUCE_zh.md`。最终交付commit在最终回复中给出，也可用`git log -1 --format=%H -- outputs/bl_migration_v1`查询；该commit只追加迁移记录。
