# 候选来源与证据边界

核查日期：2026-12-08（Asia/Shanghai）。结论：**需要先补外部说明**。只核查指定两项，不扩展教师搜索。原实验保持 `BLOCKED_TEACHER`；本报告不是下载、安装或真实冒烟授权。

## 工作区与保护

本地 `/Users/shihao/Documents/ChatGPT/LightMatch`，起始HEAD `2b916374791a3c2cc9f0c1a204bf39d7b097d566`，新分支 `codex/openearthmap-sar-teacher-audit-v1`。本地原有未跟踪 `outputs/gpu_acceptance_20261206/`、`outputs/observation_foundation_v1/baseline_identity.json` 保留。服务端 `/mnt/sda/zhushihao/LightMatch` 起始及本次复核HEAD均为 `c68a3011a74978cba5d70475392f03d7fdb83ba7`，分支 `codex/semantic-interface-translation-v1`；已有未跟踪GPU、观测身份、teacher_audit、teacher_adaptation_review目录保留。两端HEAD不同是已知文档交付差异，不把服务端旧HEAD称为当前本地交付HEAD。

已读原交付REPORT、REPRODUCE_zh、教师记录、坐标审计、loader及冻结清单元数据；本轮只新增本目录。原网络、纠偏算法、配置、30对清单、旧审查记录与旧权重不改。旧5输出SAR权重状态在本目录明确为：**暂退出可执行候选：具体权重的输出类别合同缺失**。不删除、不继续追查、不安装TensorFlow。

## 项目身份

1. [OpenEarthMap项目Code页](https://open-earth-map.org/code.html)的OpenEarthMap-SAR Challenge部分（本次HTML第160—163行）直接指向 `cliffbb/DFC2025-OEM-SAR-Baseline`，提供了独立于候选仓库自述的项目关联证据。
2. [该baseline固定README](https://github.com/cliffbb/DFC2025-OEM-SAR-Baseline/blob/672f2e8bc55a8bcdbf537ccccc429314e1d84278/README.md#L19-L46)明确Track1、论文与U-Net/EfficientNet-B4；其test.py和指定仓库的分割test.py逐字节相同，SHA256均为 `3fc1def576c327185d2e76ef25b2843e125c1ba6b26faeaff1c03dcf36e3c24c`。
3. 指定仓库固定为 `e1c99716e4d53f12795e978a9c4407d37053ec3a`，与本次远端HEAD一致；[其论文引用](https://github.com/cliffbb/OpenEarthMap-SAR/blob/e1c99716e4d53f12795e978a9c4407d37053ec3a/README.md#L261)与[arXiv原文v2](https://arxiv.org/abs/2501.10891v2)作者、题目、数据一致。项目Code页没有直接指向这个汇总仓库，GitHub profile也未提供真实姓名，因此身份结论是**有官方项目关联的同账号代码与模型索引**，不是仅凭仓库名认定，更不是两个检查点已验真。
4. 检查了分割子目录的可见Git历史：仅初始引入提交 `17a9783b0de51e3c7b708db2b804043b2770c474`，未发现独立RGB/Mix5运行配置历史。固定提交保留在全部源码链接中。

## 两个具体链接对应什么

|对象|仓库表格的直接证据|Drive页面实际可见元数据|本轮未证实|
|---|---|---|---|
|光学|[README第45—55行](https://github.com/cliffbb/OpenEarthMap-SAR/blob/e1c99716e4d53f12795e978a9c4407d37053ec3a/README.md#L45-L55)：Optical、Pseudo labels + 5 real labels per region、指定ID|[页面](https://drive.google.com/file/d/1hyHlC6stjt4OQ9BWXIv4OP87YkOLpQHr/view) HTTP200，标题 `RGB_Mix_5_u-efficientnet-b4.pth`；页面内大小字段82059836字节|文件实际SHA、内容、3通道/9输出、类别顺序、预处理、训练环境|
|SAR|[README第61—72行](https://github.com/cliffbb/OpenEarthMap-SAR/blob/e1c99716e4d53f12795e978a9c4407d37053ec3a/README.md#L61-L72)：SAR、同一标签场景、指定ID|[页面](https://drive.google.com/file/d/1BSe2ywsFbAcf0CS_7j9_fvWTe5Z89TlC/view) HTTP200，标题 `SAR_Mix_5_u-efficientnet-b4.pth`；页面内大小字段82056380字节|文件实际SHA、内容、1通道/9输出是否与公开代码一致、Mix5运行配置|

表格两者均属于U-Net/EfficientNet-B4语义分割；[SAR+Optical融合行](https://github.com/cliffbb/OpenEarthMap-SAR/blob/e1c99716e4d53f12795e978a9c4407d37053ec3a/README.md#L78-L93)使用另外的链接。模态/训练设置来自表格，不由文件名推断。页面大小不是本地文件核验，也不能据大小差推断首层通道数。论文/表格mIoU不是OS数据成绩，本轮不重报为实验性能。

[分割子目录README第8—10行](https://github.com/cliffbb/OpenEarthMap-SAR/blob/e1c99716e4d53f12795e978a9c4407d37053ec3a/src/Semantic_Segemtation/README.md#L8-L10)和test.py默认指向**另一个**通用SAR伪标签基线（Drive ID `1Myd8b2KVFRuYVPyjB6EAv70OsNmjtgB9`），并非这两个Mix5文件。不能把该入口默认参数直接升级为Mix5检查点合同。

## 访问条件和许可分别记录

- 权重：仅请求上述两个 `/view` 页面，未触发export/download或检查点流。匿名可读页面且有下载入口元数据；页面有Sign in不证明必须登录。实际下载配额、确认页、是否临时要求登录/授权，均 `UNKNOWN`。独立权重许可 `UNKNOWN`，页面没有核实到专门条款。
- 代码：[根LICENSE](https://github.com/cliffbb/OpenEarthMap-SAR/blob/e1c99716e4d53f12795e978a9c4407d37053ec3a/LICENSE)为MIT，copyright 2023 Sina Hajimiri；可能为合入代码继承，不能据此确认所有权重或数据采用MIT。README许可证徽章链接到无关的Naereen/StrapDown.js，不能作为本项目权重许可证据。
- 数据：[Zenodo记录14622048](https://zenodo.org/records/14622048)的页面/API本次均403，未核实数据包整体条款。论文II-A与图2分别标SAR Umbra CC-BY4.0、法国光学IGN CC-BY2.0，以及GSI/NAIP来源，不能替代整个数据包许可。项目网页的来源介绍与论文可能随版本扩展，本轮按论文v2固定记录，不推定检查点逐样本传感器组成。
- 论文：arXiv v2页面CC-BY-NC-ND4.0只适用于论文，不是模型许可。

仅记录许可未明，不把它偷换成已确认禁止使用。下一阶段如页面出现额外条款、登录或访问拒绝，保留证据并停止，不绕过访问控制。

## 可核查产物

`evidence_index.json`记录公开文本URL、固定版本、SHA、重要原文摘录及失败请求。只获取公开文本/代码和Git元数据，未checkout仓库图像资产。暂存公开HTML的脚本内容未执行；权重、图像和数据集均未下载。核心缺口与下一步见NEXT_STAGE_PLAN.md。
