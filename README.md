# FGAA 视觉向量索引数据仓（`Heptagon196/FGAA-vision-data`）

本仓库为 **[FGA-Advanced (FGAA)](https://github.com/Heptagon196/FGAA)** 的专用视觉向量索引分发仓库，负责自动构建并发布 **5 分区 FP16 向量索引**（供双端 OTA 增量更新使用）。

将索引发布独立在此数据仓中，可保持主仓库 `Heptagon196/FGAA` 的 Releases 页面仅保留客户端安装包与二进制发行版，避免高频数据更新刷屏。

## 工作原理

1. GitHub Actions 每 6 小时定时触发（或手动运行 `workflow_dispatch`）执行 `.github/workflows/update-avatar-index.yml`。
2. 脚本自动检查上游 **[Chaldea Data](https://github.com/chaldea-center/chaldea-data)**（`https://data.chaldea.center`）的 `version.json`、`servants.*.json`、`craftEssences.*.json` 等数据分片，以及 **[Atlas Academy](https://atlasacademy.io/)** 官方图标资源，检测是否出现新增从者、灵基再临、灵衣、概念礼装、战斗底部大图或指令卡立绘。
3. 检测到实质变更后，自动从 Hugging Face 模型仓 [`heptagon196/fgaa-models`](https://huggingface.co/heptagon196/fgaa-models) 校验并拉取锁定的 ONNX 编码器，在 CPU 上生成并自检 5 分区 FP16 向量索引，随后自动更新本仓库滚动 Release **`avatar-vision-v3`**，并在 Release 说明中自动列出本次新增的从者、灵衣与概念礼装。

## 关键地址

- **OTA 清单地址（Schema v3 / v3.0.0）**：`https://github.com/Heptagon196/FGAA-vision-data/releases/download/avatar-vision-v3/avatar-vision-manifest.json`
- **绑定 ONNX 模型仓**：[`heptagon196/fgaa-models`](https://huggingface.co/heptagon196/fgaa-models)（主发布 `v3.0.0` · Tag `icon-embed-v3.0.0`，`SHViT-S1 s32` FP32 `7.35 MiB`；历史 `v2.1.0` / `v2.0.0` / `v1` 及 `v2.2-exp6b` 均永久留档）
- **上游游戏数据来源**：[chaldea-center/chaldea-data](https://github.com/chaldea-center/chaldea-data)（镜像：`https://data.chaldea.center` / `https://data-cn.chaldea.center`）与 [Atlas Academy](https://atlasacademy.io/)
- **索引构建源码**：[`Heptagon196/FGAA/tools/avatar-model/`](https://github.com/Heptagon196/FGAA/tree/master/tools/avatar-model)

> **素材版权声明**：本仓库所有 Release 仅包含数值型 FP16 向量矩阵、元数据清单与校准配置，**不分发任何原始游戏立绘或 PNG 图像文件**。
