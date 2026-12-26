# Changelog / 版本记录

## 1.1.3 — Fiji startup / Fiji 启动

- Fiji review uses its verified bundled Java. Before launching, the module checks the packaged startup configuration and Java files and rejects pending Fiji updates or changed files with repair guidance.
- ImageJ’s automatic update check is disabled during review sessions. ROI analysis, measurement rules, models, and result formats are unchanged.

### 中文说明

- Fiji 审核使用通过校验的内置 Java。启动前，模块会检查随包的配置和 Java 文件。若发现文件变化或待应用的 Fiji 更新，模块会暂停启动并提示修复。
- 审核期间关闭 ImageJ 的自动更新检查。ROI 分析、测量规则、模型和结果格式保持不变。

## 1.1.2 — Candidate ranking and DAPI processing / 候选排序与 DAPI 图像处理

- When ranking candidate masks within a Z window, the eGFP workflow reuses the intersection over union (IoU) for pairs it has already compared.
- As each thread finishes calculating the normalization bounds for one DAPI plane, it can start the next.
- For integer DAPI images, the module skips a redundant scan for nonfinite values.

### 中文说明

- 在 eGFP 分析中，模块对同一 Z 窗口内的候选掩膜分阶段排序时，会复用已算出的交并比（IoU）。
- 计算 DAPI 逐层归一化的上下限时，每个线程完成一层后即可处理下一层。
- 处理整数型 DAPI 图像时，模块会跳过对 NaN 和无穷值的重复检查。

## 1.1.1 — shared runtime compatibility / 共享运行环境兼容修复

This release fixes an analysis startup error: the module now correctly uses the shared analysis environment installed by Project Leap.

Install **Astrocyte Fluorescence Intensity Measurement** from **Modules & Maintenance** in [Project Leap v1.0.0](https://github.com/DingchengWang/Project-Leap/releases/tag/v1.0.0). To update an installed module, go to **Settings → Software updates → Check for Updates**.

本版修复了分析启动错误：模块现在能正确使用由 Project Leap 安装的共享分析环境。

请在 [Project Leap v1.0.0](https://github.com/DingchengWang/Project-Leap/releases/tag/v1.0.0) 的“**功能与维护**”中安装“**星形胶质细胞荧光强度分析**”。更新已安装的模块时，请进入“**设置 → 软件更新 → 检查更新**”。

## 1.1.0 — Project Leap module / Project Leap 功能模块

This release brings the standalone fluorescence workflow into Project Leap, with automatic input preparation and desktop controls for analysis, Fiji review, and results:

| Area | Change in v1.1.0 |
|---|---|
| Input preparation | Import one multichannel TIFF, explicitly select its image series/time point, and assign channel roles in the application. Single-channel working copies are generated automatically. |
| Original images | Source TIFFs are read-only and remain in place; working copies are written to a separate task directory. |
| Installation | The application installs the module and manages its scientific runtime, models, and Fiji. |
| Analysis and results | The desktop interface shows progress, opens Fiji for the measurement or review choice, and manages result files and job history. |
| Final ROI retention | `IHC_2D_ROI_Archive.zip` joins the three PNGs, TXT report, and XLSX workbook, preserving final geometry and its correspondence to the measurements. |

[Methods](docs/methods.en.md) describes the scientific rules used by the current module.

本版将独立脚本的荧光分析流程整合到 Project Leap，增加自动输入准备，并通过桌面界面管理分析、Fiji 审核和结果：

| 环节 | v1.1.0 的变化 |
|---|---|
| 输入准备 | 直接导入一个多通道 TIFF，在界面中明确选择图像组、时间点和通道角色；软件自动生成单通道工作副本。 |
| 原图保留 | 原始 TIFF 只读且保留原位置，工作副本写入独立任务目录。 |
| 安装 | 主程序安装模块，并管理所需的科学计算环境、模型和 Fiji。 |
| 分析与结果管理 | 桌面界面显示分析进度，打开 Fiji 供用户选择直接测量或先审核区域，并管理结果文件和历史任务。 |
| 最终 ROI 保留 | 在原有三幅 PNG、TXT 报告和 XLSX 工作簿之外新增 `IHC_2D_ROI_Archive.zip`，保存最终区域形状及其与测量结果的对应关系。 |

当前模块的科学规则见[分析方法](docs/methods.zh.md)。

## 1.0.1 — preserved standalone package / 保留的独立脚本包

The [v1.0.1 Release](https://github.com/DingchengWang/Project-Leap-2D-Integrated-IHC-fluorescence-analysis/releases/tag/v1.0.1), its fixed tag, ZIP, and checksum manifest remain available for existing installations and same-version repair. Its source, installer, and usage documentation remain under `Project Leap 2D V1.0.1/`, `distribution/`, and `packaging/`.

保留 v1.0.1 Release、固定标签、ZIP 和校验清单，供已有安装及同版本修复使用。对应源码、安装器和说明继续保存在 `Project Leap 2D V1.0.1/`、`distribution/` 和 `packaging/` 中。
