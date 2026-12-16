# Project Leap 2D——IHC 荧光图像综合分析

[English](README.md) · [Project Leap 网站](https://dingchengwang.github.io/Project-Leap/zh/) · [使用指南](docs/guide.zh.md) · [分析方法](docs/methods.zh.md)

Project Leap 2D 结合开源分割模型与 Project Leap 原创的细胞框选方法，在多通道免疫组化（IHC）荧光图像中描绘星形胶质细胞的感兴趣区域（ROI）。定制的 Fiji（ImageJ）流程分别测量整细胞、胞体和突起区域内的多项目标通道荧光指标。研究者可以直接测量自动生成的区域，也可以先检查和编辑区域，再完成测量。

本仓库提供**星形胶质细胞荧光强度分析模块 v1.1.2** 的源码和文档。[使用指南](docs/guide.zh.md)以 **Project Leap v1.0.1** 的界面为例。模块各版本的变化见[版本记录](CHANGELOG.md)。

<!-- leap-media:start whole-cell-result -->
<p align="center">
  <a href="docs/images/whole-cell-overlay.png"><img src="docs/images/whole-cell-overlay-preview.png" width="880" alt="这张示例叠加图显示整细胞边界和细胞编号。"></a>
</p>
<p align="center"><em>这张示例叠加图显示整细胞边界和细胞编号。</em></p>
<!-- leap-media:end whole-cell-result -->

## 准备图像与安装模块

请在配备 Apple 芯片、运行 macOS 27 或更高版本的 Mac 上下载并安装 [Project Leap](https://dingchengwang.github.io/Project-Leap/zh/downloads/)。打开“**功能与维护**”，在“**星形胶质细胞荧光强度分析**”下点击“**安装分析模块**”。主程序会一并安装所需的科学计算环境、模型和 Fiji。等界面显示“**模块已就绪**”后再开始分析。

如果已经安装模块，请进入“**设置 → 软件更新 → 检查更新**”。新版本在 GitHub 发布后，还需加入 Project Leap 的更新目录，才能在软件内安装或更新。

准备一份带物理标定的多通道 `.tif` 或 `.tiff` 文件。DAPI、至少一种结构标记物（eGFP 或 GFAP）和一种待测标记物（KCNN1、KCNN2、KCNN3 或 KCNJ10）应各占一个独立通道。从显微镜软件导出时，请保留 Z 轴、像素的物理尺寸和 Z 层间距。合并后的 RGB 图像不适用。若只用 GFAP 标记细胞结构，则仅支持成熟样本。

## 分析与审核

程序依据 DAPI 及 eGFP 和／或 GFAP 选择分析深度，生成相互关联的整细胞、胞体和突起区域。Project Leap 会自动准备单通道工作图像，因此可直接导入多通道 TIFF。在 Fiji 中，选择 **Measure Now** 可直接测量拟定区域，选择 **Review ROIs** 则先检查和修正区域。

[使用指南](docs/guide.zh.md)说明图像准备、分析、区域编辑和结果查看；[分析方法](docs/methods.zh.md)解释区域和测量值的计算依据。

## 查看与保存结果

每次完成的任务保存三幅 PNG 叠加图、一份 TXT 报告、一份 XLSX 工作簿及 `IHC_2D_ROI_Archive.zip`。工作簿分别记录整细胞、胞体和突起的面积与荧光测量值，并保留细胞编号、所选 Z 范围和审核记录。测量基于所选 Z 范围内目标通道的二维最大强度投影，保留源图的灰度尺度及其中的背景信号，未做背景扣除或强度归一化。

ROI 归档保存最终标签图、ImageJ ROI 及其与测量结果的对应关系，可解压查看或提取。请将结果文件夹与原始 TIFF 一并保留。

## 保留的 v1.0.1 独立脚本包

旧脚本包继续供已有用户使用。其安装方式、输入处理和系统要求以旧版文档为准：

- [v1.0.1 Release](https://github.com/DingchengWang/Project-Leap-2D-Integrated-IHC-fluorescence-analysis/releases/tag/v1.0.1)、[安装 ZIP](https://github.com/DingchengWang/Project-Leap-2D-Integrated-IHC-fluorescence-analysis/releases/download/v1.0.1/Project-Leap-2D-V1.0.1.zip)和[修复清单](https://github.com/DingchengWang/Project-Leap-2D-Integrated-IHC-fluorescence-analysis/releases/download/v1.0.1/Project-Leap-2D-V1.0.1.manifest.json)。
- [安装说明](distribution/INSTALL_中文.md)和[旧版使用说明](<Project Leap 2D V1.0.1/README/README CN.md>)。
- [`Project Leap 2D V1.0.1/`](<Project Leap 2D V1.0.1/>) 中保留 `Run Analysis.command`、`Repair.command` 和 `Manual Command.txt`。旧版 `Repair.command` 依赖固定的 v1.0.1 Release 及对应附件。

旧包要求将已备份、预先拆分的输入副本放入 `Sample Image`，成功处理后会将实际使用的输入移入 macOS 废纸篓。使用旧包时请遵循其说明。GitHub 的“**Code → Download ZIP**”提供源码快照，应用安装包通过官网获取。

## 源码与贡献

当前模块代码位于 [`engine/project_leap_2d/`](engine/project_leap_2d/)，模块测试位于 [`tests/`](tests/)；桌面界面和组件管理位于 [Project Leap 主仓库](https://github.com/DingchengWang/Project-Leap)。旧脚本包及其分发工具与当前模块分别保留。

研究需求、生物学解释、内部分析方法和细胞参数由 Dingcheng Wang 原创设计；GPT-5.6 Sol / GPT-6 Astra 辅助代码实现、调试、打包和文档编写。研究背景及上游工具的具体作用见[关于 Project Leap](https://dingchengwang.github.io/Project-Leap/zh/about/)。

本项目原创代码采用 [Apache License 2.0](LICENSE)。第三方软件和模型遵循各自条款；来源、许可证和引用要求见 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) 和 [`LICENSES/`](LICENSES/)。
