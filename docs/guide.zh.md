# 荧光强度测量使用指南

[English](guide.en.md) · [项目说明](../README_中文.md) · [分析方法](methods.zh.md)

本指南以 **Project Leap v1.0.2** 的中文界面为例，介绍如何使用**星形胶质细胞荧光强度分析模块 v1.1.3**。你可以直接测量模块自动生成的感兴趣区域（ROI），也可以先在 Fiji 中审核和编辑这些区域，再进行测量。

## 开始前

请在配备 Apple 芯片、运行 macOS 27 或更高版本的 Mac 上[下载 Project Leap](https://dingchengwang.github.io/Project-Leap/zh/downloads/)。在“**设置 → 语言与外观 → 界面语言**”中，可选择 **English**、**Español** 或**中文**。Fiji 有独立的语言设置，下文沿用其英文控件名称。

- **首次安装**时，打开“**功能与维护**”，在“**星形胶质细胞荧光强度分析**”下点击“**安装分析模块**”。主程序会一并安装所需的科学计算环境、模型和 Fiji。请等待界面显示“**模块已就绪**”。
- **更新已安装的模块**时，进入“**设置 → 软件更新 → 检查更新**”。安装后可在“**功能与维护**”中查看模块版本。

准备一份多通道 TIFF。DAPI、至少一种结构标记物（eGFP 或 GFAP）和一种待测标记物（KCNN1、KCNN2、KCNN3 或 KCNJ10）应各占一个独立通道。请保留 Z 轴和 X、Y、Z 三个方向的物理间距。Project Leap 会自动读取标定信息并生成单通道工作图像。合并后的 RGB 图像不适用。支持的格式见[输入数据与通道作用](methods.zh.md#输入数据与通道作用)。

## 1. 导入图像

在侧栏选择“**星形胶质细胞荧光强度分析**”。在“**图像导入**”区域点击“**选择图像…**”，或拖入一个 `.tif`／`.tiff`。若出现选择提示，指定本次要分析的“**图像组（series）**”和“**时间点**”；一次运行处理这一组选择。

开始分析前，点击“**图像导入**”右上角的“**移除**”可清空当前选择，点击“**更换图像**”可选择其他文件。两项操作都会保留原始 TIFF。“**当前显示预览**”标明预览图所示的通道和 Z 层。

软件会显示图像尺寸、通道数、Z 层数、数据类型和体素标定。程序会自动检查这些元数据。若提示缺少标定或格式不受支持，按报错向图像提供者获取正确导出的 TIFF，再重新导入。

## 2. 确认通道和样本年龄

在“**通道映射**”中确认预填选项，或将 C1、C2 等源通道分别指定为 **DAPI**、**eGFP** 和 **GFAP**。缺失的标记物选择“**未包含**”；必须包含 DAPI 以及 eGFP／GFAP 中至少一个。对“**待测通道**”，分别选择标记物名称和实际源通道。每个已选源通道只能对应一种标记物，未指定的源通道会被忽略。

<!-- leap-media:start channel-mapping -->
<p align="center">
  <a href="images/channel-mapping.png"><img src="images/channel-mapping.png" width="880" alt="图中显示 DAPI、eGFP、GFAP 和待测标记物的通道分配。"></a>
</p>
<p align="center"><em>图中选择 KCNN2 作为待测标记物。</em></p>
<!-- leap-media:end channel-mapping -->

软件可依据通道名称预填选项，但染色身份仍需你确认。显示颜色不能用来识别标记物；不确定时应向图像提供者确认。

存在 eGFP 时，“**图像年龄**”中的“**自动**”依据图像形态选择处理配置。已知样本类别时，可直接选择 **Mature** 或 **Neonatal**。结构通道仅含 GFAP、没有 eGFP 的分支仅适用于**成熟样本**，对应选择“自动”或 Mature。导入另一张图像后，年龄选项会重置为“自动”。

## 3. 开始分析

在分析状态区域点击“**开始分析**”。程序以只读方式打开原始 TIFF，在独立任务目录中生成带物理标定的单通道工作副本，随后选择分析深度并构建整细胞、胞体和突起 ROI。

若无法开始，查看模块状态、必需的图像组／时间点选择、通道分配和 GFAP-only 年龄设置。分析期间保持 Project Leap 和 Fiji 打开。显示“**启动 Fiji**”时，请等待审核器就绪；主程序显示“**等待 Fiji 审核**”后，点击“**前往 Fiji 审核**”将其窗口置于前台。

<!-- leap-media:start awaiting-fiji-review -->
<p align="center">
  <a href="images/awaiting-fiji-review.png"><img src="images/awaiting-fiji-review.png" width="280" alt="Project Leap 正在等待 Fiji 审核。"></a>
</p>
<p align="center"><em>Project Leap 正在等待 Fiji 审核。</em></p>
<!-- leap-media:end awaiting-fiji-review -->

## 4. 在 Fiji 中选择直接测量或审核区域

在 **Astrocyte ROI Reviewer** 对话框中选择后续操作：

- **Measure Now**：直接测量自动生成的 ROI，无需进入编辑流程。程序随后验证并保存结果，按第 6 步查看。
- **Review ROIs**：打开下文介绍的关联视图和编辑控件。
- **Cancel Analysis**：取消运行；关闭这个初始对话框也会取消。

选择 **Review ROIs** 后，打开三个管理器：**Whole Astrocyte Cell ROI Manager** 管理整细胞，**Astrocyte Soma ROI Manager** 管理胞体，**Astrocyte Processes ROI Manager** 管理突起。每个管理器对应一幅 Composite 合成图和一幅 Raw Grayscale 原始灰度图，共六个视图。**Astrocyte ROI Reviewer-Waiting** 窗口提供结束审核和撤销等控件。

<!-- leap-media:start fiji-roi-managers -->
<p align="center">
  <a href="images/fiji-roi-managers.png"><img src="images/fiji-roi-managers.png" width="880" alt="Fiji 在合成图旁显示整细胞、胞体和突起的 ROI 管理器。"></a>
</p>
<p align="center"><em>Fiji 在合成图旁显示三个联动的 ROI 管理器。</em></p>
<!-- leap-media:end fiji-roi-managers -->

点击任一管理器中的细胞行，可在各视图中高亮该细胞；**Show ROI Images** 将对应的两幅图置于前台。在活动图像中按 **+** 或 **−** 缩放，按住 **Space** 并拖动可平移。多选时先点击第一行，再按住 Command 点击其他行。

检查边界是否沿目标细胞结构分布，是否错误包含其他细胞或背景；用原始灰度图检查待测信号。编辑后编号可能变化，因此需要重新确认所选 ID。

## 5. 按需修正区域

| 观察到的问题 | 操作位置、动作和反馈 |
|---|---|
| 不应保留的细胞 | 在任一管理器选择该行，点击 **Delete Selected ID(s)**，该细胞的三类区域会一起删除。程序不允许删除最后一个细胞；若已无有效细胞，选择 **Cancel Analysis**。 |
| 一个细胞被分成多个 ID | 在 Soma 管理器选择至少两行，点击 **Merge Selected Soma IDs**。程序自动检查这些胞体边界能否以不超过 **1.0 µm** 的相邻间距连成一组；距离条件不满足时保留现有 ROI。合并成功后检查三类区域。 |
| 一个整细胞 ROI 包含多个细胞 | 在 Whole Cell 管理器只选一行，点击可用的 **Split Selected Whole Cell**。程序寻找一个有依据的额外 DAPI 细胞核，并重新计算为两个细胞；证据不足时会拒绝拆分，完成后需检查结果。 |
| 胞体区域过小 | 在 Soma 管理器只选一行，点击可用的 **Enlarge Selected Soma**。程序根据局部证据重算胞体边界，同时更新其他区域。 |
| 需要去掉部分突起 | 在 Processes 管理器打开 **Trim Processes**，按下列步骤绘制并确认草稿。 |

修剪突起的步骤：

1. 在任一 Composite 合成图中，用自由手绘区域圈住不需要的部分并松开鼠标。无需预先选择细胞；一次圈选可以涉及多个细胞。
2. 点击 **Preview Trim**，检查受影响的 ID 和黄色标出的拟删除区域。使用 **Confirm Trim** 应用有效草稿时，正式 ROI 才会更新。首次预览后，继续绘制或修改草稿会自动更新预览。
3. **Clear Cell Draft** 清除当前选中受影响 ID 的草稿；**Undo** 撤销一步草稿操作；**Cancel** 放弃整个未确认草稿。
4. 等预览显示最新修改后，点击 **Confirm Trim**。每次修剪都要移除部分突起像素，为每个受影响的细胞保留部分突起，并避免在剩余突起与胞体之间造成新的断连。若草稿被拒绝，按提示调整并再次预览。确认后，Fiji 会从整细胞和突起区域中同步移除选定的像素，保留胞体区域。

<!-- leap-media:start trim-processes-preview -->
<p align="center">
  <a href="images/trim-processes-preview.png"><img src="images/trim-processes-preview.png" width="880" alt="Trim Processes 显示草稿影响的细胞编号和编辑控件。"></a>
</p>
<p align="center"><em>Trim Processes 显示草稿影响的细胞编号。</em></p>
<!-- leap-media:end trim-processes-preview -->

出现 **Cell Edit: ready** 时，计算已结束。阅读操作结果消息并检查边界；被拒绝的尝试会保留此前 ROI。要停止 Split 或 Enlarge，点击 **Cancel Cell Edit** 并等待取消完成。要撤销已应用的修改，先关闭 Trim，等待当前计算结束，再在 Waiting 窗口点击 **Revert**。连续点击会按逆序撤销已应用的编辑；一次确认的 Trim 会整体撤销。Trim 中的 Undo 仅作用于尚未确认的草稿。

## 6. 完成测量并查看结果

如果选择了 **Review ROIs**，先结束区域编辑。若 Trim 仍打开，使用 **Confirm Trim** 应用有效草稿，或用 **Cancel** 关闭；空草稿也用 Cancel。等待计算或取消操作结束后，在 **Astrocyte ROI Reviewer-Waiting** 中点击 **Finish Review and Measure**。

<!-- leap-media:start finish-review-and-measure -->
<p align="center">
  <a href="images/finish-review-and-measure.png"><img src="images/finish-review-and-measure.png" width="880" alt="Waiting 窗口提供结束审核并测量以及撤销修改的按钮。"></a>
</p>
<p align="center"><em>Waiting 窗口提供结束审核并测量以及撤销修改的按钮。</em></p>
<!-- leap-media:end finish-review-and-measure -->

选择 **Measure Now** 或 **Finish Review and Measure** 后，Project Leap 都会自动继续。结果和最终运行记录保存后，工作台会恢复为空白导入状态。打开“**任务与结果**”，选择已完成的分析，再点击相应文件或“**打开结果文件夹**”。

打开 `IHC_2D_Fluorescence_Results.xlsx`，选择 **Whole Cell**、**Soma** 或 **Processes** 工作表。每行对应一个细胞在该区域的测量值，`Astrocyte_ID` 与叠加图编号对应；`Mean` 是 ROI 内像素强度的平均值，`Median` 是中位数。`Manual_Review_Used` 记录是否进入 **Review ROIs**；**Review Audit** 单独记录在该流程中已应用和已撤销的编辑。

测量使用目标通道在所选 Z 范围内的二维最大强度投影，保留原始灰度及其中的背景信号，未做背景扣除或强度归一化。显示颜色不影响测量值，工作簿会记录所用投影和 Z 范围。

程序完成验证后，将以下六个文件一起保存：

| 文件 | 内容 |
|---|---|
| `IHC_2D_Whole_Astrocyte_Overlay.png` | 整细胞边界及编号 |
| `IHC_2D_Astrocyte_Soma_Overlay.png` | 胞体边界及编号 |
| `IHC_2D_Astrocyte_Processes_Overlay.png` | 突起边界及编号 |
| `Astrocyte Fluorescence Intensity Report.txt` | 分析设置、选择依据和运行报告 |
| `IHC_2D_Fluorescence_Results.xlsx` | 三类区域的测量值及编辑记录 |
| `IHC_2D_ROI_Archive.zip` | 最终标签图、ImageJ ROI、标定、身份信息及其与测量的对应关系 |

表中的报告文件名适用于在 Project Leap v1.0.1 或后续版本中完成的新分析。旧任务的报告可能仍使用文件名 `IHC_2D_Analysis_Report.txt`。

请一并保留结果文件夹和原始 TIFF。解压 ROI 归档后，可以查看最终标签图或提取 ImageJ ROI。目前，Project Leap 尚不支持一键返回已完成的荧光任务继续编辑 ROI。

## 7. 处理停止的任务与维护模块

取消或失败后，返回本模块，处理报错指出的问题，再点击“**开始分析**”启动新任务。查看当前任务时，向下滚动到分析控件下方的“**运行细节**”，阅读状态和运行日志。查看已保存任务时，打开“**任务与结果**”，选择任务，再点击“**运行细节**”旁的“**展开**”，阅读保存的摘要。`z_step_limit` 表示 eGFP 路径无法在当前图像深度内安排所需窗口，需使用深度足够的采集图像，并保留真实的切片间距。`z_selection_ambiguous` 表示最高位置得分并列，程序未选择最终位置。

如果主程序关闭时后台进程仍在运行，重新打开软件可以连接回该任务。若后台进程已退出，任务可能被标记为中断；处理原因后需重新开始分析。

如果模块需要修复，请打开“**功能与维护**”，在荧光模块下点击“**检查并修复**”。即使正在检查共享组件，进度条也只显示在发起检查的模块上。修复会恢复当前安装的版本。如需升级，请使用“**检查更新**”。

开始分析前，Project Leap 会检查其管理的 Fiji。模块使用通过校验的 Fiji 内置 Java，并在审核期间关闭 ImageJ 的自动更新检查。若 Fiji 校验失败，请使用“**检查并修复**”；这份 Fiji 的更新也通过 Project Leap 管理。

请通过软件的清理功能移除临时数据。删除任务前，先导出需要保留的结果。删除任务会移除该任务管理的数据和结果，保存在任务文件夹之外的原始 TIFF 和导出副本会保留。
