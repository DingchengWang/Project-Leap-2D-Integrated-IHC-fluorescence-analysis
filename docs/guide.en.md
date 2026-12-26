# Fluorescence measurement guide

[中文](guide.zh.md) · [Overview](../README.md) · [Methods](methods.en.md)

This guide walks you through an analysis with **Astrocyte Fluorescence Intensity Measurement v1.1.3**. It uses the English interface in **Project Leap v1.0.2**. You can measure the regions of interest (ROIs) that the module generates automatically or review and edit them in Fiji first.

## Before starting

[Download Project Leap](https://dingchengwang.github.io/Project-Leap/en/downloads/) for an Apple Silicon Mac running macOS 27 or later. To change the interface language, go to **Settings → Language & appearance → Interface language**. You can choose **English**, **Español**, or **中文**. Fiji uses its own language settings.

- To **install the module**, open **Modules & Maintenance**, find **Astrocyte Fluorescence Intensity Measurement**, and click **Install analysis module**. Project Leap installs the required scientific runtime, models, and Fiji. Wait for **Module ready**.
- To **update an installed module**, go to **Settings → Software updates → Check for Updates**. Check the installed version in **Modules & Maintenance**.

Prepare one multichannel TIFF with DAPI, at least one structural marker (eGFP or GFAP), and one target marker (KCNN1, KCNN2, KCNN3, or KCNJ10) in separate channels. Keep the Z axis and the physical spacing along X, Y, and Z. Project Leap reads the calibration and creates single-channel working images automatically. A merged RGB image cannot serve as input. See [Input data and channel roles](methods.en.md#input-data-and-channel-roles) for supported layouts.

## 1. Import the image

Select **Astrocyte Fluorescence Intensity Measurement** in the sidebar. In **Image import**, click **Choose image…**, or drag one `.tif`/`.tiff` into the import area. If prompted, select the **Image series** and **Time point** you intend to analyze. This run processes that selection.

Before starting the analysis, click **Remove** in the upper-right corner of **Image import** to clear the selection, or **Change image** to choose another file. Both actions leave the original TIFF intact. **Current Display Preview** shows which channel and Z plane you are viewing.

The application displays image dimensions, channel and Z-plane counts, data type, and voxel calibration. It checks this metadata automatically. If the file has missing calibration or an unsupported layout, read the message, obtain a correctly exported TIFF from the image provider, and import it again.

## 2. Confirm channels and sample age

Under **Channel mapping**, confirm any prefilled choices or assign C1, C2, and the other source channels to **DAPI**, **eGFP**, and **GFAP**. Choose **Not included** for an absent marker. Include DAPI and at least one of eGFP/GFAP. For **Target channel**, choose both its marker and its source channel. Assign each selected source channel to only one marker; unassigned channels are ignored.

<!-- leap-media:start channel-mapping -->
<p align="center">
  <a href="images/channel-mapping.png"><img src="images/channel-mapping.png" width="880" alt="The controls show the source channels assigned to DAPI, eGFP, GFAP, and the target marker."></a>
</p>
<p align="center"><em>KCNN2 is selected as the target marker in this example.</em></p>
<!-- leap-media:end channel-mapping -->

Channel names can prefill a choice, but you must confirm what was stained. Display colors do not identify markers. Consult the image provider if a channel's identity is unknown.

With eGFP, **Automatic** under **Sample Age** selects a processing profile from image morphology. If the sample category is known, you can choose **Mature** or **Neonatal**. The route with GFAP as the sole structural channel is for **mature samples only**, using either Automatic or Mature. Importing another image resets the selection to Automatic.

## 3. Start the analysis

Click **Start analysis** in the analysis-status panel. Project Leap opens the original TIFF in read-only mode and creates calibrated, single-channel working copies in a separate task folder. It then selects the analysis depth and proposes Whole Cell, Soma, and Processes ROIs.

If Start analysis is unavailable, check the displayed module status, required series/time selection, channel assignments, and GFAP-only age setting. During analysis, keep Project Leap and Fiji open. While the status shows **Starting Fiji**, wait for the reviewer to become ready. When the status becomes **Awaiting Fiji review**, click **Review in Fiji** to bring Fiji forward.

<!-- leap-media:start awaiting-fiji-review -->
<p align="center">
  <a href="images/awaiting-fiji-review.png"><img src="images/awaiting-fiji-review.png" width="280" alt="Project Leap is waiting for review in Fiji."></a>
</p>
<p align="center"><em>Project Leap is waiting for review in Fiji.</em></p>
<!-- leap-media:end awaiting-fiji-review -->

## 4. Choose direct measurement or ROI review in Fiji

In **Astrocyte ROI Reviewer**, choose how to proceed:

- **Measure Now** measures the automatically generated ROIs without entering the editing workflow. The program then validates and saves the results; continue to step 6 to read them.
- **Review ROIs** opens the linked views and editing controls described below.
- **Cancel Analysis**, or closing this initial dialog, cancels the run.

With **Review ROIs**, three managers open: **Whole Astrocyte Cell ROI Manager**, **Astrocyte Soma ROI Manager**, and **Astrocyte Processes ROI Manager**. These control whole-cell regions, cell bodies, and processes. Each has a Composite view and a Raw Grayscale view, giving six views of the same image. **Astrocyte ROI Reviewer-Waiting** contains the completion and recovery controls.

<!-- leap-media:start fiji-roi-managers -->
<p align="center">
  <a href="images/fiji-roi-managers.png"><img src="images/fiji-roi-managers.png" width="880" alt="Fiji displays the composite image beside the Whole Cell, Soma, and Processes ROI managers."></a>
</p>
<p align="center"><em>Fiji displays the composite image beside the three linked ROI managers.</em></p>
<!-- leap-media:end fiji-roi-managers -->

Click a cell's row in any manager to highlight it across the views. **Show ROI Images** brings that manager's paired images forward. In an active image, press **+** or **−** to zoom; hold **Space** and drag to pan. For multiple selection, click the first row and Command-click additional rows.

Check that the outlines follow the intended cell structures and exclude unrelated cells and background. Use the raw grayscale views to inspect the target signal. Recheck the selected IDs after editing because numbering changes.

## 5. Correct only the regions that need changes

| What you see | Where to act and what follows |
|---|---|
| An unwanted cell | Select its row in any manager and click **Delete Selected ID(s)**. All three regions belonging to that cell are removed. The last remaining cell cannot be deleted; if no valid cells remain, use **Cancel Analysis**. |
| One cell represented by separate IDs | In the Soma manager, select at least two rows and click **Merge Selected Soma IDs**. The program automatically checks whether the selected Soma boundaries form a connected proximity chain with gaps no greater than **1.0 µm**. It retains the existing ROIs if the distance condition fails. After a successful merge, inspect all three regions. |
| Multiple cells in one whole-cell ROI | Select exactly one row in the Whole Cell manager and click **Split Selected Whole Cell**, when available. The program searches for one additional supported DAPI nucleus and recalculates two cells. Inspect the result; insufficient evidence can cause rejection. |
| A Soma ROI that is too small | Select exactly one row in the Soma manager and click **Enlarge Selected Soma**, when available. The program recalculates the boundary from local evidence and updates the other regions with it. |
| Unwanted process areas | Open **Trim Processes** in the Processes manager and follow the draft-and-preview steps below. |

To trim processes:

1. In any Composite view, draw a freehand area around the unwanted region and release. You do not need to preselect a cell; a stroke can affect several cells.
2. Click **Preview Trim**. Inspect the affected IDs and the yellow area proposed for deletion. Formal ROIs are updated when you apply a valid draft with **Confirm Trim**. After this first preview, further drawing and draft changes update the preview automatically.
3. Use **Clear Cell Draft** to remove the selected affected ID's draft, or **Undo** to reverse a draft action. **Cancel** discards the entire open draft.
4. Wait for the preview to reflect your latest edits, then click **Confirm Trim**. Each trim must remove some process pixels, leave part of the Processes region in every affected cell, and avoid creating new breaks between the remaining processes and Soma. If the draft is rejected, adjust it and preview it again. Once you confirm, Fiji removes the selected pixels from Whole Cell and Processes together and preserves Soma.

<!-- leap-media:start trim-processes-preview -->
<p align="center">
  <a href="images/trim-processes-preview.png"><img src="images/trim-processes-preview.png" width="880" alt="Trim Processes shows the affected cell ID and the draft controls."></a>
</p>
<p align="center"><em>Trim Processes lists the cell affected by the draft.</em></p>
<!-- leap-media:end trim-processes-preview -->

When **Cell Edit: ready** appears, processing has ended. Read the outcome message and inspect the regions; rejected attempts retain the prior ROIs. To stop Split or Enlarge processing, click **Cancel Cell Edit** and wait for cancellation to finish. To undo an applied edit, close Trim, wait for any processing to end, and click **Revert** in the Waiting window. Repeated clicks undo applied edits in reverse order; one confirmed Trim session is reverted as a whole. Trim's Undo operates only on its open draft.

## 6. Complete measurement and read the results

If you entered **Review ROIs**, finish any editing first. If Trim is open, apply a valid draft with **Confirm Trim** or close it with **Cancel**; use Cancel for an empty draft. Wait for processing or cancellation to finish, then click **Finish Review and Measure** in **Astrocyte ROI Reviewer-Waiting**.

<!-- leap-media:start finish-review-and-measure -->
<p align="center">
  <a href="images/finish-review-and-measure.png"><img src="images/finish-review-and-measure.png" width="880" alt="The Waiting window has buttons to finish review and measure, or revert edits."></a>
</p>
<p align="center"><em>The Waiting window has buttons to finish review and measure, or revert edits.</em></p>
<!-- leap-media:end finish-review-and-measure -->

After either **Measure Now** or **Finish Review and Measure**, Project Leap continues automatically. Once the results and final run details are saved, the workspace returns to an empty input state. Open **Jobs & Results**, select the completed analysis, and click a file or **Open results folder**.

Open `IHC_2D_Fluorescence_Results.xlsx` and choose **Whole Cell**, **Soma**, or **Processes**. Each row contains one cell's measurements in that region. `Astrocyte_ID` matches the overlay label. `Mean` is the average pixel intensity in the ROI; `Median` is its middle pixel intensity. `Manual_Review_Used` records whether **Review ROIs** was entered. **Review Audit** records the edits applied and reverted during that workflow.

Measurements use the target channel's raw grayscale values, including background signal, in a two-dimensional maximum-intensity projection of the selected Z range. The target intensities receive no background subtraction or intensity normalization; display colors do not alter them. The workbook records the projection and Z range.

The program validates and saves these six files together:

| File | Contents |
|---|---|
| `IHC_2D_Whole_Astrocyte_Overlay.png` | Whole-cell outlines and IDs |
| `IHC_2D_Astrocyte_Soma_Overlay.png` | Soma outlines and IDs |
| `IHC_2D_Astrocyte_Processes_Overlay.png` | Process outlines and IDs |
| `Astrocyte Fluorescence Intensity Report.txt` | Analysis settings, selection details, and run report |
| `IHC_2D_Fluorescence_Results.xlsx` | Measurements for all three regions and the edit record |
| `IHC_2D_ROI_Archive.zip` | Final label masks, ImageJ ROIs, calibration, identities, and their correspondence to the measurements |

The report filename shown above applies to new analyses in Project Leap v1.0.1 or later. Earlier results may still contain `IHC_2D_Analysis_Report.txt`.

Keep both the result folder and the original TIFF. Extract the ROI archive to inspect the final label masks or ImageJ ROIs. Project Leap currently has no shortcut to resume ROI editing in a completed fluorescence task.

## 7. Handle a stopped run or maintain the module

After cancellation or failure, return to the module, resolve the reported error, and click **Start analysis** to begin a new run. For the current task, scroll to **Run details** below the analysis controls to inspect its status and run log. For a saved task, open **Jobs & Results**, select the task, and click **Expand** beside **Run details** to read its saved summary. A `z_step_limit` message means the eGFP route cannot fit its required depth windows in this stack. Use an acquisition with sufficient depth and retain its recorded slice spacing. `z_selection_ambiguous` means the highest position scores tie and no position was selected.

If Project Leap closes while its background process remains alive, reopening the application can reconnect to that task. If the process has exited, the task may be marked interrupted; start a new run after addressing the cause.

If the module needs repair, open **Modules & Maintenance** and click **Check and Repair** on the fluorescence module. The progress bar appears only on that module’s card, even while the app checks shared components. Repair restores the installed version. To get a newer version, use **Check for Updates**.

Project Leap checks its managed Fiji before analysis. This module uses Fiji’s verified bundled Java and disables ImageJ’s automatic update check during review. If Fiji verification fails, use **Check and Repair**; manage updates to this copy through Project Leap.

Use the app’s cleanup controls to remove temporary data. Before deleting a task, export any results you want to keep. Deleting a task removes its managed data and results. The original TIFF and exported copies stored outside the task folder remain in place.
