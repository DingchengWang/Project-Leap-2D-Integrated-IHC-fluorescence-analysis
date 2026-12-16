# Project Leap 2D — Integrated IHC fluorescence analysis

[中文](README_中文.md) · [Project Leap website](https://dingchengwang.github.io/Project-Leap/en/) · [User guide](docs/guide.en.md) · [Methods](docs/methods.en.md)

Project Leap 2D delineates whole-cell, soma, and process regions in multichannel immunohistochemistry (IHC) images of astrocytes. It combines open-source segmentation models with Project Leap's original method for defining regions of interest (ROIs). A customized Fiji (ImageJ) workflow then measures multiple target-channel fluorescence metrics within these regions. Researchers can measure the automatically generated regions directly or review and edit them before measurement.

This repository contains the source code and documentation for **Astrocyte Fluorescence Intensity Measurement v1.1.2**. The [user guide](docs/guide.en.md) shows the interface in **Project Leap v1.0.1**. See the [changelog](CHANGELOG.md) for changes to the module.

<!-- leap-media:start whole-cell-result -->
<p align="center">
  <a href="docs/images/whole-cell-overlay.png"><img src="docs/images/whole-cell-overlay-preview.png" width="880" alt="This example overlay shows Whole Cell outlines and cell IDs."></a>
</p>
<p align="center"><em>This example overlay shows Whole Cell outlines and cell IDs.</em></p>
<!-- leap-media:end whole-cell-result -->

## Prepare an image and install the module

Install [Project Leap](https://dingchengwang.github.io/Project-Leap/en/downloads/) on an **Apple Silicon Mac running macOS 27 or later**. In **Modules & Maintenance**, find **Astrocyte Fluorescence Intensity Measurement** and click **Install analysis module**. Project Leap installs the required scientific runtime, models, and Fiji. Wait for **Module ready** before starting an analysis.

If the module is already installed, go to **Settings → Software updates → Check for Updates**. Project Leap offers new module versions once they appear in its update catalog. A release may appear on GitHub first.

Use one calibrated, multichannel `.tif` or `.tiff` file. Include DAPI, at least one structural marker (eGFP or GFAP), and one target marker (KCNN1, KCNN2, KCNN3, or KCNJ10), each in a separate channel. Export microscope data with the Z axis, pixel dimensions, and Z spacing intact. Merged RGB images are unsuitable. If GFAP is the only structural marker, use mature samples only.

## Analyze and review

The module uses DAPI plus eGFP and/or GFAP to select analysis depth and generate linked whole-cell, soma, and process regions. Project Leap prepares the single-channel working images automatically, so you can import the multichannel TIFF directly. In Fiji, choose **Measure Now** to measure the proposed regions or **Review ROIs** to inspect and adjust them first.

The [user guide](docs/guide.en.md) covers image preparation, analysis, ROI editing, and results. [Methods](docs/methods.en.md) explains how the regions and measurements are calculated.

## Read and retain the results

Each completed run saves three PNG overlays, a TXT report, an XLSX workbook, and `IHC_2D_ROI_Archive.zip`. The workbook reports area and fluorescence measurements for Whole Cell, Soma, and Processes, together with cell IDs, the selected Z range, and the review record. Measurements use the target channel's two-dimensional maximum-intensity projection over the selected Z range. Fiji measures the original grayscale values, including background signal, without subtracting the background or normalizing intensities.

The ROI archive preserves final label masks, ImageJ ROIs, and their correspondence to the measurements for inspection or extraction. Keep both the result folder and the original TIFF.

## Legacy v1.0.1 script package

The standalone script package remains available for its existing users. Its installation, input handling, and system requirements are described in its own documentation:

- [v1.0.1 Release](https://github.com/DingchengWang/Project-Leap-2D-Integrated-IHC-fluorescence-analysis/releases/tag/v1.0.1), [installation ZIP](https://github.com/DingchengWang/Project-Leap-2D-Integrated-IHC-fluorescence-analysis/releases/download/v1.0.1/Project-Leap-2D-V1.0.1.zip), and [repair manifest](https://github.com/DingchengWang/Project-Leap-2D-Integrated-IHC-fluorescence-analysis/releases/download/v1.0.1/Project-Leap-2D-V1.0.1.manifest.json).
- [Installation instructions](distribution/INSTALL_English.md) and [legacy application manual](<Project Leap 2D V1.0.1/README/README EN.md>).
- [`Project Leap 2D V1.0.1/`](<Project Leap 2D V1.0.1/>) retains `Run Analysis.command`, `Repair.command`, and `Manual Command.txt`. The legacy `Repair.command` uses the exact v1.0.1 Release and its matching assets.

The legacy package requires backed-up, presplit input copies in `Sample Image` and moves successfully processed inputs to macOS Trash. Follow that package's manual when using it. GitHub's **Code → Download ZIP** provides a source snapshot; application installers are available from the website.

## Source and attribution

Current module code is in [`engine/project_leap_2d/`](engine/project_leap_2d/), with module tests in [`tests/`](tests/). The [Project Leap repository](https://github.com/DingchengWang/Project-Leap) contains the desktop interface and component management. The preserved legacy package and its distribution tools remain separate from the current module.

Dingcheng Wang developed the original research requirements, biological interpretations, analysis methods, and cell parameters. GPT-5.6 Sol / GPT-6 Astra assisted with code implementation, debugging, packaging, and documentation. See [About Project Leap](https://dingchengwang.github.io/Project-Leap/en/about/) for the research context and the roles of upstream tools.

Original project code uses the [Apache License 2.0](LICENSE). Third-party software and models retain their own terms; sources, licenses, and requested citations are listed in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) and [`LICENSES/`](LICENSES/).
