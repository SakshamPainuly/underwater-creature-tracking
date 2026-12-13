# Kaggle preprocessing and training

## U-Shape Transformer model audit and inference

[Lobster_UShape_Transformer_Enhancement.ipynb](Lobster_UShape_Transformer_Enhancement.ipynb)
reproduces the linked Kaggle U-Shape Transformer inference path. It samples lobster
images, saves the model-native 256×256 output plus an output resized to each original
image, displays side-by-side comparisons, and packages results into a ZIP. Attach the
model input containing `generator_795.pth` used by the source notebook, or enable Kaggle
Internet so the official repository can be cloned. The checkpoint is intentionally not
bundled. See the [audit](../research/lobster_enhancement_2026-09-22/audit_kaggle_ushape.md).

## Selected enhancement: strongest-channel grayscale

[Lobster_Strongest_Channel_Grayscale.ipynb](Lobster_Strongest_Channel_Grayscale.ipynb)
reproduces the grayscale alternative selected by the user: highest-mean RGB channel,
1st–99th percentile stretch, and 50% CLAHE (clip 1.5, grid 8×8). It is self-contained.
Import into Kaggle, Add Input, and Run All on CPU with Internet off.

The default processes 100 randomly selected unique images. Set `SAMPLE_SIZE = None`
to process all unique readable inputs. Every output retains full resolution and saved
border pixels. The notebook displays before/after comparisons and creates a downloadable
ZIP with enhanced PNGs, comparison sheets, gallery, settings and an input/output manifest.
Labels are not copied or renamed; the manifest links hashed output names to source names.
Constant-channel and empty-scene inputs are explicitly handled.

## Compare all three papers on one random sample

[Lobster_Compare_Three_Papers_100_Images.ipynb](Lobster_Compare_Three_Papers_100_Images.ipynb)
combines the 2012 fusion, ACCDF and 2018 priority implementations. Import this single
file into Kaggle, attach the image dataset, and Run All on CPU. It selects up to 100
readable unique images with seed 42 and processes only that sample with each method.
All four columns (including raw) use the same images and original-scene evaluation mask.

It saves every comparison sheet, a browsable HTML gallery, full-resolution variants,
sample/settings manifests, UCIQE-variant scores, paired rankings, clipping diagnostics
and an optional manual readability rating template. Six comparisons display inline by
default; `PREVIEW_COUNT` changes that without changing the sample size. Formulas and
limitations are inside the notebook. The metric leader is provisional: saturated or
noisy results can outscore images that are easier to interpret. The original can win.

Download the complete output run folder to keep gallery images together. For manual
ratings, use only the exact image sample and method settings that were originally
rated; do not reuse sample-number-only ratings after changing the seed or dataset.

## First-priority research paper: Ancuti 2018

[Lobster_Priority_Ancuti_2018.ipynb](Lobster_Priority_Ancuti_2018.ipynb) is a standalone
Kaggle notebook implementing the 2018 compensation/white-balance, gamma, normalized
unsharp masking and three-weight fusion design. It includes formulas, explicit
implementation choices, original/enhanced displays, and full-resolution batch export.
Import it into Kaggle, Add Input, then Run All; CPU is sufficient and Internet is not
required. It is distinct from the 2012 notebook below.

The notebook was executed locally on seven full-resolution lobster review frames and
checked with ZIP/corrupt inputs and six numerical edge fixtures. Hosted Kaggle execution
has not been performed. [Final result and matched crop](../artifacts/priority_ancuti_2018_review/final_result_preview.jpg),
[all seven comparisons](../artifacts/priority_ancuti_2018_review/all_seven_comparison.jpg),
and [verification](../artifacts/priority_ancuti_2018_review/verification.json) are saved.
The strong green cast is reduced, but several outputs remain flat/hazy and often nearly
achromatic because the original colour channels are severely depleted. This is not
proof of true-colour recovery or improved detection performance.

## Paper 1 and Paper 17 enhancement notebooks

Use [Paper 1 — bounded 2012 fusion](Lobster_Paper_01_Fusion_2012.ipynb) or
[Paper 17 — ACCDF](Lobster_Paper_17_ACCDF.ipynb) for the two standalone paper-based
experiments. Both include formulas, original/enhanced displays and full-image batch
export. Upload either notebook to Kaggle, attach the dataset, and Run All on CPU.
See [setup, implementation choices and verification](PAPER_NOTEBOOKS.md).

## Green image enhancement comparison (start here for new preprocessing)

Upload **`Lobster_Green_Enhancement_Lab.ipynb`** as a separate Kaggle notebook and
attach the existing extracted dataset. This notebook is self-contained, with
readable Python functions in cells. Run from the top. It does not require either
older notebook or separate Python uploads. These OpenCV methods use CPU; zero GPU
utilization during this experiment is expected.

The default comparison includes original images, the current preprocessing,
balanced color/contrast, mild multiscale fusion, and stronger multiscale fusion.
The new algorithms are an **adaptation inspired by Ancuti et al., Color Balance
and Fusion for Underwater Image Enhancement (TIP 2018)**, not an exact paper
reproduction. They do not use a learned enhancement model. New profiles default
to no denoising to make fine-detail changes easier to inspect.

In **Choose images**, adjust `DATA_ROOT` only if the attached dataset path differs.
Alternatively, set `CUSTOM_IMAGE` to one original image and `CUSTOM_LABEL` to its
YOLO label file if available. An unlabeled custom image is not assumed negative.
The default dataset review uses training/validation images from different
deployments, including a confirmed negative. All profiles preserve geometry.

Outputs include five full-resolution clean PNGs per image, comparison figures
with identical lobster crops, before/after stage figures, descriptive brightness,
contrast and clipping diagnostics, editable review notes, settings and portable
processing source. Yellow boxes in figures are human annotations, not predictions.
Download the review ZIP shown in the output cell or save Kaggle version outputs.
The settings are initial experimental choices, not empirically tuned parameters.

`EXPORT_DATASET=False` keeps the run to previews. To prepare one candidate for
future training, choose `SELECTED_PROFILE` and enable export. This saves an entirely
new dataset, unchanged labels, the same deployment splits, a manifest, profile,
processor and YOLO YAML. Use that YAML directly in the subsequent training
experiment. **The older full notebook's preparation cell would recreate its old
processing**; do not concatenate notebooks or feed enhanced images into its raw
preparation step. Archive the new profile with the trained checkpoint and apply it
once to original images during inference. Export is optional and no training starts
in this lab.

Local verification: `test_enhancement_lab.py` checks raw identity, the legacy
baseline, deterministic output, border/geometry preservation, odd-sized pyramid
reconstruction, invalid settings, exclusion of test images, notebook definition
execution, portable source export and deployment-safe dataset export. The separate
`verify_enhancement_lab.py` runs all notebook code cells in actual IPython with a
local image, then creates additional real Set 100 / Set 2000 review images. Neither
check establishes YOLO accuracy improvement or calibrated color recovery.

Maintainable sources are in `enhancement_lab.py`. The notebook builder
`build_enhancement_notebook.py` emits an apply_patch patch; it copies functions into
ordinary cells, rather than embedding module code in strings executed at runtime.

Paper: https://doi.org/10.1109/TIP.2017.2759252

## Full experiment notebook

`Lobster_Full_Experiment.ipynb` extends the original notebook with training, optional three-trial hyperparameter screening, validation-only confidence selection, held-out test evaluation, per-deployment results, visual error review, and a portable model bundle. Upload only this notebook and attach your existing dataset. All functions are readable, editable Python cells; there are no embedded source-string loaders or notebook imports of helper modules.

Set `RUN_EXPERIMENT=True` after inspecting preprocessing previews. `DO_TUNING=False` starts one baseline; setting it to True adds three 8-epoch trials before a fresh final training run. Candidate ranking uses validation mAP50-95. The test set is used only after selection. The custom small-object metric is explicitly defined in the report and is not COCO AP-small. No improvement over the raw baseline is claimed without a matched experiment.

Sixteen local regression tests cover one-to-one detection matching, background handling, confidence threshold selection rejecting test data, and actual execution of notebook definitions. The export test emulates IPython cell history and verifies that the exported processor produces identical pixels. Kaggle GPU training and numerical accuracy results remain to be run in the user's notebook. Save Kaggle version outputs and download the results before session termination. Rerunning training starts a fresh experiment; automatic resume is not implemented.

The bundle's `predict_raw.py` applies the archived preprocessing settings and chosen confidence threshold to raw images. It is separate from the earlier Mac video pipeline.

## Original preprocessing notebook

Import `Lobster_Preprocessing_Training.ipynb` into Kaggle. It is self-contained: configuration, preprocessing, dataset preparation, and preview functions are normal Python cells and do not need separate uploads. Execute the definition cells in order, followed by the preview and training cells.

The only generated Python files are portable model-side exports, reconstructed from the executed definitions using IPython cell history. They are not required to run notebook processing. Keep each definition in its own Python cell. If preprocessing code changes, rerun that definition cell and dataset preparation before retraining so the exported processor matches the training images.

Attach the private `underwater-lobster-detection` dataset containing the already-extracted 2,105 PNGs and 1,864 labels. Enable GPU and Internet. Run the cells in order. The notebook shows before/after comparisons for every preprocessing stage before converting the dataset. Change `RUN_TRAINING = False` to `True` in the training cell only after reviewing the previews.

Pipeline: conservative black-border mask, capped gray-world white balance, mild bilateral denoising, and luminance CLAHE. Geometry is preserved. All three splits receive the same processing. Augmentations are applied by YOLO during training only. The chosen training settings are initial settings, not empirically tuned hyperparameters.

The corrected split groups complete deployments (45 in the supplied dataset), not individual camera clips. Do not compare metrics directly with the older Mac split. Keep the original baseline run for a comparison on identical splits.

Download the generated results ZIP after training, retaining `weights/best.pt`, `weights/preprocessing.json`, and `weights/underwater_processing.py` together. The notebook includes an example that preprocesses a raw image using the saved profile before prediction. Existing Mac inference does not automatically load this profile; it needs that integration before using the enhanced model on raw videos.

Validation performed locally: all supplied filenames and annotation text; seven regression tests; six real-image preparation checks with unchanged label files and image dimensions; generated stage preview inspection. The full Kaggle GPU training has not been run by the assistant.

References: [OpenCV CLAHE](https://docs.opencv.org/4.x/d5/daf/tutorial_py_histogram_equalization.html) and [Ultralytics training](https://docs.ultralytics.com/modes/train/).
