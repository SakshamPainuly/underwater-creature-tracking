# Two paper-based lobster enhancement notebooks

1. [Paper 1 — bounded Ancuti 2012 fusion](Lobster_Paper_01_Fusion_2012.ipynb)
2. [Paper 17 — ACCDF](Lobster_Paper_17_ACCDF.ipynb)

Import either notebook into Kaggle, attach the image dataset using **Add Input**, and
select **Run All**. CPU is sufficient; Internet is not required. Each notebook is
self-contained and needs no other file from this repository. Both include formulas,
source links, implementation choices, original/enhanced previews, intermediate stages,
and a batch export cell. They do not train a detector.

Inputs are discovered recursively under `/kaggle/input`, including images inside ZIP
archives. Set `IMAGE_FILTER` if several datasets or both ZIP and extracted copies are
attached. Set `MAX_IMAGES=20` for an initial trial, then `None` for the full dataset.
`PREVIEW_COUNT` controls the number of displayed comparisons, not the batch size.
`PREVIEW_CROP=(x0,y0,x1,y1)` adds matched detail views without cropping output files.

Outputs go to `/kaggle/working/paper_01_fusion/<run>/` or
`/kaggle/working/paper_17_accdf/<run>/`. Each run contains enhanced PNGs in `images/`,
`settings.json`, and `manifest.jsonl` mapping source names to output names, timings,
diagnostics and any errors. Hash suffixes distinguish matching basenames. Label files
are not renamed/copied; use the manifest to associate existing labels with outputs.
Dimensions and stored pixel orientation are unchanged. Each run gets a separate folder.

## Reproduction boundaries

These are documented paper-guided implementations, not verified replicas of author
code. The 2012 notebook explicitly defines a bounded white-balance mapping where the
paper supplies an adjusted illumination expression but no complete pixel mapping.
It uses the 2012 white-balance/denoise/contrast branches, not the 2018 gamma/sharpening
branches. Both disclose their shared weight scaling and aggregation choices.

ACCDF implements dominant G/B channel selection, the top-10% background estimate,
transmission clipping to [0.3,0.9], restoration, channel-dependent CLAHE/stretching,
and fusion. Its optional HSV operation is off by default because the paper's narrative
does not fully specify that step. The notebook explains the optional implementation.
Range stretching uses observed valid-pixel minimum/maximum after CLAHE. Constant or
almost constant channels are not expanded. These decisions remain visible in code.

The paper sources and numerical formulas are inside each notebook. Neither method
can recover reliable colour from a channel with essentially no recorded signal.

## Local verification

Both notebooks are executed cell by cell with a local Jupyter kernel against seven
existing full-resolution lobster review frames, a ZIP-contained odd-size image and an
intentionally unreadable file. Checks cover displayed PNG outputs, saved file geometry,
border preservation, deterministic output, constant/depleted channels, identity fusion,
zero output blend and unchanged source files. See
[verification record](../artifacts/paper_notebook_review/verification.json) and
[three-column comparison](../artifacts/paper_notebook_review/comparison.jpg).

This verifies the actual notebook code locally; a hosted Kaggle session has not been run.
The upload notebooks are cleared of local test paths and outputs. Executed test copies
are stored separately under `artifacts/paper_notebook_review/`.

Visual review of these seven samples favors the bounded Paper 1 implementation as
the first candidate: several lobster outlines and scene details are easier to see.
The ACCDF implementation substantially darkens several frames even after explicit
range stretching, so it remains an experimental comparator. The most depleted frame
retains a strong green cast under Paper 1. These are qualitative observations on a
small existing sample, not measured detection improvements or a ranking of the papers.

Rebuild: `python kaggle/build_paper_notebooks.py` (requires nbformat).
The local verifier is `kaggle/verify_paper_notebooks.py`; its kernel interpreter path
is specific to the machine used for this review, not required by the upload notebooks.
