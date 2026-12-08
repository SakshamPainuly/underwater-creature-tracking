# Underwater lobster enhancement: research audit

Research cutoff: 22 September 2026. Purpose: make the current lobster images easier to interpret while preserving evidence useful for detection.

**Decision: begin with bounded colour correction and mild luminance contrast, then compare conservative multiscale fusion. Keep original images as the reference and detector baseline. Learned enhancement is a second-stage benchmark, not yet a justified replacement.**

This is a targeted evidence map of 35 freely readable papers, with a deeper audit of the decision-critical studies. It is not an exhaustive collection of every underwater-enhancement paper ever published. The field contains many more variants; no claim of database-complete or PRISMA-style coverage is made. The catalogue explicitly distinguishes detailed audits, focused section reads and initial screening. No paper establishes a winning preprocessing method for this exact lobster dataset.

[Paper-by-paper catalogue](CATALOGUE.md) contains free reading links, local PDF links where available, relevance decisions and limitations. [Machine-readable catalogue](catalogue.json), [download manifest](download_manifest.json) and [sample measurements](sample_observations.json) accompany it. PDF text extracts are navigation aids; the original papers remain the source of record.

## What the current images actually need

I inspected the existing 20-frame contact sheet, a full-resolution raw frame and the existing five-method comparison for `18_ALRA_07_CW_20220613_GP050284_29667`. I also measured seven saved raw review samples. These samples were already selected by the project, so they are not a random or representative dataset-wide audit.

The existing manifest reports 2,105 images: 1,864 positives and 241 documented negatives. These are existing project counts, not a new exhaustive validation of images or labels.

The reviewed images show severe green casts, limited lobster/seabed separation, fine structures that are easy to lose, and black optical borders in some frames. Some lobsters are small relative to the 1920-pixel-wide frame. Colour correction can reveal existing intensity differences; it cannot reconstruct measurements that were never captured.

For example, the saved raw sample `06_HERR_10_CW_20200905_GP123167_04951` has mean RGB values approximately **3.78, 195.94, 0.09** after excluding pixels whose maximum channel value is at most 8. This is a strong indication of very little blue-channel signal in that sample, not a measurement of water chemistry or proof that every blue pixel is zero. Multiplying that channel aggressively is unlikely to recover reliable colour. The sample `18_ALRA_07_CW_20220613_GP050284_29667` has means approximately **21.96, 156.51, 50.90**, leaving a different correction problem. A universal aggressive channel gain is therefore poorly motivated.

The existing comparison shows a more visible lobster silhouette after balanced correction/fusion, but the animal remains soft and seabed texture also strengthens. This is a qualitative observation of pre-existing outputs, not a new blind readability experiment or measured detection improvement.

## Ranked decision

| Order | Candidate | Expected usefulness here | Main acceptance condition |
|---|---|---|---|
| 0 | Original RGB | Essential control and source evidence | Preserve unchanged copies |
| 1 | Bounded colour balance + mild luminance CLAHE | Most direct response to the green cast and weak local contrast | Better lobster visibility without clipping, halos or lost appendages |
| 2 | Conservative Ancuti-style multiscale fusion | Strong practical fit; no clean paired targets or depth required | Beats simpler correction on lobster crops, not just whole-frame appearance |
| 3 | ACCDF adaptive correction/fusion | Relevant independent classical comparator | Stable across green-heavy, dim and relatively clear deployments |
| 4 | Water-Net, FUnIE-GAN and WWE-UIE | Established baseline, speed baseline and recent efficient challenger | Preserve native detail and outperform the classical candidates locally |
| 5 | Ucolor, U-shape Transformer, AutoEnhancer, UIE-UnFold | Broader learned quality comparison | Added complexity earns a reproducible benefit |
| Conditional | UVE-Net/UVEB, UnDIVE, T-PhISH-Net | Relevant if original adjacent video frames are available | No flicker, motion ghosting or tracking regression |
| Defer | Sea-Thru | Strong physical restoration research | Obtain reliable range maps and suitable image calibration first |
| Defer | LOBSTgER-enhance / generative reconstruction | Potential photographic usefulness | Not a source of new anatomical evidence or automatic annotation truth |

These are project-specific judgments, not published rankings. Mild luminance CLAHE is a proposed component baseline; the Ancuti paper is not being claimed as the origin of CLAHE.

## Decision-critical paper audits

**Ancuti et al., 2018 — best immediate research foundation.** The method uses compensated, white-balanced input branches and multiscale fusion to improve exposure and detail. Its validation includes segmentation and feature matching, which are useful evidence but different from lobster detection. The local `kaggle/enhancement_lab.py` explicitly identifies its implementation as an adaptation. We should retain that distinction when reporting experiments. My recommendation is to compare its mild profile against the simpler balanced-contrast profile, with sharpening and blending varied independently. [Free author manuscript](https://research.dial.uclouvain.be/entities/publication/a36d0652-c8d0-4b14-8c67-7b136c4e12ba).

**Zhao et al., ACCDF — useful lobster example, limited task evidence.** Figure 16C specifically discusses lobster-head detail. The paper also acknowledges abnormal colours in other examples, and its own metric tables do not make it a uniform winner. This supports testing adaptive correction, not claiming a validated lobster detector improvement. [Open paper](https://www.frontiersin.org/journals/marine-science/articles/10.3389/fmars.2022.1058019/full).

**Wang et al., 2023 — the strongest reason to keep a raw baseline.** The study compares 18 enhancement algorithms with seven detectors and includes retraining, rather than only feeding new-looking images to an unchanged detector. It reports better raw-domain detection. Its underwater benchmark differs from this lobster dataset, so the defensible conclusion is that visual improvement must not be substituted for detection evidence. [Paper](https://arxiv.org/abs/2311.18814).

**Awad et al., unified framework — distinguish an oracle from an implementable selector.** Its best-variant analysis chooses original or enhanced images using their ground-truth detection performance. This illustrates potential benefit but does not supply a selector that knows the best version at deployment. A real selector must be trained/tuned without test labels. The earlier 2024 study and this later article share authors, data and research lineage; treating them as two independent replications would overstate evidence. [2026-volume article](https://www.mdpi.com/2313-433X/12/1/18), [2024 preprint](https://arxiv.org/abs/2411.14626).

**Saleem et al., 2026 — promising experiment, qualified evidence.** Table 2 reports raw-test mAP@50 of 0.84677 for baseline and 0.87388 for original+TUDA training: a **2.711 percentage-point** increase. However, the paper describes randomly splitting overlapping tiles after tiling, raising a possible shared-scene leakage issue; this audit does not establish that leakage actually occurred. Results use single runs. Doubling training samples at the same epoch budget also changes exposure/update counts. Enhanced-only training evaluated on raw images tests domain mismatch, not matched enhanced training/inference. These limitations motivate our deployment-grouped, matched-budget replication. [Workshop paper](https://openaccess.thecvf.com/content/WACV2026W/WVAQ/papers/Saleem_Enhancement_as_Augmentation_Improving_Detection_in_Highly_Degraded_Underwater_Images_WACVW_2026_paper.pdf).

**LOBSTgER-enhance, 2026 — relevant name and species, different objective.** The preprint uses roughly 2,500 photographs including roughly 300 American lobster images, with synthetic corruption and generative reconstruction. Its results emphasize photographic enhancement and inpainting; I found no lobster-detection trial. The nominal small model also depends on a pretrained latent autoencoder. The author website describes research/education code availability, whereas the inspected repository README states all rights reserved; weights and reuse terms need verification before implementation. My decision is to defer this for detection preprocessing, particularly where tiny appendages or occluded anatomy matter. [Paper](https://arxiv.org/abs/2602.05163), [repository](https://github.com/mentzelopoulos/Latent_UnderWater_Diffusion).

**Sea-Thru, 2019 — valuable physics, missing inputs.** Range maps are central to its method. The study also uses controlled capture/linear-image considerations and evaluates colour correction rather than lobster recognition. I did not identify corresponding range maps in this project. Monocular estimated depth would introduce another model and must not be presented as equivalent to measured depth. [Paper](https://openaccess.thecvf.com/content_CVPR_2019/papers/Akkaynak_Sea-Thru_A_Method_for_Removing_Water_From_Underwater_Images_CVPR_2019_paper.pdf).

**UIEB/Water-Net — useful benchmark, imperfect truth.** UIEB references were chosen from enhanced versions. Consequently, PSNR/SSIM against those references reward agreement with a preferred rendering, not necessarily physical colour accuracy. Published datasets and weights can help bootstrap testing, but transfer to green seabed footage remains unproven. The author's dataset page limits use to academic/non-commercial purposes and forbids redistribution. Free reading, free code access, available weights and unrestricted use are separate questions. [Paper](https://arxiv.org/abs/1901.05495), [author resources](https://li-chongyi.github.io/proj_benchmark.html).

## Audit of the existing preprocessing

Two distinct implementations exist and should not be conflated:

- `underwater_lobster/preprocess.py` can apply a fixed central circular mask, unconstrained mean-channel balancing, luminance CLAHE and Gaussian blur. A fixed circle can erase real scene content; balancing nearly empty channels can amplify artifacts; Gaussian blur may weaken thin lobster features. These are code-level risks inferred from the implementation, not measured failures across all data.
- `kaggle/underwater_processing.py` and the enhancement lab have more conservative controls, including bounded gains and border handling. The enhancement lab defaults denoising off and already exposes balanced and fusion profiles. They provide a practical starting point for ablation, but must be assessed at the same training/inference settings.

Use a valid-scene mask for estimating colour statistics. Do not count optical black borders as dark water when estimating haze. Preserve geometry unless a crop/rescale is explicitly reflected in the bounding boxes. Do not apply true-label-dependent local enhancement: that information is unavailable for unknown images at inference.

A useful additional control is green-channel grayscale, replicated into three channels if needed by the detector. This is a proposed diagnostic for these unusually depleted channels, not a literature-proven winner. It tests whether surviving shape/texture matters more than reconstructed colour.

## Concrete evaluation before choosing a production method

**Phase 1: human readability.** Select roughly 60–100 images from training/validation deployments, stratified by green severity, exposure, haze, lobster size, occlusion, borders and negative frames. Keep full-resolution images and matched lobster crops. Randomize variant order and ask reviewers to score body boundary, antenna/claw visibility and certainty of locating the animal. Also record noise, halos, clipping, erased structures and processing time. Use background crops so sharpening gravel is not mistaken for progress. These are proposed study sizes, not experiments already run.

Compare raw, luminance-only CLAHE, bounded balance, balance+CLAHE, mild fusion and ACCDF. Include the existing stronger fusion profile as an ablation, not the default. Test denoising separately; do not assume blur is noise. Start with modest settings near existing mild profiles, then tune on validation data. No setting here is claimed optimal.

**Phase 2: detection.** Hold the detector, initialization policy, augmentations, input resolution and source-image split constant. Split by deployment/session before making variants or tiles; all related frames and variants must stay in the same split. Audit the existing manifests rather than assuming their grouping keys are sufficient.

| Arm | Training | Evaluation | Question |
|---|---|---|---|
| A | Raw | Raw | Original baseline |
| B | One enhancement | Same enhancement | Does a consistent enhanced pipeline help? |
| C | Raw + one enhancement | Raw | Does enhancement help as training augmentation? |
| D, diagnostic | Raw | Enhanced | Sensitivity of an existing detector to preprocessing |

For C, match training updates/source-image exposure, or include a repeated-raw control, so a doubled dataset does not silently receive a larger optimization budget. Run at least three seeds if resources permit and report variation. Keep the test deployments untouched until methods and thresholds are fixed.

Primary detection outcomes should be mAP@50:95, recall at a fixed operating precision, small/occluded-lobster recall, and false detections per negative frame. Report deployment-specific results and latency. Bootstrap by deployment when feasible; near-adjacent frames are not independent samples. Recheck uncertain annotations against raw images and video rather than accepting generated detail as truth.

UIQM, UCIQE and entropy can be secondary diagnostics. They must not be the sole selection rule: increased contrast, saturation or background texture can raise them without helping the lobster task. Without a genuine matched clean reference, do not use PSNR/SSIM against the raw image as an enhancement-quality score. Using raw/enhanced similarity as a change diagnostic is a different, clearly labeled purpose. [Detection evidence](https://arxiv.org/abs/2311.18814).

**Phase 3: learned and temporal challengers.** Only after the baseline comparison, test Water-Net/FUnIE-GAN and WWE-UIE, then a stronger model if needed. Inspect whether model resizing discards small animals; padding or tiling needs overlap/seam checks. Original adjacent video frames enable a later UVEB/UnDIVE experiment. Sparse frame extracts cannot establish temporal stability.

Adopt an enhancement for the annotation viewer if blinded readability improves without misleading structures. Adopt it in the detection pipeline only if controlled detection results justify it. These may legitimately be different choices.

## Search coverage and remaining uncertainty

Searches covered classical colour correction, Retinex, fusion, underwater physical models, CNN/GAN/transformer/diffusion enhancement, video consistency, quality metrics, downstream detection audits and lobster-specific research. Sources include CVF proceedings, arXiv, author/institutional repositories and open publisher articles. Representative queries included “underwater lobster image enhancement preprocessing detection”, “Color Balance and Fusion”, “Is Underwater Image Enhancement All Object Detectors Need”, “Enhancement as Augmentation”, and targeted 2025/2026 enhancement searches.

The core catalogue includes work through September 2026. Additional leads such as SDUIE (CVPR 2026), recent morphology/gamma methods, and other survey-linked architectures remain outside the audited shortlist. SDUIE's conference listing was found, but its individual full-text page failed to load during this search. Abstract-only publisher pages and secondary summaries were not treated as full-paper validation. Some indexed free PDFs failed direct download; the catalogue retains their reading links and reports local availability honestly.

No models were trained or new enhancement methods executed during this research task. Original datasets and existing preprocessing code were not modified. The recommended first experiment is **raw vs balanced contrast vs mild fusion**, followed by **raw-plus-enhanced training evaluated on raw frames** if the readability screen is satisfactory.
