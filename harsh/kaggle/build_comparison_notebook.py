"""Build a standalone, sampled three-method Kaggle comparison notebook."""
from pathlib import Path
import nbformat as nbf
import build_paper_notebooks as base
import build_priority_notebook as priority

CONFIG = '''
INPUT_ROOT = Path('/kaggle/input')
OUTPUT_ROOT = Path('/kaggle/working/lobster_three_paper_comparison')
IMAGE_FILTER = '*'  # Restrict to your image dataset/folder, e.g. '*images/train*'
READ_ZIPS = True
SAMPLE_SIZE = 100   # Only this many readable, unique images get enhanced.
RANDOM_SEED = 42
PREVIEW_COUNT = 6   # All comparisons are saved; only this many display inline.
SAVE_FULL_RES = True
PREVIEW_CROP = None  # Optional (x0,y0,x1,y1), same crop across all four images.
HUMAN_RATINGS_PATH = None  # Later: Path('/kaggle/input/my-ratings/human_ratings.csv')

METHOD_PARAMS = {
    'fusion_2012': dict(levels=5, output_blend=1.0, **{'lambda': .2}, min_gain=.5,
                        max_gain=4.0, bilateral_sigma_color=.06, clahe_clip=2.0,
                        clahe_grid=8, clahe_mix=1.0),
    'accdf': dict(levels=5, output_blend=1.0, patch_size=15, clahe_clip=2.0,
                  clahe_grid=8, hsv_stretch=False),
    'ancuti_2018': dict(alpha=1.0, blue_compensation='auto', max_gain=4.0,
                        gamma=1.2, blur_sigma=1.0, levels=5, output_blend=1.0),
}
METHOD_NAMES = {'original': 'Original', 'fusion_2012': 'Paper 1: Fusion 2012',
                'accdf': 'Paper 17: ACCDF', 'ancuti_2018': 'Priority: Ancuti 2018'}
ORDER = list(METHOD_NAMES)
'''

METRICS = r'''
def image_scores(image, valid):
    """UCIQE variant with explicitly normalized float Lab and fixed raw mask."""
    if not valid.any():
        return {k: float('nan') for k in ('uciqe', 'chroma_std', 'luminance_contrast',
                'mean_saturation', 'dark_fraction', 'bright_fraction', 'channel_clip_fraction')}
    rgb = image.astype(np.float32)/255
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float64)/100
    pixels = lab[valid]
    light = pixels[:, 0]
    chroma = np.hypot(pixels[:, 1], pixels[:, 2])
    saturation = chroma/np.maximum(np.sqrt(chroma**2+light**2), 1e-12)
    chroma_std = float(np.std(chroma))
    # Documented convention: 99th-minus-1st percentile contrast.
    lo, hi = np.percentile(light, [1, 99])
    contrast = float(hi-lo)
    mean_saturation = float(saturation.mean())
    score = .4680*chroma_std + .2745*contrast + .2576*mean_saturation
    y = luminance(rgb)[valid]
    return dict(uciqe=score, chroma_std=chroma_std, luminance_contrast=contrast,
                mean_saturation=mean_saturation, dark_fraction=float(np.mean(y <= 5/255)),
                bright_fraction=float(np.mean(y >= 250/255)),
                channel_clip_fraction=float(np.mean((image[valid] <= 1) | (image[valid] >= 254))))
'''

SAMPLING = r'''
from datetime import datetime, timezone
if not isinstance(SAMPLE_SIZE, int) or isinstance(SAMPLE_SIZE, bool) or SAMPLE_SIZE <= 0:
    raise ValueError('SAMPLE_SIZE must be a positive integer')
candidates = discover_images(INPUT_ROOT)
if not candidates:
    raise RuntimeError('No matching images. Attach the dataset using Add Input and check IMAGE_FILTER.')
run_dir = OUTPUT_ROOT / datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')
original_dir = run_dir/'images'/'original'
original_dir.mkdir(parents=True, exist_ok=False)
(run_dir/'comparisons').mkdir()
settings = dict(sample_size=SAMPLE_SIZE, seed=RANDOM_SEED, input_root=str(INPUT_ROOT),
                image_filter=IMAGE_FILTER, read_zips=READ_ZIPS, save_full_res=SAVE_FULL_RES,
                params=METHOD_PARAMS, preview_crop=PREVIEW_CROP,
                metric='UCIQE_variant_float_Lab_div100_p99_minus_p01_raw_border_mask',
                numpy=np.__version__, opencv=cv2.__version__, python=platform.python_version())
(run_dir/'settings.json').write_text(json.dumps(settings, indent=2))

# Randomize the ENTIRE candidate list, never the first 100 filenames only.
rng = np.random.default_rng(RANDOM_SEED)
selected, skipped, seen = [], [], set()
for index in rng.permutation(len(candidates)):
    source = candidates[int(index)]
    try:
        rgb = read_rgb(source)
        if min(rgb.shape[:2]) < 8 or not scene_mask(rgb.astype(np.float32)/255).any():
            raise ValueError('Image is tiny or has no valid scene pixels')
        digest = hashlib.sha256(str(rgb.shape).encode()+rgb.tobytes()).hexdigest()
        if digest in seen:
            skipped.append(dict(source=source['name'], reason='duplicate decoded image'))
            continue
        filename = output_name(source)
        destination = original_dir/filename
        if not cv2.imwrite(str(destination), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)):
            raise IOError('Failed to write sampled original')
        seen.add(digest)
        selected.append(dict(sample_id=f'{len(selected)+1:03d}', source=source['name'],
                             original=str(destination.relative_to(run_dir)), filename=filename,
                             shape=list(rgb.shape), decoded_sha256=digest))
    except Exception as exc:
        skipped.append(dict(source=source['name'], reason=str(exc)))
    if len(selected) >= SAMPLE_SIZE:
        break
(run_dir/'sample_manifest.json').write_text(json.dumps(selected, indent=2))
(run_dir/'sampling_skips.json').write_text(json.dumps(skipped, indent=2))
if not selected:
    raise RuntimeError('No usable images; see sampling_skips.json.')
print(f'Found {len(candidates):,} candidate files; selected {len(selected)} unique usable images.')
print(f'Only these {len(selected)} images will be processed by each of the three methods.')
if len(selected) < SAMPLE_SIZE:
    print('Fewer usable unique images than requested: using all available usable unique images.')
print('Duplicates are removed within the randomized traversal; this is not deployment-stratified sampling.')
print('Results:', run_dir)
'''

PROCESS = r'''
from PIL import Image, ImageDraw
from IPython.display import Image as DisplayImage
import pandas as pd
import html

def save_comparison(variants, sample, scores, crop=None):
    cell_w, cell_h = 480, 310
    canvas = Image.new('RGB', (cell_w*4, cell_h+35), 'white')
    draw = ImageDraw.Draw(canvas)
    draw.text((8, 8), f"Sample {sample['sample_id']} | {sample['source']}", fill='black')
    for col, method in enumerate(ORDER):
        draw.text((col*cell_w+8, 33), METHOD_NAMES[method], fill='black')
        if method not in variants:
            draw.text((col*cell_w+8, 100), 'FAILED — see errors.json', fill='red')
            continue
        image = variants[method]
        if crop is not None:
            x0,y0,x1,y1 = crop
            image = image[y0:y1,x0:x1]
        thumb = Image.fromarray(image); thumb.thumbnail((cell_w, 270))
        canvas.paste(thumb,(col*cell_w, 55))
        draw.text((col*cell_w+8, 327), f"UCIQE variant: {scores[method]['uciqe']:.4f}", fill='black')
    suffix = '_crop' if crop is not None else ''
    destination = run_dir/'comparisons'/f"{sample['sample_id']}{suffix}.jpg"
    canvas.save(destination, quality=92)
    return destination

rows, errors, human_rows = [], [], []
start = time.perf_counter()
for i, sample in enumerate(selected):
    original = cv2.cvtColor(cv2.imread(str(run_dir/sample['original'])), cv2.COLOR_BGR2RGB)
    valid = scene_mask(original.astype(np.float32)/255)  # same pixels for ALL methods
    variants = {'original': original}
    scores = {'original': image_scores(original, valid)}
    times = {'original': 0.0}
    for method in METHOD_PARAMS:
        tick = time.perf_counter()
        try:
            enhanced, _, info = enhance(original, method)
            times[method] = time.perf_counter()-tick  # enhancement only, no disk or scoring
            if enhanced.shape != original.shape:
                raise AssertionError('Output shape changed')
            variants[method] = enhanced
            scores[method] = image_scores(enhanced, valid)
            if SAVE_FULL_RES:
                folder = run_dir/'images'/method
                folder.mkdir(exist_ok=True)
                if not cv2.imwrite(str(folder/sample['filename']), cv2.cvtColor(enhanced,cv2.COLOR_RGB2BGR)):
                    raise IOError('Failed to save enhancement')
        except Exception as exc:
            variants.pop(method, None); scores.pop(method, None)
            errors.append(dict(sample_id=sample['sample_id'], method=method, error=str(exc)))
    for method, score in scores.items():
        rows.append(dict(sample_id=sample['sample_id'], source=sample['source'], method=method,
                         enhancement_seconds=times[method], **score,
                         delta_uciqe=score['uciqe']-scores['original']['uciqe'],
                         extra_dark=score['dark_fraction']-scores['original']['dark_fraction'],
                         extra_bright=score['bright_fraction']-scores['original']['bright_fraction']))
        human_rows.append(dict(sample_id=sample['sample_id'], method=method, reviewer='reviewer_1',
                               boundary='', appendages='', separation='', artifacts=''))
    comparison = save_comparison(variants, sample, scores)
    if i < PREVIEW_COUNT:
        display(DisplayImage(filename=str(comparison), width=1600))
    if PREVIEW_CROP is not None:
        crop = tuple(map(int, PREVIEW_CROP))
        h,w = original.shape[:2]
        if len(crop)==4 and 0 <= crop[0] < crop[2] <= w and 0 <= crop[1] < crop[3] <= h:
            crop_file = save_comparison(variants, sample, scores, crop)
            if i < PREVIEW_COUNT:
                display(DisplayImage(filename=str(crop_file), width=1600))
    if (i+1)%10 == 0 or i==len(selected)-1:
        print(f'{i+1}/{len(selected)} images compared | {time.perf_counter()-start:.1f}s | errors={len(errors)}')
    # Flush progress so an interrupted run still leaves per-image results.
    pd.DataFrame(rows).to_csv(run_dir/'metrics.csv', index=False)
    (run_dir/'errors.json').write_text(json.dumps(errors, indent=2))

metrics = pd.DataFrame(rows)
pd.DataFrame(human_rows).to_csv(run_dir/'human_ratings.csv', index=False)
cards = []
for sample in selected:
    sid = sample['sample_id']
    cards.append(f'<h2>Sample {sid}</h2><p>{html.escape(sample["source"])}</p>'
                 f'<a href="comparisons/{sid}.jpg"><img loading="lazy" src="comparisons/{sid}.jpg"></a>')
(run_dir/'gallery.html').write_text('<!doctype html><meta charset="utf-8"><title>Lobster comparison</title>'
    '<style>body{font-family:system-ui;margin:24px}img{width:100%;max-width:1920px}p{overflow-wrap:anywhere}</style>'
    '<h1>Original | Fusion 2012 | ACCDF | Ancuti 2018</h1>'
    '<p>UCIQE is a proxy, not proof of lobster readability. Click images to inspect.</p>'+''.join(cards))
print('Saved metrics, sampling manifest, manual rating template, gallery and image comparisons to:', run_dir)
'''

RANKING = r'''
# Fair comparison: include only images with finite scores for ALL four variants.
wide = metrics.pivot(index='sample_id', columns='method', values='uciqe').reindex(columns=ORDER)
wide = wide.replace([np.inf,-np.inf], np.nan).dropna()
if wide.empty:
    raise RuntimeError('No complete four-way comparisons; inspect errors.json.')
paired = metrics[metrics.sample_id.isin(wide.index)].copy()
summary = paired.groupby('method').agg(
    n=('uciqe','size'), mean_uciqe=('uciqe','mean'), median_uciqe=('uciqe','median'),
    mean_delta_vs_raw=('delta_uciqe','mean'), mean_seconds=('enhancement_seconds','mean'),
    mean_extra_dark=('extra_dark','mean'), mean_extra_bright=('extra_bright','mean'))
# Split tied wins equally rather than awarding ties to the first method.
ties = np.isclose(wide.values, wide.max(axis=1).values[:,None], rtol=0, atol=1e-8)
win_share = (ties/ties.sum(axis=1,keepdims=True)).mean(axis=0)
summary['win_share_including_raw'] = pd.Series(win_share,index=ORDER)
summary['fraction_beating_raw'] = (wide.sub(wide.original,axis=0)>1e-8).mean()
summary['artifact_flag_rate'] = paired.assign(flag=(paired.extra_dark>.05)|(paired.extra_bright>.05)).groupby('method')['flag'].mean()
summary = summary.sort_values('mean_uciqe',ascending=False)
summary.to_csv(run_dir/'method_summary.csv')
display(summary.round(4))
top = summary.index[0]
print('Highest mean UCIQE proxy (raw is allowed to win):', METHOD_NAMES[top])
print('This is NOT an automatic best-lobster-image verdict. Review images and artifact flags.')
print(f'Ranking uses {len(wide)}/{len(selected)} complete comparisons; partial failures are excluded equally.')

winner_rows = []
for sid, values in wide.iterrows():
    winner_rows.append(dict(sample_id=sid, proxy_winners=' | '.join(values.index[np.isclose(values,values.max(),rtol=0,atol=1e-8)]),
                            best_proxy_score=float(values.max())))
pd.DataFrame(winner_rows).to_csv(run_dir/'per_image_proxy_winners.csv',index=False)
fig, ax = plt.subplots(figsize=(9,4))
ax.bar([METHOD_NAMES[k] for k in summary.index],summary.mean_uciqe,color=['#64748b']*len(summary))
ax.set_ylabel('Mean UCIQE variant (higher proxy score)')
ax.set_title(f'Same {len(wide)} images — proxy ranking, inspect visual quality separately')
plt.xticks(rotation=12,ha='right'); plt.tight_layout()
fig.savefig(run_dir/'metric_ranking.png',dpi=160)
plt.show(); plt.close(fig)
'''

HUMAN = r'''
# Optional second pass: fill human_ratings.csv, attach it to Kaggle, set
# HUMAN_RATINGS_PATH and rerun only this cell. A score is never invented for you.
if HUMAN_RATINGS_PATH is None:
    print('Manual review pending. Fill human_ratings.csv to select by lobster readability.')
else:
    ratings = pd.read_csv(HUMAN_RATINGS_PATH, dtype={'sample_id': str})
    required = ['sample_id','method','reviewer','boundary','appendages','separation','artifacts']
    if not set(required).issubset(ratings.columns):
        raise ValueError('Ratings file is missing required columns')
    ratings.sample_id = ratings.sample_id.str.zfill(3)
    criteria = ['boundary','appendages','separation','artifacts']
    for c in criteria:
        ratings[c] = pd.to_numeric(ratings[c], errors='raise')
    ratings = ratings.dropna(subset=required)
    if not ratings[criteria].apply(lambda c:c.between(1,5)).all().all():
        raise ValueError('Ratings must be between 1 and 5')
    if ratings.duplicated(['sample_id','method','reviewer']).any():
        raise ValueError('Duplicate image/method/reviewer ratings')
    ratings = ratings[ratings.sample_id.isin(wide.index)&ratings.method.isin(ORDER)].copy()
    ratings['human_score'] = (ratings.boundary+ratings.appendages+ratings.separation+6-ratings.artifacts)/4
    complete = ratings.groupby(['sample_id','reviewer']).method.nunique()
    complete = complete[complete==len(ORDER)].index
    keep = pd.MultiIndex.from_frame(ratings[['sample_id','reviewer']]).isin(complete)
    rated = ratings[keep]
    if rated.empty:
        print('No complete four-way human ratings yet; no human winner reported.')
    else:
        # Average reviewers per image first, so heavily reviewed images get no extra weight.
        per_image = rated.groupby(['sample_id','method']).human_score.mean().unstack()
        human_summary = per_image.agg(['mean','median','count']).T.sort_values('mean',ascending=False)
        display(human_summary)
        human_summary.to_csv(run_dir/'human_summary.csv')
        print('Highest mean manual readability score:',METHOD_NAMES[human_summary.index[0]])
        print('Review sample coverage and close ties before choosing a method.')
'''

EXPLANATION = r'''
## Evaluation formulas: how to choose the best result

There is no clean reference image for these scenes, so **PSNR/SSIM against the degraded
original are not enhancement-quality ground truth**. Detector confidence alone is also
not evidence of correctness. This notebook uses an automatic screening score and an
optional task-specific human score. The original remains a valid candidate.

### Automatic screening: UCIQE

[Yang and Sowmya (2015)](https://doi.org/10.1109/TIP.2015.2491020) proposed:
$$Q=0.4680\,\sigma_c+0.2745\,con_L+0.2576\,\mu_s.$$
Here we implement an explicitly specified **UCIQE variant** using OpenCV float CIELab
with every component divided by 100, leaving a/b signed (not unsigned bytes):
$$c=\sqrt{a^2+b^2},\quad s=\frac{c}{\sqrt{c^2+L^2}+\epsilon},\quad
\sigma_c=\mathrm{std}(c),\quad con_L=P_{99}(L)-P_1(L),\quad \mu_s=\mathrm{mean}(s).$$
The code uses an epsilon floor on the saturation denominator. All calculations use
the **same valid-pixel mask computed from raw**; enhanced black regions cannot silently
drop out of evaluation. Lab scaling, percentile rather than tail-mean contrast, and
masking are explicit conventions. Do not compare these numeric values with published
tables or another implementation without matching these conventions. Larger is better
according to this proxy only; it is not an accuracy percentage or probability.

For method $m$ over the same $N$ complete images:
$$\bar Q_m=\frac1N\sum_i Q_{im},\quad
\overline{\Delta Q}_m=\frac1N\sum_i(Q_{im}-Q_{i,raw}).$$
The proxy leader is $\arg\max_m\bar Q_m$, including raw. Per-image ties share wins
equally. We also report the fraction of images beating raw and median score. Methods
are never ranked on different subsets after failures. Random adjacent frames may be
correlated: this exploratory sample is not a deployment-independent statistical trial.

**Failure checks:** on normalized RGB luminance Y, report dark fraction $P(Y\le5/255)$,
bright fraction $P(Y\ge250/255)$ and channel-component clipping fraction. Flag a method
when dark or bright fraction increases by more than **0.05 (5 percentage points)**
versus raw. This threshold is an adjustable engineering diagnostic, not a validated
quality formula, and does not detect all artifacts. Flags do not secretly modify Q.

**Why not simply trust the winner?** Chroma, saturation and contrast can reward strong
colour casts or noise. [Li and Cavallaro (2022)](https://arxiv.org/abs/2207.05470)
show that common underwater no-reference measures can disagree with perceptual quality.
A green image can score above a more neutral, readable result. This is why the notebook
does not declare the highest score to be the best lobster preprocessing method.

### Decide by lobster readability: optional manual score

For every image and method, rate **boundary**, **appendages** and **separation from
seabed** from 1 (unusable) to 5 (very clear), and **artifacts** from 1 (none) to 5 (severe).
Our proposed task-specific score is:
$$H_{im}=\frac{B_{im}+A_{im}+S_{im}+(6-D_{im})}{4},\qquad
m^*=\arg\max_m\frac1N\sum_i H_{im}.$$
This is an explicit project rubric, **not a published validated metric**. Inspect native
resolution or matched crops. If no lobster is present, leave that image's entire
four-method rating set blank; evaluate those negative frames separately for artifacts.
Use multiple independent reviewers when possible and conceal method names/scores while
rating. Complete four-way ratings are required, reviewers are averaged per image first,
and the number of rated images is reported. No ratings are fabricated. A high-quality
detector evaluation on held-out deployments remains a separate subsequent experiment.
'''

def build():
    shared = base.SHARED.replace('def quality_weight(', 'def quality_weight_2012(')
    shared = shared.replace('def fuse(a, b, valid, levels=5):', 'def fuse(a, b, valid, levels=5, weight_fn=quality_weight_2012):')
    shared = shared.replace('quality_weight(a, valid), quality_weight(b, valid)', 'weight_fn(a, valid), weight_fn(b, valid)')
    shared = shared.replace('def enhance(image, params=None):','def enhance(image, method, params=None):')
    shared = shared.replace('dict(PARAMS if params is None else params)', 'dict(METHOD_PARAMS[method] if params is None else params)')
    shared = shared.replace('make_branches(rgb, valid, params)', 'BRANCHES[method](rgb, valid, params)')
    shared = shared.replace("fuse(a, b, valid, params['levels'])", "fuse(a, b, valid, params['levels'], quality_weight_2018 if method=='ancuti_2018' else quality_weight_2012)")
    branches = base.FUSION.replace('def make_branches(', 'def branches_2012(')+'\n'+base.ACCDF.replace('def make_branches(', 'def branches_accdf(')+'\n'+priority.ALGORITHM.replace('def quality_weight(', 'def quality_weight_2018(').replace('def make_branches(', 'def branches_2018(')
    branches += "\nBRANCHES = {'fusion_2012': branches_2012, 'accdf': branches_accdf, 'ancuti_2018': branches_2018}\n"
    io = base.IO.split('sources = discover_images(INPUT_ROOT)')[0]
    io = io.replace('return sources if MAX_IMAGES is None else sources[:MAX_IMAGES]', 'return sources')
    md = nbf.v4.new_markdown_cell
    code = nbf.v4.new_code_cell
    cells = [md('''# Compare three underwater enhancement papers on 100 random images

One self-contained Kaggle notebook: **Import → Add Input → Run All**. CPU only, Internet
off. Selects up to **100 readable unique images** with seed 42, then applies all three
existing implementations to exactly that same sample. It never enhances the full dataset.

Columns: **Original | Paper 1 (2012 fusion) | Paper 17 (ACCDF) | Priority (Ancuti 2018)**.
Formulas, settings, automatic metric ranking and an optional human evaluation are below.
These compare our documented implementations/settings, not every possible implementation
of each paper. No training, downloaded weights, project imports or labels are required.

PNG/JPEG/TIFF/BMP/WebP and images in ZIPs are supported. 16-bit integer input is mapped
from 0–65535 to 8-bit; grayscale becomes RGB; transparency is composited on black.
Stored orientation is preserved (no EXIF rotation). Floating-point TIFFs and video files
are not supported. Output geometry is unchanged and original sources are untouched.

Every sampled original and, by default, all 300 enhanced images are saved. All 100
four-column comparison sheets are saved even though only six display inline. Open
`gallery.html` beside its `comparisons/` folder after downloading the run directory.
Full-resolution images are in `images/`, and scores/manifests are saved alongside them.
Use a training/validation subset rather than held-out test data for choosing settings.
'''), code(base.COMMON), code(CONFIG), md('## Sampling and fairness\n\nThe seed is reproducible for the same candidate files and software versions. Image names are enumerated first; only randomized candidates are decoded until the sample is full. Corrupt/tiny/empty files and exact decoded duplicates are skipped and logged. If fewer than 100 usable unique images exist, all available ones are used. Sampling is over candidate file entries: redundant archives can affect inclusion probabilities even though selected duplicates are removed. Use IMAGE_FILTER to choose one authoritative dataset copy. No deployment balancing or confidence intervals are claimed.'),
             md(base.FUSION_MATH), md(base.ACCDF_MATH), md(base.FUSION_DETAILS), md(priority.MATH),
             code(shared), code(branches), code(io), md(EXPLANATION), code(METRICS),
             md('## Select and save the random sample — no enhancement yet'), code(SAMPLING),
             md('## Run three methods on only the selected images and display comparisons'), code(PROCESS),
             md('## Automatic rankings — provisional metric leaders, not proven visual winners'),code(RANKING),
             md('## Optional manual readability evaluation'), code(HUMAN),
             md('''## Download the results

In Kaggle Output, open `lobster_three_paper_comparison/<run>/`. Keep `gallery.html` and
`comparisons/` together. The outputs include:

- `images/`: the sampled originals and three full-resolution variants (when SAVE_FULL_RES=True).
- `metrics.csv`, `method_summary.csv`, `per_image_proxy_winners.csv`, `metric_ranking.png`.
- `sample_manifest.json`, `sampling_skips.json`, `settings.json`, `errors.json`.
- `human_ratings.csv`: fill manually; then set HUMAN_RATINGS_PATH and rerun only that cell.

Do not convert the rest of the dataset yet. First compare the gallery, artifact flags,
metric ranking and completed human ratings. Retain originals even if one method wins.
''')]
    nb = nbf.v4.new_notebook(cells=cells,metadata={'kernelspec':{'display_name':'Python 3','language':'python','name':'python3'},'language_info':{'name':'python'},'kaggle':{'accelerator':'none','isInternetEnabled':False,'language':'python','sourceType':'notebook'}})
    for i,c in enumerate(nb.cells): c.id=f'compare-three-{i:02d}'
    nbf.validate(nb)
    p = Path(__file__).parent/'Lobster_Compare_Three_Papers_100_Images.ipynb'
    nbf.write(nb,p); print(p)

if __name__=='__main__': build()
