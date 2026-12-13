"""Build two standalone Kaggle notebooks; no project imports at notebook runtime."""
from pathlib import Path
import textwrap
import nbformat as nbf

ROOT = Path(__file__).resolve().parent

COMMON = r'''
from pathlib import Path, PurePosixPath
import fnmatch, hashlib, json, time, zipfile, platform
import cv2
import numpy as np
import matplotlib.pyplot as plt
from IPython.display import display

cv2.setNumThreads(2)
EPS = 1e-6
print('Python:', platform.python_version(), '| OpenCV:', cv2.__version__, '| NumPy:', np.__version__)
'''

CONFIG = r'''
# Kaggle: attach your image dataset with Add Input, then Run All. CPU is sufficient.
INPUT_ROOT = Path('/kaggle/input')
OUTPUT_ROOT = Path('/kaggle/working/METHOD_OUTPUT')
IMAGE_FILTER = '*'   # e.g. '*Set100*' or '*images/train*'; matches relative source name
READ_ZIPS = True     # Reads image members directly; never extracts archives.
MAX_IMAGES = None   # None = all matching inputs; use 20 for a quick first run.
PREVIEW_COUNT = 6
RANDOM_SEED = 42
RUN_BATCH = True
# Optional same-pixel crop in previews: (x0, y0, x1, y1), or None.
# This only changes the display, never the saved image geometry.
PREVIEW_CROP = None

PARAMS = PARAMS_VALUE
'''

SHARED = r'''
def u8(image):
    return np.rint(np.clip(image, 0, 1) * 255).astype(np.uint8)

def scene_mask(rgb):
    """Exclude only near-black components connected to an image edge."""
    dark = (rgb.max(axis=2) <= 8 / 255).astype(np.uint8)
    _, labels = cv2.connectedComponents(dark, connectivity=8)
    edge_ids = np.unique(np.concatenate((labels[0], labels[-1], labels[:, 0], labels[:, -1])))
    edge_ids = edge_ids[edge_ids != 0]
    return ~np.isin(labels, edge_ids)

def luminance(rgb):
    return rgb @ np.array([0.2126, 0.7152, 0.0722], dtype=np.float32)

def quality_weight(rgb, valid):
    """Four nonnegative maps, each on an approximately comparable scale."""
    y = luminance(rgb)
    lap = np.abs(cv2.Laplacian(y, cv2.CV_32F, ksize=1))
    kernel = np.array([1, 4, 6, 4, 1], np.float32) / 16
    local = np.abs(y - cv2.sepFilter2D(y, -1, kernel, kernel))
    lab = cv2.cvtColor(rgb.astype(np.float32), cv2.COLOR_RGB2LAB)
    mean_lab = lab[valid].mean(axis=0, dtype=np.float64).astype(np.float32)
    saliency = np.linalg.norm(cv2.GaussianBlur(lab, (5, 5), 0) - mean_lab, axis=2)
    exposure = np.exp(-((y - .5) ** 2) / (2 * .25 ** 2))
    # Engineering convention: robustly scale each quality before an equal sum.
    maps = []
    for w in (lap, local, saliency):
        scale = float(np.percentile(w[valid], 99))
        maps.append(np.clip(w / max(scale, EPS), 0, 1))
    maps.append(exposure)
    return (sum(maps) + EPS).astype(np.float32)

def gaussian_pyramid(array, levels):
    pyramid = [array]
    for _ in range(1, levels):
        if min(pyramid[-1].shape[:2]) < 4:
            break
        pyramid.append(cv2.pyrDown(pyramid[-1]))
    return pyramid

def up_to(array, target):
    return cv2.pyrUp(array, dstsize=(target.shape[1], target.shape[0]))

def fuse(a, b, valid, levels=5):
    wa, wb = quality_weight(a, valid), quality_weight(b, valid)
    wa = wa / (wa + wb)
    ga, gb = gaussian_pyramid(a, levels), gaussian_pyramid(b, levels)
    gw = gaussian_pyramid(wa, len(ga))
    la = [ga[i] - up_to(ga[i+1], ga[i]) for i in range(len(ga)-1)] + [ga[-1]]
    lb = [gb[i] - up_to(gb[i+1], gb[i]) for i in range(len(gb)-1)] + [gb[-1]]
    merged = [w[..., None]*x + (1-w[..., None])*y for w, x, y in zip(gw, la, lb)]
    out = merged[-1]
    for detail in reversed(merged[:-1]):
        out = up_to(out, detail) + detail
    return np.clip(out, 0, 1), wa

def enhance(image, params=None):
    """Input/output: RGB uint8 H×W×3. Dimensions and border pixels preserved."""
    params = dict(PARAMS if params is None else params)
    if image.dtype != np.uint8 or image.ndim != 3 or image.shape[2] != 3:
        raise ValueError('enhance expects an RGB uint8 image with three channels')
    rgb = image.astype(np.float32) / 255
    valid = scene_mask(rgb)
    # Flat/tiny scenes have no usable enhancement evidence; leave them unchanged.
    if valid.sum() < 16 or min(image.shape[:2]) < 8 or np.max(np.ptp(rgb[valid], axis=0)) < 1e-5:
        return image.copy(), {'Original / unchanged': rgb}, {'status': 'flat_or_empty'}
    a, b, stages, info = make_branches(rgb, valid, params)
    a[~valid], b[~valid] = rgb[~valid], rgb[~valid]
    fused, weight = fuse(a, b, valid, params['levels'])
    blend = float(params['output_blend'])
    if not 0 <= blend <= 1:
        raise ValueError('output_blend must be between zero and one')
    out = u8(blend*fused + (1-blend)*rgb)
    out[~valid] = image[~valid]
    info.update(status='enhanced', valid_fraction=float(valid.mean()),
                channel_means=rgb[valid].mean(axis=0, dtype=np.float64).tolist(),
                depleted_channels=[c for c, m in zip('RGB', rgb[valid].mean(axis=0, dtype=np.float64)) if m < 1/255])
    stages['Branch 1 fusion weight'] = weight
    return out, stages, info
'''

FUSION = r'''
def make_branches(rgb, valid, p):
    means = rgb[valid].mean(axis=0, dtype=np.float64).astype(np.float32)
    # Paper Eq. 1 gives adjusted illumination, but no full pixel mapping.
    # We explicitly choose a bounded diagonal gray-world mapping.
    target = .5 + p['lambda'] * means
    gains = np.clip(target / np.maximum(means, EPS), p['min_gain'], p['max_gain'])
    a = np.clip(rgb * gains, 0, 1).astype(np.float32)
    denoised = cv2.bilateralFilter(a, 5, p['bilateral_sigma_color'], 3)
    lab = cv2.cvtColor(u8(denoised), cv2.COLOR_RGB2LAB)
    clahe = cv2.createCLAHE(clipLimit=p['clahe_clip'], tileGridSize=(p['clahe_grid'],)*2)
    lab[..., 0] = clahe.apply(lab[..., 0])
    contrast = cv2.cvtColor(lab, cv2.COLOR_LAB2RGB).astype(np.float32)/255
    b = ((1-p['clahe_mix'])*denoised + p['clahe_mix']*contrast).astype(np.float32)
    return a, b, {'White-balanced branch': a, 'Denoised + contrast branch': b}, {'gains': gains.tolist()}
'''

ACCDF = r'''
def make_branches(rgb, valid, p):
    means = rgb[valid].mean(axis=0, dtype=np.float64).astype(np.float32)
    dominant = 2 if means[2] > means[1] else 1  # deterministic G tie-break
    kernel_size = int(p['patch_size'])
    if kernel_size < 1 or kernel_size % 2 == 0:
        raise ValueError('patch_size must be a positive odd number')
    channel = rgb[..., dominant].copy()
    channel[~valid] = 1   # optical border must not become the local minimum
    dark = cv2.erode(channel, np.ones((kernel_size, kernel_size), np.uint8))
    locations = np.flatnonzero(valid)
    count = max(1, int(np.ceil(.10 * len(locations))))
    # Stable sorting makes ties reproducible.
    ranked = np.argsort(dark.ravel()[locations], kind='stable')[-count:]
    selected = locations[ranked]
    background = rgb.reshape(-1, 3)[selected].max(axis=0)
    transmission = np.clip(1-dark/max(float(background[dominant]), EPS), .3, .9)
    restored_unclipped = (rgb-background)/transmission[..., None]+background
    a = np.clip(restored_unclipped, 0, 1).astype(np.float32)
    clahe = cv2.createCLAHE(clipLimit=p['clahe_clip'], tileGridSize=(p['clahe_grid'],)*2)
    b = np.empty_like(a)
    for c in range(3):
        # Explicit convention: Eq. 9 maps the observed valid range after CLAHE.
        equalized = clahe.apply(u8(a[..., c])).astype(np.float32)/255
        low = 13/255 if c == 0 else 0
        high = 242/255 if c == dominant else 1
        lo, hi = float(equalized[valid].min()), float(equalized[valid].max())
        # Do not expand a constant restored channel or a one-code-value range.
        if hi-lo > 1/255 and np.ptp(a[..., c][valid]) > 1/255:
            stretched = np.clip((equalized-lo)/(hi-lo), 0, 1)
            b[..., c] = low + (high-low)*stretched
        else:
            b[..., c] = np.clip(a[..., c], low, high)
    # Optional, precisely defined interpretation of the paper's unparameterized
    # HSV step. Default off so its influence is not hidden in the main comparison.
    if p['hsv_stretch']:
        hsv = cv2.cvtColor(b, cv2.COLOR_RGB2HSV)
        for c in (1, 2):
            lo, hi = np.percentile(hsv[..., c][valid], [1, 99])
            if hi-lo > EPS:
                hsv[..., c] = np.clip((hsv[..., c]-lo)/(hi-lo), 0, 1)
        b = cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)
    return a, b, {'ACCDF restoration branch': a, 'Channel correction branch': b,
                 'Transmission (0.3–0.9)': transmission}, {
        'dominant': 'RGB'[dominant], 'background': background.tolist(),
        'transmission_min': float(transmission[valid].min()),
        'transmission_max': float(transmission[valid].max()),
        'restoration_out_of_range_fraction': float(np.mean((restored_unclipped[valid] < 0) | (restored_unclipped[valid] > 1)))}
'''

IO = r'''
EXTENSIONS = {'.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff', '.webp'}

def accepted_name(name):
    parts = PurePosixPath(name).parts
    return not any(p.startswith('.') or p == '__MACOSX' for p in parts)

def discover_images(root):
    if not root.is_dir():
        raise FileNotFoundError(f'{root} does not exist. Attach a Kaggle image dataset with Add Input.')
    sources = []
    for path in sorted(root.rglob('*')):
        if not path.is_file():
            continue
        rel = path.relative_to(root).as_posix()
        if not accepted_name(rel):
            continue
        if path.suffix.lower() in EXTENSIONS and fnmatch.fnmatch(rel, IMAGE_FILTER):
            sources.append({'path': str(path), 'member': None, 'name': rel})
        elif READ_ZIPS and path.suffix.lower() == '.zip':
            try:
                with zipfile.ZipFile(path) as archive:
                    for member in sorted(archive.namelist()):
                        name = rel + '::' + member
                        if accepted_name(member) and PurePosixPath(member).suffix.lower() in EXTENSIONS and fnmatch.fnmatch(name, IMAGE_FILTER):
                            sources.append({'path': str(path), 'member': member, 'name': name})
            except zipfile.BadZipFile:
                print('Skipping invalid ZIP:', rel)
    return sources if MAX_IMAGES is None else sources[:MAX_IMAGES]

def read_rgb(source):
    if source['member'] is None:
        data = Path(source['path']).read_bytes()
    else:
        with zipfile.ZipFile(source['path']) as archive:
            data = archive.read(source['member'])
    arr = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_UNCHANGED)
    if arr is None:
        raise ValueError('OpenCV could not decode this image')
    # A fixed range conversion, not per-image automatic exposure normalization.
    if arr.dtype == np.uint16:
        arr = np.rint(arr.astype(np.float32)/257).astype(np.uint8)
    elif arr.dtype != np.uint8:
        raise ValueError(f'Unsupported dtype {arr.dtype}; convert explicitly to uint8/uint16 first')
    if arr.ndim == 2:
        return np.repeat(arr[..., None], 3, axis=2)
    if arr.shape[2] == 4:
        # Composite transparency onto black; output files are RGB PNGs.
        arr = np.rint(arr[..., :3].astype(np.float32)*(arr[..., 3:4]/255)).astype(np.uint8)
    if arr.shape[2] != 3:
        raise ValueError('Expected grayscale, BGR or BGRA input')
    return cv2.cvtColor(arr, cv2.COLOR_BGR2RGB)

def output_name(source):
    # Hash the full source identifier to distinguish equal basenames and ZIP members.
    stem = PurePosixPath(source['name'].split('::')[-1]).stem
    safe_stem = ''.join(c if c.isalnum() or c in '-_' else '_' for c in stem)[:100]
    digest = hashlib.sha256(source['name'].encode()).hexdigest()[:16]
    return safe_stem + '_' + digest + '.png'

sources = discover_images(INPUT_ROOT)
if not sources:
    raise RuntimeError(f'No supported images found under {INPUT_ROOT}; check Add Input and IMAGE_FILTER.')
print(f'Found {len(sources):,} images. Raw files are read-only; outputs go to {OUTPUT_ROOT}.')
print('First source:', sources[0]['name'])
print('ZIP copies and extracted copies are both processed if both match IMAGE_FILTER.')
'''

PREVIEW = r'''
# This CODE CELL displays actual original/enhanced images.
rng = np.random.default_rng(RANDOM_SEED)
preview_ids = rng.choice(len(sources), min(PREVIEW_COUNT, len(sources)), replace=False)
preview_errors = []
first_success = None
for index in preview_ids:
    source = sources[int(index)]
    try:
        original = read_rgb(source)
        enhanced, stages, info = enhance(original)
        if first_success is None:
            first_success = (original, enhanced, stages, info)
        fig, axes = plt.subplots(1, 2, figsize=(16, 7))
        for ax, image, title in zip(axes, (original, enhanced), ('Original', METHOD_TITLE)):
            ax.imshow(image); ax.set_title(title); ax.axis('off')
        fig.suptitle(source['name'], fontsize=9, wrap=True)
        plt.tight_layout(); plt.show(); plt.close(fig)
        print(json.dumps(info, indent=2))
        if PREVIEW_CROP is not None:
            x0, y0, x1, y1 = map(int, PREVIEW_CROP)
            h, w = original.shape[:2]
            if not (0 <= x0 < x1 <= w and 0 <= y0 < y1 <= h):
                print('Crop outside image bounds; crop display skipped.')
            else:
                fig, axes = plt.subplots(1, 2, figsize=(14, 6))
                for ax, image, title in zip(axes, (original, enhanced), ('Original crop', 'Enhanced crop')):
                    ax.imshow(image[y0:y1, x0:x1]); ax.set_title(title); ax.axis('off')
                plt.tight_layout(); plt.show(); plt.close(fig)
    except Exception as exc:
        preview_errors.append({'source': source['name'], 'error': str(exc)})
        print('Preview failed:', source['name'], str(exc))
if first_success is None:
    raise RuntimeError('All selected previews failed; inspect preview_errors and input formats.')
'''

STAGES = r'''
# Inspect the algorithm, including the weight/transmission maps, on the first preview.
original, enhanced, stages, info = first_success
fig, axes = plt.subplots(1, len(stages), figsize=(6*len(stages), 5), squeeze=False)
for ax, (title, array) in zip(axes[0], stages.items()):
    ax.imshow(array, cmap='gray', vmin=0, vmax=1)
    ax.set_title(title); ax.axis('off')
plt.tight_layout(); plt.show(); plt.close(fig)
'''

BATCH = r'''
# Process one image at a time; native resolution is retained.
# Each run has a new folder, so changing settings never silently overwrites a run.
if RUN_BATCH:
    from datetime import datetime, timezone
    run_dir = OUTPUT_ROOT / datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')
    image_dir = run_dir / 'images'
    image_dir.mkdir(parents=True, exist_ok=False)
    settings = {'method': METHOD_TITLE, 'params': PARAMS, 'input_root': str(INPUT_ROOT),
                'image_filter': IMAGE_FILTER, 'max_images': MAX_IMAGES, 'read_zips': READ_ZIPS,
                'python': platform.python_version(), 'opencv': cv2.__version__, 'numpy': np.__version__}
    (run_dir/'settings.json').write_text(json.dumps(settings, indent=2))
    successes, errors = 0, 0
    start = time.perf_counter()
    with (run_dir/'manifest.jsonl').open('w') as manifest:
        for i, source in enumerate(sources, 1):
            tick = time.perf_counter()
            record = {'source': source['name']}
            try:
                original = read_rgb(source)
                enhanced, _, info = enhance(original)
                destination = image_dir / output_name(source)
                if not cv2.imwrite(str(destination), cv2.cvtColor(enhanced, cv2.COLOR_RGB2BGR)):
                    raise IOError(f'Failed to write {destination}')
                record.update(output=str(destination.relative_to(run_dir)),
                              shape=list(enhanced.shape), details=info, success=True)
                successes += 1
            except Exception as exc:
                record.update(success=False, error=str(exc))
                errors += 1
            record['seconds'] = round(time.perf_counter()-tick, 3)
            manifest.write(json.dumps(record)+'\n'); manifest.flush()
            if i == 1 or i % 50 == 0 or i == len(sources):
                print(f'{i}/{len(sources)} | saved={successes}, errors={errors} | {time.perf_counter()-start:.1f}s')
    print('Output folder:', run_dir)
    print('Download images/, settings.json and manifest.jsonl from Kaggle Output.')
    if errors:
        print('Some inputs failed. Read manifest.jsonl before using the results.')
    if not successes:
        raise RuntimeError('No images were saved successfully; see manifest.jsonl.')
else:
    print('Batch disabled. Set RUN_BATCH=True to save all matching images.')
'''

FUSION_MATH = r'''
## Paper 1: algorithm and explicit implementation choices

Ancuti et al., **Enhancing Underwater Images and Videos by Fusion**, CVPR 2012.
[Author project](https://ancuti.meo.etc.upt.ro/Underwater_CVPR2012/) ·
[DOI](https://doi.org/10.1109/CVPR.2012.6247661).

This is a **paper-guided, bounded still-image implementation**, not the authors' exact
code or the different 2018 gamma/sharpening method. It uses the 2012 two-branch design:
white balance, then edge-preserving denoising and local contrast, followed by fusion.
Video temporal filtering is outside this notebook's scope.

For RGB values $I_c(x)\in[0,1]$, compute means on the valid scene mask $M$:
$$m_c=|M|^{-1}\sum_{x\in M}I_c(x),\qquad \mu_{I,c}=0.5+\lambda m_c.$$
The adjusted illumination expression is Eq. 1, with the paper's suggested $\lambda=0.2$.
The paper does not specify a complete pixel-level mapping from this expression.
**Our explicit choice** is a diagonal mapping with bounded gain:
$$g_c=\operatorname{clip}\left(\frac{\mu_{I,c}}{\max(m_c,\epsilon)},0.5,4\right),\quad
A_c=\operatorname{clip}(g_c I_c,0,1).$$
The gain cap is a lobster-data safeguard, not a paper parameter: nearly empty channels
must not receive enormous amplification. Consequently, severe green casts may remain.
Recovered-looking colour is not a measurement of the original scene colour.

Branch 2 first applies a spatial bilateral filter, $D=\mathrm{Bilateral}(A)$:
$$D(x)=\frac{\sum_y e^{-\|x-y\|^2/(2\sigma_s^2)}
e^{-\|A(x)-A(y)\|^2/(2\sigma_r^2)}A(y)}
{\sum_y e^{-\|x-y\|^2/(2\sigma_s^2)}e^{-\|A(x)-A(y)\|^2/(2\sigma_r^2)}}.$$
Then $B=\mathrm{Lab}^{-1}(\mathrm{CLAHE}(L_D),a_D,b_D)$.
We choose Lab lightness rather than independently equalizing RGB to limit new colour
shifts. Kernel diameter 5, $\sigma_s=3$, $\sigma_r=0.06$, CLAHE clip 2/grid 8 and
five pyramid levels are disclosed engineering settings. `clahe_mix` can reduce CLAHE
strength (default 1). `output_blend` can mix the final result with raw (default 1).
'''

ACCDF_MATH = r'''
## Paper 17: ACCDF algorithm and implementation choices

Zhao et al., **Underwater image enhancement based on adaptive correction of channel
differential and fusion**, Frontiers in Marine Science, published 2023 (2022 volume).
[Free full paper and equations](https://www.frontiersin.org/journals/marine-science/articles/10.3389/fmars.2022.1058019/full).

This is an **equation-based implementation with disclosed choices**, not verified author
code. Let $d=B$ if $\overline B>\overline G$, otherwise $d=G$ (our deterministic tie rule).
Using a square patch $\Omega$, compute the dominant-channel minimum:
$$D_d(x)=\min_{y\in\Omega(x)} I_d(y).$$
Select the top **10%** of valid pixels in $D_d$. At those locations $S$, set
$A_c=\max_{x\in S}I_c(x)$ for each channel. Equations 3/6–8 give:
$$t(x)=\operatorname{clip}\left(1-\frac{D_d(x)}{\max(A_d,\epsilon)},0.3,0.9\right),\quad
J_c(x)=\operatorname{clip}\left(\frac{I_c(x)-A_c}{t(x)}+A_c,0,1\right).$$
This is haze/contrast restoration; it does not invert arbitrary motion blur.
The patch size 15 and clipping to displayable RGB are our choices. The fraction of
pre-clipping restoration values outside [0,1] is reported to reveal aggressive restoration.

Eq. 9 maps one interval to another:
$$p_{out}=\frac{p_{in}-O_{min}}{O_{max}-O_{min}}(D_{max}-D_{min})+D_{min}.$$
Apply channel CLAHE to **restored $J$**, not raw $I$ (Eq. 10), then map its
observed valid-pixel range to [13,255] for red, [0,242] for the dominant G/B channel, and [0,255] for
the remaining channel. The rounded bounds are the paper's Section 3.2 values.
CLAHE clip 2/grid 8 and using its observed minimum/maximum as $O_{min},O_{max}$ are
explicit choices. Constant channels and ranges ≤1/255 are not expanded; their restored
values are clipped to the destination interval instead. This avoids division by zero
and fabricating contrast from a constant channel.
Fuse $J$ and the channel-corrected image using the 2012 pyramid framework (Eq. 11).

**Reproducibility gap:** Section 3's narrative mentions HSV S/V stretching but does not
give its exact parameters or a complete numbered formula. `hsv_stretch=False` defaults
to the specified channel equations. Setting it True adds a clearly identified adaptation:
1st–99th percentile stretching of each of S and V on valid pixels. This is not claimed
as the original authors' setting. Test it separately rather than silently mixing variants.
ACCDF's “brightness” fusion weight is implemented as the saliency term of the cited
2012 framework; all four implemented terms are defined below.

**Local sample finding:** on seven existing green-heavy lobster review frames, this
implementation darkened several scenes substantially. The bounded Paper 1 notebook
gave more readable whole-frame previews in this small qualitative review. Keep ACCDF
as an experimental comparator, inspect its restoration clipping diagnostic, and do not
replace the raw dataset automatically. This is a finding about these settings and
samples, not proof that every ACCDF implementation performs poorly.
'''

FUSION_DETAILS = r'''
## Shared four-weight multiscale fusion

For each branch $X_k$ and luminance $Y_k=0.2126R+0.7152G+0.0722B$:

* Laplacian contrast: $C_k=|\Delta Y_k|$.
* Local contrast: $L_k=|Y_k-h*Y_k|$, with separable $h=[1,4,6,4,1]/16$.
* Frequency-tuned saliency: $S_k=\|\overline{\mathrm{Lab}(X_k)}-G_5*\mathrm{Lab}(X_k)\|_2$.
* Exposedness: $E_k=\exp[-(Y_k-0.5)^2/(2\cdot0.25^2)]$.

To make the weight combination fully reproducible, our engineering convention scales
each of C/L/S by its valid-pixel 99th percentile (clipped to [0,1]), then uses an equal sum:
$$W_k=\tilde C_k+\tilde L_k+\tilde S_k+E_k+\epsilon,\quad
\bar W_k=W_k/(W_1+W_2).$$
The paper motivates these four measures and normalization; the robust scaling and
equal-sum convention here are explicit implementation choices, not a claimed verbatim
paper equation. Exposedness uses scalar luminance. Lab saliency uses float Lab units.

Build Gaussian pyramids $G^l(\bar W_k)$ and Laplacian pyramids $\mathcal L^l(X_k)$:
$$F^l=\sum_{k=1}^{2}G^l(\bar W_k)\,\mathcal L^l(X_k),\qquad
F=\operatorname{collapse}(F^l).$$
Use at most five levels, stopping early on small images. Explicit upsample dimensions
handle odd image sizes. Float32 calculations are clipped and rounded once at output.

**Shared safeguards:** exclude edge-connected pixels with max RGB ≤8/255 from scene
statistics, restore those border pixels exactly, and leave flat/tiny/empty images unchanged.
No circular crop, resizing, object labels, learned weights or synthetic anatomy are used.
The dark-border threshold can also exclude genuinely dark content touching an edge;
inspect such scenes. Local filters can still be influenced by adjacent borders.
'''

def build(number, title, params, math, branch):
    def md(s): return nbf.v4.new_markdown_cell(textwrap.dedent(s).strip())
    def code(s): return nbf.v4.new_code_cell(textwrap.dedent(s).strip())
    slug = 'paper_01_fusion' if number == 1 else 'paper_17_accdf'
    config = CONFIG.replace('METHOD_OUTPUT', slug).replace('PARAMS_VALUE', repr(params))
    cells = [md(f'''# Lobster enhancement — {title}

Standalone Kaggle notebook. Upload this `.ipynb`, attach your dataset with **Add Input**,
and **Run All**. No GPU, Internet, project files, training or model downloads are required.
Images are read recursively from `/kaggle/input`, including image members inside ZIPs.
The preview code shows original and enhanced frames side by side. The final cell saves
all matching enhanced images as PNGs under `/kaggle/working/{slug}/<run>/images`.

Edit `IMAGE_FILTER` to restrict a dataset/folder, `MAX_IMAGES` for a small trial,
and `PREVIEW_CROP` to inspect lobster detail at the same coordinates. Input originals
are never modified. Output filenames include a source hash; `manifest.jsonl` maps every
result to its input. Labels are not copied or rewritten; use the manifest when pairing them.

8-bit RGB and grayscale are supported. 16-bit integer images are mapped using their full
numeric range (65535→255), not automatic per-image stretching. Transparency is composited
onto black. These are display-RGB pipelines, not calibrated RAW-camera restoration.
OpenCV's unchanged decoding preserves the stored pixel orientation; EXIF orientation is
not applied. Video files are not decoded; provide extracted frames for this notebook.
'''), code(COMMON), code('METHOD_TITLE = '+repr(title)+'\n'+config), md(math), md(FUSION_DETAILS),
             code(SHARED), code(branch), md('## Discover input images'), code(IO),
             md('## Original versus enhanced — image output from a code cell'), code(PREVIEW),
             md('## Inspect intermediate stages'), code(STAGES),
             md('## Save every matching enhanced image'), code(BATCH),
             md('''## How to judge the result

Compare antennae, claws, body outline and separation from the seabed in matched crops.
Look for clipped highlights, amplified gravel/noise, false colour and dark halos. The
manifest flags channels whose raw mean is below 1/255; enhancement cannot restore
reliable colour information that was not recorded. ACCDF can especially clip dark detail.
Try `output_blend=0.6` for a milder result and keep the settings with each output run.

These notebooks produce candidate preprocessing variants. Visual improvement is not
proof of better detection. Compare raw and enhanced variants on held-out deployment
groups before selecting a production preprocessing method. No detector benefit has
been measured by these notebooks.
''')]
    notebook = nbf.v4.new_notebook(cells=cells, metadata={
        'kernelspec': {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'},
        'language_info': {'name': 'python', 'version': '3.11'},
        'kaggle': {'accelerator': 'none', 'isInternetEnabled': False, 'language': 'python', 'sourceType': 'notebook'}})
    for i, cell in enumerate(notebook.cells):
        cell.id = f'{slug}-{i:02d}'
    nbf.validate(notebook)
    destination = ROOT / ('Lobster_Paper_01_Fusion_2012.ipynb' if number == 1 else 'Lobster_Paper_17_ACCDF.ipynb')
    nbf.write(notebook, destination)
    print(destination)

if __name__ == '__main__':
    build(1, 'Paper 1 — bounded 2012 fusion',
          dict(levels=5, output_blend=1.0, **{'lambda': .2}, min_gain=.5, max_gain=4.0,
               bilateral_sigma_color=.06, clahe_clip=2.0, clahe_grid=8, clahe_mix=1.0),
          FUSION_MATH, FUSION)
    build(17, 'Paper 17 — ACCDF',
          dict(levels=5, output_blend=1.0, patch_size=15, clahe_clip=2.0, clahe_grid=8, hsv_stretch=False),
          ACCDF_MATH, ACCDF)
