"""Generate standalone Ancuti 2018 notebook using shared input/export cells."""
from pathlib import Path
import textwrap
import nbformat as nbf
import build_paper_notebooks as common

ALGORITHM = r'''
def quality_weight(rgb, valid):
    """2018 weights: Laplacian contrast + saliency + saturation; no exposure term."""
    y = luminance(rgb)
    contrast = np.abs(cv2.Laplacian(y, cv2.CV_32F, ksize=1))
    lab = cv2.cvtColor(rgb.astype(np.float32), cv2.COLOR_RGB2LAB)
    # Disclosed numeric convention: put Lab dimensions on comparable unit scales.
    lab = lab / np.array([100, 255, 255], dtype=np.float32)
    mean_lab = lab[valid].mean(axis=0, dtype=np.float64).astype(np.float32)
    saliency = np.linalg.norm(cv2.GaussianBlur(lab, (5, 5), 0)-mean_lab, axis=2)
    saturation = np.sqrt(np.mean((rgb-y[..., None])**2, axis=2))
    # Eq. 7 and Section IV-B: add delta to each aggregate before normalization.
    return (contrast + saliency + saturation + .1).astype(np.float32)

def make_branches(rgb, valid, p):
    if not 0 <= p['alpha'] <= 1 or not .1 <= p['gamma'] <= 4:
        raise ValueError('Use alpha in [0,1] and gamma in [0.1,4]')
    if p['blue_compensation'] not in ('auto', 'on', 'off'):
        raise ValueError('blue_compensation must be auto, on or off')
    if not 1 <= p['max_gain'] <= 8 or p['blur_sigma'] <= 0:
        raise ValueError('Use max_gain in [1,8] and a positive blur_sigma')
    means = rgb[valid].mean(axis=0, dtype=np.float64).astype(np.float32)
    compensated = rgb.copy()
    red_deficit = max(float(means[1]-means[0]), 0)
    compensated[..., 0] += p['alpha']*red_deficit*(1-rgb[..., 0])*rgb[..., 1]
    blue_used = p['blue_compensation']=='on' or (
        p['blue_compensation']=='auto' and means[2] < means[1])
    if blue_used:
        blue_deficit = max(float(means[1]-means[2]), 0)
        compensated[..., 2] += p['alpha']*blue_deficit*(1-rgb[..., 2])*rgb[..., 1]
    compensated = np.clip(compensated, 0, 1)

    # Conventional gray-world: target is the average of the three channel means.
    cm = compensated[valid].mean(axis=0, dtype=np.float64).astype(np.float32)
    gains = np.clip(float(cm.mean())/np.maximum(cm, EPS), 1/p['max_gain'], p['max_gain'])
    balanced = np.clip(compensated*gains, 0, 1).astype(np.float32)
    balanced[~valid] = rgb[~valid]
    gamma_branch = np.power(balanced, p['gamma']).astype(np.float32)

    # Paper Eq. 6: one shared affine normalization of the RGB high-pass signal.
    detail = balanced-cv2.GaussianBlur(balanced, (0, 0), p['blur_sigma'])
    lo, hi = float(detail[valid].min()), float(detail[valid].max())
    if hi-lo > EPS:
        normalized_detail = np.clip((detail-lo)/(hi-lo), 0, 1)
        sharp_branch = .5*(balanced+normalized_detail)
    else:
        sharp_branch = balanced.copy()
    stages = {'Red / blue compensation': compensated,
              'Gray-world balance': balanced,
              'Gamma branch': gamma_branch,
              'Normalized unsharp branch': sharp_branch}
    info = {'red_compensation_deficit': red_deficit, 'blue_compensation_used': bool(blue_used),
            'gray_world_gains': gains.tolist(), 'detail_range': [lo, hi]}
    return gamma_branch, sharp_branch.astype(np.float32), stages, info
'''

MATH = r'''
## Paper and algorithm

Cosmin Ancuti, Codruta O. Ancuti, Christophe De Vleeschouwer and Philippe Bekaert,
**Color Balance and Fusion for Underwater Image Enhancement**, IEEE Transactions on
Image Processing 27(1), 379–393, 2018.
[Free author manuscript](https://documentserver.uhasselt.be/bitstream/1942/26440/1/08058463.pdf)
· [DOI](https://doi.org/10.1109/TIP.2017.2759252).

This is the 2018 paper identified as the strongest immediate research foundation in
our earlier audit. It is different from catalogue Paper 1 (CVPR 2012). This notebook
implements the 2018 compensation, gamma, normalized sharpening and three-weight
fusion design. It is a transparent research implementation, not verified author code.

### 1. Channel compensation — paper Equations 4 and 5

Let $I_c(x)\in[0,1]$ and $m_c$ be the channel mean over valid scene pixels:
$$C_R=I_R+\alpha(m_G-m_R)(1-I_R)I_G,$$
$$C_B=I_B+\alpha(m_G-m_B)(1-I_B)I_G,\qquad C_G=I_G.$$
The paper uses $\alpha=1$ and introduces blue compensation as an option for strongly
attenuated blue. For our green-heavy lobster data, `blue_compensation='auto'` enables
it when $m_B<m_G$; this threshold is our explicit operational choice. `'off'` gives
red-only compensation, used in most of the paper's examples. `'on'` always enables the
blue step. As a safeguard, negative mean deficits are set to zero so stronger channels
are not reduced by the compensation step. Values are clipped to [0,1].

Compensation transfers existing green-channel structure into weak channels. It can
improve display readability, but it does **not** recover measured red/blue information
or establish the lobster's true colour.

### 2. Conventional gray-world white balance

Using compensated means $\bar C_c$, choose a neutral target $\mu=\frac13\sum_c\bar C_c$:
$$g_c=\operatorname{clip}\left(\frac{\mu}{\max(\bar C_c,\epsilon)},1/g_{max},g_{max}\right),
\qquad B_c=\operatorname{clip}(g_c C_c,0,1).$$
The paper specifies gray-world correction; the neutral brightness target above and
gain cap $g_{max}=4$ are disclosed implementation conventions. Means use float64
accumulation to remain stable on large frames.

### 3. Two complementary inputs

Gamma branch: $X_1=B^\gamma$. Here **gamma >1 darkens** and gamma <1 brightens.
Default $\gamma=1.2$ is our moderate starting setting, not a reported paper constant.

Normalized sharpening follows paper Equation 6:
$$H=B-G_\sigma*B,\qquad N(H)=\frac{H-h_{min}}{h_{max}-h_{min}},\qquad
X_2=\frac{B+N(H)}{2}.$$
Use a **single** min/max pair across all RGB values on valid pixels, preserving the
paper's common affine normalization. Gaussian $\sigma=1$ is an implementation choice.
If the high-pass range vanishes, use $X_2=B$. The method can amplify noise as well as
useful edges; it does not add semantic or generative details.

### 4. Three fusion weights — paper Section IV-B

For each branch $X_k$, use $Y_k=0.2126R+0.7152G+0.0722B$:
$$W_{L,k}=|\Delta Y_k|,$$
$$W_{S,k}=\|\overline{\mathrm{Lab}(X_k)}-G_5*\mathrm{Lab}(X_k)\|_2,$$
$$W_{Sat,k}=\sqrt{\big[(R-Y_k)^2+(G-Y_k)^2+(B-Y_k)^2\big]/3}.$$
Sum the three weights and use the paper's regularizer $\delta=0.1$:
$$W_k=W_{L,k}+W_{S,k}+W_{Sat,k},\quad
\bar W_k=\frac{W_k+\delta}{W_1+W_2+2\delta}.$$
There is **no exposedness weight** and no separate local-contrast weight in this 2018
pipeline. For reproducibility, our saliency calculation divides OpenCV float Lab by
(100,255,255) before Euclidean distance. The Lab scaling, luminance coefficients,
5×5 saliency smoothing and discrete Laplacian stencil are numeric conventions; they
affect relative weights and are not claimed as an exact copy of the authors' code.

### 5. Multiscale fusion — paper Equation 8

Build Laplacian image pyramids and Gaussian weight pyramids:
$$F^l=G^l(\bar W_1)\mathcal L^l(X_1)+G^l(\bar W_2)\mathcal L^l(X_2),\qquad
F=\operatorname{collapse}(F^l).$$
Five levels are used unless the image is too small. Explicit upsample dimensions
support odd widths and heights. `output_blend` optionally mixes $F$ with raw input;
its default is 1, and blending with raw is an engineering control, not a paper step.

**Data safeguards:** exclude edge-connected near-black pixels (max RGB ≤8/255) from
statistics and restore them exactly after processing. Flat/tiny/empty images pass
through unchanged. No resizing or circular mask is applied. Dark scene content that
touches an edge can be included in this mask; inspect those cases. Filters near borders
can still produce edge effects. No CLAHE or extra tone-stretch is added to this pipeline.
'''

def build():
    md = lambda s: nbf.v4.new_markdown_cell(textwrap.dedent(s).strip())
    code = lambda s: nbf.v4.new_code_cell(textwrap.dedent(s).strip())
    params = dict(alpha=1.0, blue_compensation='auto', max_gain=4.0, gamma=1.2,
                  blur_sigma=1.0, levels=5, output_blend=1.0)
    config = common.CONFIG.replace('METHOD_OUTPUT', 'priority_ancuti_2018').replace('PARAMS_VALUE', repr(params))
    # Retain numerical/image pyramid helpers, replacing 2012 weight definition.
    shared = common.SHARED
    begin = shared.index('def quality_weight(')
    end = shared.index('def gaussian_pyramid(', begin)
    shared = shared[:begin]+shared[end:]
    cells = [md('''# Priority paper — Ancuti 2018 lobster image enhancement

**Kaggle:** import this notebook → **Add Input** (your image dataset) → **Run All**.
CPU is sufficient. No Internet, GPU, model download, training, or companion Python files
are needed. The formulas and complete algorithm appear below as ordinary notebook cells.

Images are read recursively from `/kaggle/input`, including image members inside ZIPs.
The preview cell shows original and enhanced images side by side; the final processing
cell saves all matching enhanced PNGs under `/kaggle/working/priority_ancuti_2018/<run>/`.
Each run contains `images/`, `settings.json` and `manifest.jsonl`. Originals are untouched.

Set `MAX_IMAGES=20` for a quick trial or `None` for all images. Use `IMAGE_FILTER` to
select folders or avoid processing both ZIP and extracted copies of the same dataset.
`PREVIEW_COUNT` controls display count only. Optional `PREVIEW_CROP=(x0,y0,x1,y1)`
shows matching lobster detail without changing output geometry. Output names include
a source hash; the manifest pairs them with input names. Labels are not copied or renamed.

Grayscale is expanded to RGB; uint16 input is scaled using the full 0–65535 range, not
auto-exposed. Alpha is composited onto black. Other numeric image types are rejected.
OpenCV preserves stored pixel orientation; EXIF rotation is not applied. Provide extracted
frames for videos. These are display-RGB enhancements, not calibrated camera-RAW recovery.
'''), code(common.COMMON), code("METHOD_TITLE = 'Priority paper — Ancuti 2018 fusion'\n"+config),
             md(MATH), md('## Complete algorithm — no project imports needed'),
             code(shared), code(ALGORITHM), md('## Discover Kaggle input images'), code(common.IO),
             md('## Original versus enhanced — displayed by this code cell'), code(common.PREVIEW),
             md('## Inspect compensation, balance, branches and fusion weights'), code(common.STAGES),
             md('## Save all matching enhanced images'), code(common.BATCH),
             md('''## Interpretation and next comparison

Compare lobster body boundaries, antennae, claws and separation from the seabed at the
same crop and scale. Also check gravel/noise, artificial colour, shadows and halos.
The raw channel means and depleted-channel flags in the manifest help identify inputs
whose colour is especially uncertain. A neutral-looking result does not establish true colour.

Use the default settings as a starting point. `blue_compensation='off'` tests red-only
compensation. Gamma 1.0 removes gamma adjustment; 1.5 makes that branch darker.
`output_blend=0.6` softens the complete enhancement. Each change produces a separate run
with saved parameters, allowing an auditable comparison. Do not choose settings using
held-out test labels. Visual readability and lobster detection accuracy are different
outcomes; this notebook does not measure or promise a detector improvement.
''')]
    nb = nbf.v4.new_notebook(cells=cells, metadata={
        'kernelspec': {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'},
        'language_info': {'name': 'python', 'version': '3.11'},
        'kaggle': {'accelerator': 'none', 'isInternetEnabled': False, 'language': 'python', 'sourceType': 'notebook'}})
    for i, cell in enumerate(nb.cells):
        cell.id = f'priority-2018-{i:02d}'
    nbf.validate(nb)
    destination = Path(__file__).parent/'Lobster_Priority_Ancuti_2018.ipynb'
    nbf.write(nb, destination)
    print(destination)

if __name__ == '__main__':
    build()
