"""Build the standalone notebook reproducing the approved grayscale preview."""
from pathlib import Path
import nbformat as nbf
import build_paper_notebooks as base

CONFIG = '''
INPUT_ROOT = Path('/kaggle/input')
OUTPUT_ROOT = Path('/kaggle/working/lobster_grayscale_enhancement')
IMAGE_FILTER = '*'  # Restrict to one dataset copy, e.g. '*images/train*'
READ_ZIPS = True
SAMPLE_SIZE = 100   # Set to None to enhance ALL unique readable images.
RANDOM_SEED = 42
PREVIEW_COUNT = 6
CREATE_DOWNLOAD_ZIP = True

# Defaults exactly reproduce the grayscale preview you selected.
CHANNEL = 'auto'    # 'auto' = highest mean RGB channel; or force 'R', 'G', 'B'.
LOW_PERCENTILE = 1
HIGH_PERCENTILE = 99
CLAHE_CLIP = 1.5
CLAHE_GRID = 8
CLAHE_MIX = 0.5
BLACK_THRESHOLD = 8
'''

ALGORITHM = r'''
def scene_mask(rgb):
    dark = (rgb.max(axis=2) <= BLACK_THRESHOLD).astype(np.uint8)
    _, labels = cv2.connectedComponents(dark, connectivity=8)
    edges = np.unique(np.concatenate((labels[0],labels[-1],labels[:,0],labels[:,-1])))
    return ~np.isin(labels, edges[edges != 0])

def enhance_grayscale(rgb):
    """Return enhanced RGB uint8 and diagnostics; never mutate the input."""
    if rgb.dtype != np.uint8 or rgb.ndim != 3 or rgb.shape[2] != 3:
        raise ValueError('Expected RGB uint8 H x W x 3')
    if CHANNEL not in ('auto','R','G','B'):
        raise ValueError('CHANNEL must be auto, R, G or B')
    if not 0 <= LOW_PERCENTILE < HIGH_PERCENTILE <= 100:
        raise ValueError('Invalid percentile bounds')
    if not 0 <= CLAHE_MIX <= 1 or CLAHE_CLIP <= 0 or int(CLAHE_GRID) < 1:
        raise ValueError('Invalid CLAHE settings')
    mask = scene_mask(rgb)
    if not mask.any():
        return rgb.copy(), dict(status='unchanged_empty_scene', channel=None)
    means = rgb[mask].mean(axis=0)
    channel = int(np.argmax(means)) if CHANNEL=='auto' else 'RGB'.index(CHANNEL)
    mono = rgb[...,channel].astype(np.float32)
    lo, hi = np.percentile(mono[mask],[LOW_PERCENTILE,HIGH_PERCENTILE])
    if float(np.ptp(mono[mask])) == 0:
        # No detail to stretch; avoid turning a constant nonblack image black.
        out = np.repeat(rgb[...,channel,None],3,axis=2)
        status = 'constant_channel_grayscale'
    else:
        stretched = np.rint(np.clip((mono-lo)/max(float(hi-lo),1),0,1)*255).astype(np.uint8)
        clahe = cv2.createCLAHE(clipLimit=CLAHE_CLIP,tileGridSize=(int(CLAHE_GRID),)*2)
        enhanced = np.rint((1-CLAHE_MIX)*stretched+CLAHE_MIX*clahe.apply(stretched)).astype(np.uint8)
        out = np.repeat(enhanced[...,None],3,axis=2)
        status = 'enhanced'
    out[~mask] = rgb[~mask]
    return out, dict(status=status,channel='RGB'[channel],channel_means=means.tolist(),
                     stretch_low=float(lo),stretch_high=float(hi),valid_fraction=float(mask.mean()))
'''

RUN = r'''
from datetime import datetime, timezone
from PIL import Image, ImageDraw
from IPython.display import Image as DisplayImage, FileLink
import html

if SAMPLE_SIZE is not None and (type(SAMPLE_SIZE) is not int or SAMPLE_SIZE <= 0):
    raise ValueError('SAMPLE_SIZE must be a positive integer or None')
candidates = discover_images(INPUT_ROOT)
if not candidates:
    raise RuntimeError('No images found. Use Add Input and check INPUT_ROOT / IMAGE_FILTER.')
run_dir = OUTPUT_ROOT/datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')
image_dir, comparison_dir = run_dir/'images', run_dir/'comparisons'
image_dir.mkdir(parents=True,exist_ok=False)
comparison_dir.mkdir()
settings = {k:globals()[k] for k in ('SAMPLE_SIZE','RANDOM_SEED','CHANNEL','LOW_PERCENTILE',
    'HIGH_PERCENTILE','CLAHE_CLIP','CLAHE_GRID','CLAHE_MIX','BLACK_THRESHOLD','IMAGE_FILTER','READ_ZIPS')}
settings.update(input_root=str(INPUT_ROOT),opencv=cv2.__version__,numpy=np.__version__,
                python=platform.python_version(),algorithm='strongest_channel_grayscale_v1')
(run_dir/'settings.json').write_text(json.dumps(settings,indent=2))

def comparison_sheet(original, enhanced, source_name, details):
    canvas = Image.new('RGB',(1440,450),'white')
    draw = ImageDraw.Draw(canvas)
    draw.text((10,8),'Original',fill='black')
    draw.text((730,8),'Enhanced grayscale | channel '+str(details['channel']),fill='black')
    for col,array in enumerate((original,enhanced)):
        thumb=Image.fromarray(array); thumb.thumbnail((720,400))
        canvas.paste(thumb,(720*col,30))
    draw.text((10,434),source_name[:200],fill='black')
    return canvas

rng=np.random.default_rng(RANDOM_SEED)
seen, records, skipped = set(), [], []
start=time.perf_counter()
# Randomize before selecting; never enhance all images just to select a preview.
with (run_dir/'manifest.jsonl').open('w') as manifest:
    for index in rng.permutation(len(candidates)):
        source=candidates[int(index)]
        try:
            original=read_rgb(source)
            digest=hashlib.sha256(str(original.shape).encode()+original.tobytes()).hexdigest()
            if digest in seen:
                skipped.append(dict(source=source['name'],reason='duplicate decoded image'))
                continue
            enhanced,details=enhance_grayscale(original)
            filename=output_name(source)
            destination=image_dir/filename
            if not cv2.imwrite(str(destination),cv2.cvtColor(enhanced,cv2.COLOR_RGB2BGR)):
                raise IOError('Failed to save enhanced PNG')
            sheet=comparison_sheet(original,enhanced,source['name'],details)
            comparison=comparison_dir/(Path(filename).stem+'.jpg')
            sheet.save(comparison,quality=92)
            record=dict(source=source['name'],output=str(destination.relative_to(run_dir)),
                        comparison=str(comparison.relative_to(run_dir)),shape=list(enhanced.shape),
                        decoded_sha256=digest,details=details)
            manifest.write(json.dumps(record)+'\n');manifest.flush()
            records.append(record);seen.add(digest)
            if len(records) <= PREVIEW_COUNT:
                display(DisplayImage(filename=str(comparison),width=1440))
            if len(records)%10==0:
                print(f'{len(records)} enhanced | {len(skipped)} skipped | {time.perf_counter()-start:.1f}s')
        except Exception as exc:
            skipped.append(dict(source=source['name'],reason=str(exc)))
        if SAMPLE_SIZE is not None and len(records) >= SAMPLE_SIZE:
            break
(run_dir/'skipped.json').write_text(json.dumps(skipped,indent=2))
if not records:
    raise RuntimeError('No outputs saved; inspect skipped.json.')
cards=['<!doctype html><meta charset="utf-8"><title>Lobster grayscale results</title>',
       '<style>body{font-family:system-ui;margin:24px}img{max-width:100%}p{overflow-wrap:anywhere}</style>',
       '<h1>Original versus enhanced grayscale</h1>']
for record in records:
    cards.append('<p>'+html.escape(record['source'])+'</p><img loading="lazy" src="'+record['comparison']+'">')
(run_dir/'gallery.html').write_text('\n'.join(cards))
print(f'Done: {len(records)} unique images saved. Skipped candidates: {len(skipped)}.')
if SAMPLE_SIZE is not None and len(records)<SAMPLE_SIZE:
    print('Fewer usable unique images than requested; all available usable images were processed.')
print('Output:',run_dir)
'''

DOWNLOAD = r'''
# Download the ZIP from Kaggle's Output panel; it contains every enhanced PNG,
# comparisons, settings, mapping manifest and the HTML gallery.
if CREATE_DOWNLOAD_ZIP:
    archive_path=OUTPUT_ROOT/(run_dir.name+'_grayscale.zip')
    with zipfile.ZipFile(archive_path,'w',compression=zipfile.ZIP_STORED) as archive:
        for path in sorted(run_dir.rglob('*')):
            if path.is_file():
                archive.write(path,arcname=path.relative_to(run_dir).as_posix())
    print('Download ZIP:',archive_path)
    display(FileLink(str(archive_path)))
else:
    print('ZIP creation disabled. Download the run folder from Kaggle Output:',run_dir)
'''

def build():
    io=base.IO.split('sources = discover_images(INPUT_ROOT)')[0].replace(
        'return sources if MAX_IMAGES is None else sources[:MAX_IMAGES]','return sources')
    md=nbf.v4.new_markdown_cell; code=nbf.v4.new_code_cell
    cells=[md('''# Lobster enhancement — strongest-channel grayscale

This notebook reproduces the **right-hand grayscale enhancement you selected**.
Import into Kaggle, attach your image dataset using **Add Input**, then **Run All**.
CPU only; no Internet, GPU, model download, training or companion code files needed.

Default: enhance **100 randomly selected unique images**. Set `SAMPLE_SIZE = None` to
process the full dataset. Set `IMAGE_FILTER` to restrict input folders. Images inside ZIPs
are supported without extraction. Duplicated decoded images are skipped; sampling over
duplicate file entries is not perfectly uniform over unique scenes, so select one dataset
copy when possible. The seed reproduces the ordering for the same input files.

The notebook shows original/enhanced images side by side, saves full-size enhanced PNGs,
and creates a **downloadable ZIP** with a gallery and settings. Output is under
`/kaggle/working/lobster_grayscale_enhancement/`. Input files are never modified.

Image width/height and stored orientation are preserved. RGB PNGs have three identical
grayscale channels in the scene, while near-black border pixels are preserved exactly.
Names include a source hash to avoid collisions; `manifest.jsonl` maps them to originals.
Labels are **not** copied or renamed: use the manifest to pair labels before training.
'''),code(base.COMMON),code(CONFIG),md(r'''## Formula and exact settings

Build a valid-scene mask $M$ by excluding edge-connected pixels whose maximum RGB value
is at most 8. No circular crop is applied. The automatic channel is the highest-mean
channel, with deterministic RGB-order tie breaking:
$$c^*=\arg\max_{c\in\{R,G,B\}}\frac1{|M|}\sum_{x\in M}I_c(x).$$
“Strongest” means highest mean here; it does not prove that channel contains the most
useful detection information. Green is chosen on the green examples and red on the
red-lit example. You can force a channel with `CHANNEL` if needed.

Let $l=P_1(I_{c^*}|M)$ and $h=P_{99}(I_{c^*}|M)$ in the 0–255 input range:
$$J=\operatorname{round}\left[255\operatorname{clip}\left(\frac{I_{c^*}-l}{\max(h-l,1)},0,1\right)\right].$$
Apply CLAHE (clip limit 1.5, 8×8 tile grid) and blend:
$$E=\operatorname{round}[0.5J+0.5\,\mathrm{CLAHE}(J)].$$
Replicate E into three RGB channels and restore excluded border pixels. This is precisely
the selected preview algorithm, with a degenerate-input safeguard: a constant selected
channel is retained as constant grayscale rather than stretched to black. Empty masked
scenes pass through unchanged. These are transparent engineering settings, not a newly
claimed research-paper method.

Grayscale inputs are accepted. uint16 is scaled by 257 using its full numeric range;
alpha is composited onto black. Other numeric formats are rejected. EXIF rotation is
not applied. Provide extracted frames rather than videos. These choices match the
previous notebooks' input conversion.
'''),code(ALGORITHM),code(io),md('## Enhance the selected images and show original versus enhanced'),
             code(RUN),md('## Download all enhanced images'),code(DOWNLOAD),md('''## Adjust only after reviewing the preview

- `SAMPLE_SIZE = None`: enhance every readable unique input image.
- `CLAHE_MIX = 0.25`: reduce local-contrast amplification (default 0.5).
- `LOW_PERCENTILE = 0`, `HIGH_PERCENTILE = 100`: reduce percentile clipping, but a few
  extreme pixels can then reduce useful contrast across the scene.
- `CHANNEL = 'G'`: force green instead of choosing separately for each image.

The defaults reproduce the appearance you approved. This process also enhances gravel,
noise and bright ropes, discards colour, and can clip highlights. Inspect claws and
antennae at full resolution. It creates candidate training images; improved detection
or segmentation accuracy has not been established. Keep raw images and evaluate on
held-out deployments with the appropriate model metrics.
''')]
    nb=nbf.v4.new_notebook(cells=cells,metadata={'kernelspec':{'display_name':'Python 3','language':'python','name':'python3'},'language_info':{'name':'python'},'kaggle':{'accelerator':'none','isInternetEnabled':False,'language':'python','sourceType':'notebook'}})
    for i,c in enumerate(nb.cells):c.id=f'grayscale-{i:02d}'
    nbf.validate(nb)
    p=Path(__file__).parent/'Lobster_Strongest_Channel_Grayscale.ipynb'
    nbf.write(nb,p);print(p)

if __name__=='__main__':build()
