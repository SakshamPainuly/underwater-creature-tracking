"""Builds Lobster_Diffusion_Enhancement_Training.ipynb (readable cells, no hidden code).

Experiment: does enhancing every frame with a pretrained underwater diffusion model (DM_underwater, Tang et al.,
ACM MM 2023) improve detection on our own human-labelled validation split compared with raw images? Enhancement is
run offline on all splits; training recipe, seed and evaluator are identical to Lobster_Augmentation_Training.ipynb.
"""
from pathlib import Path

import nbformat as nbf

cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip()))

md(r"""
# Lobster detector: does diffusion enhancement help? (canonical-v2)

| Arm | Train and val images | Labels |
|---|---|---|
| `baseline` | raw frames, Ultralytics default augmentation | canonical-v2 |
| `diffusion` | every frame enhanced offline by DM_underwater (10-step DDIM), same augmentation | canonical-v2, unchanged |

**Enhancer.** DM_underwater ("Underwater Image Enhancement by Transformer-based Diffusion Model with Non-uniform
Sampling for Skip Strategy", Tang, Kawasaki & Iwaguchi, ACM MM 2023;
[code](https://github.com/piggy2009/DM_underwater), pinned commit `cb7a4a5`). Chosen because its released checkpoint
samples in 10 steps and its network is fully convolutional with channel attention only, so it runs on the full
1920×1080 frame with no resize or tiling: same pixel grid, so the boxes stay valid. Trained on paired underwater
benchmarks (UIEB/LSUI-style scenes), not on our cameras or on lobsters.

**What can go wrong (check section 6 before trusting the numbers):** a diffusion model can invent texture or smooth
away faint lobsters. Section 6 shows raw vs enhanced close-ups of boxed lobsters and measures fine detail inside boxes
and on empty seabed.

**Fair comparison.** Same model, recipe, seed, epochs and validation frames. The `diffusion` arm is trained *and*
scored on enhanced frames (deployment would enhance first). Compared with the paired group bootstrap from
`underwater_lobster/evaluation.py`. Test frames are enhanced too (for a later locked-test run) but never scored here.

**Inputs to attach (Add Input):**
1. `lobster-kit` (canonical-v2 labels + evaluator), as for the other notebooks.
2. The original images (Set 100 + Set 2000), as for the other notebooks.
3. Optional: an earlier run of *this* notebook (Notebook Output) to reuse its `diffusion_enhanced/` frames and skip
   enhancement; optional: an earlier baseline run, with `BASELINE_WEIGHTS = "find"`.

Then **GPU T4**, Internet on (clones the repo, downloads the 74 MB checkpoint from the authors' Google Drive),
**Save Version → Save & Run All**. Download `lobster_results.zip`.

**Output:** results as in the other notebooks, plus the enhanced frames in `/kaggle/working/diffusion_enhanced/`
(~8 GB, not in the zip) because they are expensive to regenerate; set `SAVE_ENHANCED = False` to keep them in scratch.

**Time:** enhancement speed on a T4 is not yet measured. Section 5 times the first frames and prints a projection;
it stops if the projection exceeds `MAX_ENHANCE_HOURS`. Training: ~25 s per epoch (measured 25 Oct, baseline).
""")

md("## 1. Settings\nChange values here only. Everything below reads from these.")
code(r"""
import os
from pathlib import Path

SMOKE_TEST   = os.environ.get("LOBSTER_SMOKE") == "1"   # True = tiny fast run (results meaningless)

MODEL        = "yolo11n.pt"   # identical recipe to the augmentation, pseudo-label and external-data baselines
IMGSZ        = 960
EPOCHS       = 60
PATIENCE     = 20
BATCH        = 8
SEED         = 42

RUN_ARMS = ["baseline", "diffusion"]
BASELINE_WEIGHTS = None       # earlier baseline best.pt (same recipe) to skip retraining: a path, or "find" to use the
                              # runs/baseline/weights/best.pt of an earlier run attached as an input

# Enhancer: DM_underwater, official code and checkpoint.
DM_REPO      = "https://github.com/piggy2009/DM_underwater"
DM_COMMIT    = "cb7a4a5734b575279c16e52ffd1d3e21dd673fcf"
DM_GDRIVE_ID = "1As3Pd8W6XmQBU__83iYtBT5vssoZHSqn"      # README link -> I950000_E3369_gen.pth
DM_SHA256    = "3869546f5350f481d9915fabc87aa4e424faa35c3c7d19c0325a2344daf21f6d"   # checked 27 Oct 2026
DM_WEIGHTS   = None           # path to I950000_E3369_gen.pth if attached as an input (Drive quota errors); None = find
                              # it under the inputs, else download
ENHANCE_AMP  = True           # fp16 autocast; needed on a T4 (a full frame in fp32 runs out of its 14.5 GB). Section 5
                              # reports the fp16-vs-fp32 pixel difference on a crop
ENHANCE_SPLITS = ("train", "val", "test")   # test is enhanced for a later locked-test run; never scored here
MAX_ENHANCE_HOURS = 7.0       # stop before enhancing if the timed projection exceeds this (Kaggle sessions end at 12 h)
SAVE_ENHANCED = True          # keep enhanced PNGs in the saved output (reusable by attaching this run); not zipped

INPUT = Path(os.environ.get("LOBSTER_INPUT", "/kaggle/input"))
WORK  = Path(os.environ.get("LOBSTER_WORK", "/kaggle/working"))       # saved output
SCRATCH = Path(os.environ.get("LOBSTER_SCRATCH", "/tmp/lobster_scratch"))  # not saved: repo, views, runs, sheets
ENH_DIR = (WORK if SAVE_ENHANCED else SCRATCH) / "diffusion_enhanced"
""")

md("## 2. Install the pinned Ultralytics version")
code(r"""
import subprocess, sys
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")   # full-frame enhancement: less fragmentation
SCRATCH.mkdir(parents=True, exist_ok=True)
os.chdir(SCRATCH)   # Ultralytics downloads (yolo11n.pt, AMP-check weights) land here, not in the saved output
if not os.environ.get("LOBSTER_INPUT"):
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "ultralytics==8.4.177", "einops", "gdown"], check=True)
import ultralytics, torch
print("ultralytics", ultralytics.__version__, "| torch", torch.__version__,
      "| GPU:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none (CPU)")
DEVICE = 0 if torch.cuda.is_available() else "cpu"
if DEVICE == "cpu" and not SMOKE_TEST:
    raise SystemExit("No GPU. In the right panel set Accelerator -> GPU T4 x1, or set SMOKE_TEST = True.")
""")

md("""## 3. Find the kit and our images
Same checks as the other notebooks: images are found by file name; the same name with different content, or images
that look enhanced rather than raw, stop the run. Folders named `diffusion_enhanced` (an attached earlier run of this
notebook) are skipped here and handled in section 5.""")
code(r"""
import json, hashlib, random, shutil, time
from collections import Counter
import numpy as np, cv2

IMG_EXT = {".png", ".jpg", ".jpeg"}

kit_hits = sorted(INPUT.rglob("canonical_v2/images.json"))
assert kit_hits, "lobster_kit not found. Attach the lobster-kit dataset (Add Input)."
CANON = kit_hits[0].parent
sys.path.insert(0, str(CANON.parent))
from underwater_lobster import canonical as C, evaluation as E

summary = json.loads((CANON / "summary.json").read_text())
assert summary["version"] == "canonical-v2", summary["version"]
records    = C.load(CANON)
conditions = json.loads((CANON / "conditions.json").read_text())["images"]
LABELS = CANON / "labels"

by_stem, all_paths = {}, {}
for dirpath, dirnames, files in os.walk(INPUT, followlinks=True):
    if {"lobster_kit", "diffusion_enhanced"} & set(Path(dirpath).parts):
        dirnames[:] = []; continue
    for f in sorted(files):
        p = Path(dirpath) / f
        if p.suffix.lower() in IMG_EXT:
            all_paths.setdefault(p.stem, []).append(p)
            by_stem.setdefault(p.stem, p)
canon_ids = {r["id"] for r in records}   # other files (e.g. plots in an attached earlier run) are ignored
conflicts = [ps for stem, ps in all_paths.items() if stem in canon_ids
             and len(ps) > 1 and len({hashlib.md5(q.read_bytes()).hexdigest() for q in ps}) > 1]
if conflicts:
    raise SystemExit(f"{len(conflicts)} file names exist with DIFFERENT content, e.g. {[str(q) for q in conflicts[0]]}. "
                     "Attach only the raw images (remove enhanced/augmented datasets).")

def colour_spread(paths):
    s = [np.ptp(cv2.imread(str(q), cv2.IMREAD_REDUCED_COLOR_4).reshape(-1, 3).mean(0)) for q in paths]
    return float(np.median(s)) if s else None
sample = sorted(r["id"] for r in records if r["id"] in by_stem)[::10]
med = colour_spread([by_stem[s] for s in sample])
print(f"labelled images: median colour spread {med:.0f} (raw ~150, enhanced < 10)")
if med < 40:
    raise SystemExit("Our images look enhanced, not raw. Attach the original images.")

missing = [r["id"] for r in records if r["id"] not in by_stem]
if missing and not SMOKE_TEST:
    raise SystemExit(f"{len(missing)} canonical images not found, e.g. {missing[:3]}. Attach the original image dataset.")
records = [r for r in records if r["id"] in by_stem]
parts = C.partition(records, "holdout")
train_rows, val_rows, test_rows = parts["train"], parts["val"], parts["test"]
if SMOKE_TEST:
    rnd = random.Random(0)
    for rows in (train_rows, val_rows, test_rows):
        rnd.shuffle(rows)
    train_rows, val_rows, test_rows = train_rows[:24], val_rows[:12], test_rows[:4]
    EPOCHS, PATIENCE, IMGSZ, BATCH = 2, 2, 320, 4
tags = lambda rid: set(conditions.get(rid, {}).get("tags", []))
rec_by_id = {r["id"]: r for r in records}
print(f"train {len(train_rows)} | val {len(val_rows)} | test (enhanced, not scored) {len(test_rows)}")
""")

md("## 4. Helpers")
code(r"""
def make_view(name, train_items, val_items):
    # items: (image_path, yolo_label_text, link_name). Symlinks images; writes labels.
    root = SCRATCH / "views" / name
    if root.exists():
        shutil.rmtree(root)
    for split, items in (("train", train_items), ("val", val_items)):
        (root / "images" / split).mkdir(parents=True); (root / "labels" / split).mkdir(parents=True)
        for img, text, link in items:
            (root / "images" / split / f"{link}{img.suffix}").symlink_to(img)
            (root / "labels" / split / f"{link}.txt").write_text(text)
    y = root / "data.yaml"
    y.write_text(f"path: {root}\ntrain: images/train\nval: images/val\nnc: 1\nnames: [lobster]\n")
    return y

def train(name, yaml_path):
    from ultralytics import YOLO
    t0 = time.time()
    res = YOLO(MODEL).train(data=str(yaml_path), epochs=EPOCHS, patience=PATIENCE, imgsz=IMGSZ,
                            batch=BATCH, seed=SEED, deterministic=True, device=DEVICE, workers=4, cache="ram",
                            project=str(SCRATCH / "runs"), name=name, exist_ok=True, plots=True, verbose=False)
    run, keep = Path(res.save_dir), WORK / "runs" / name   # copy results only; batch mosaics stay in scratch
    (keep / "weights").mkdir(parents=True, exist_ok=True)
    for f in ("weights/best.pt", "results.csv", "args.yaml", "results.png"):
        if (run / f).exists():
            shutil.copy2(run / f, keep / f)
    print(f"{name}: trained in {(time.time()-t0)/60:.1f} min -> {keep / 'weights' / 'best.pt'}")
    return keep / "weights" / "best.pt"

def evaluate(weights, tag, images_dir):
    # images_dir: where E.predict finds each val frame by file stem (raw inputs, or the enhanced frames)
    out = WORK / "predictions" / f"{tag}_val.jsonl"
    out.parent.mkdir(exist_ok=True)
    if out.exists():
        out.unlink(); out.with_suffix(".meta.json").unlink(missing_ok=True)
    E.predict(weights, val_rows, images_dir, out, imgsz=IMGSZ, device=DEVICE)
    ev = E.Evaluation(val_rows, E.load_predictions(out), conditions)
    thr = ev.choose_threshold("f1")
    rep = ev.report(thr, bootstrap=1000)
    rep.update(model=tag, weights=str(weights), images=str(images_dir), threshold_rule="F1-optimal on validation",
               split="val", canonical=summary["version"], canonical_fingerprint=summary["content_fingerprint"])
    (WORK / "reports").mkdir(exist_ok=True)
    (WORK / "reports" / f"{tag}_val.json").write_text(json.dumps(rep, indent=2))
    o, op = rep["overall"], rep["overall"]["operating_point"]
    ci = rep["bootstrap_95ci"]["ap50_95"]
    print(f"{tag}: AP50-95 {o['ap50_95']:.3f} (95% CI {ci['low']:.3f}-{ci['high']:.3f}) | AP50 {o['ap50']:.3f} | "
          f"recall@0.5FPPI {o['recall@0.5fppi']:.3f} | at conf {thr:.2f}: P {op['precision'] or 0:.3f} "
          f"R {op['recall'] or 0:.3f} FP/neg-img {op['fp_per_negative_image'] or 0:.2f}")
    return ev, rep

def xyxy_px(r):
    W_, H_ = r["width"], r["height"]
    return [((x - w / 2) * W_, (y - h / 2) * H_, (x + w / 2) * W_, (y + h / 2) * H_) for x, y, w, h in r["boxes"]]

def tile(img, w, h, text=None):
    t = cv2.resize(img, (w, h), interpolation=cv2.INTER_AREA)
    if text:
        cv2.putText(t, text, (6, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(t, text, (6, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    return t

def contact_sheet(tiles, cols, name):   # written to scratch and shown inline; not part of the saved output
    if not tiles:
        print("nothing to show for", name); return
    from IPython.display import Image as Show, display
    blank = np.zeros_like(tiles[0])
    rows = [np.hstack(tiles[i:i + cols] + [blank] * (cols - len(tiles[i:i + cols]))) for i in range(0, len(tiles), cols)]
    path = SCRATCH / "sheets" / name
    path.parent.mkdir(exist_ok=True)
    cv2.imwrite(str(path), np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 90])
    display(Show(filename=str(path), width=1200))

def md5(p):
    return hashlib.md5(Path(p).read_bytes()).hexdigest()

(WORK / "reports").mkdir(parents=True, exist_ok=True)
label_text = lambda rid: (LABELS / f"{rid}.txt").read_text()
""")

md("""## 5. Enhance every frame with DM_underwater (offline)
The enhancer lives in a small module written by the next cell. It loads the official UNet from the pinned repo and
re-implements the repo's own 10-step sampler (`p_sample_loop`, DDIM, eta = 0, timesteps searched by the authors,
fixed noise seed 44444) without the repo's training-only imports. Each frame: RGB in [−1, 1], reflect-padded to a
multiple of 8, enhanced at full resolution, cropped back, saved as PNG under the same file name.

Checks before the long run:
1. **Same output as the repo:** on a 128×128 crop, the repo's `GaussianDiffusion.super_resolution` and this module
   (fp32) must agree to within 1 grey level.
2. **fp16 vs fp32** on a 768×512 crop (mean and 99.9th-percentile pixel difference), if `ENHANCE_AMP`. A full
   frame in fp32 needs more than the T4's 14.5 GB (measured 27 Oct), so the run itself uses fp16.
3. **Memory:** peak GPU memory for one full frame at the run's precision.
4. **Speed:** the first frames are timed and the total projected; the run stops if it exceeds `MAX_ENHANCE_HOURS`.

Frames already enhanced (in `ENH_DIR` from a resumed session, or in an attached earlier run whose manifest matches
the commit, checkpoint, precision and raw-file md5) are reused, not recomputed.""")
code(r'''
%%writefile "{SCRATCH}/lobster_diffusion_enhance.py"
"""DM_underwater (Tang, Kawasaki & Iwaguchi, ACM MM 2023) inference at native resolution.

Network: the official repo's `model/ddpm_trans_modules/unet.py` (pinned commit). Sampler: the repo's own 10-step
DDIM (`p_sample_loop`, conditional branch, eta = 0) re-implemented here so the repo's training-only imports (VGG
loss, wandb) are not needed. The UNet is fully convolutional with channel (ECA) attention only, so it runs on the full
frame without resizing: input reflect-padded to a multiple of 8, output cropped back. Same pixel grid as the raw
frame, so the canonical-v2 boxes stay valid.
"""
import numpy as np
import torch
import torch.nn.functional as F

# config/underwater.json of commit cb7a4a5
UNET_KW = dict(in_channel=6, out_channel=3, inner_channel=48, norm_groups=24, channel_mults=[1, 2, 4, 8, 8],
               attn_res=[16], res_blocks=2, dropout=0.2, image_size=256)
N_TIMESTEP, LINEAR_START, LINEAR_END = 2000, 1e-6, 1e-2
STEPS = (1898, 1640, 1539, 1491, 1370, 1136, 972, 858, 680, 340)   # p_sample_loop default (searched by the authors)
NOISE_SEED = 44444                                                 # p_sample_loop's generator seed


class Enhancer:
    def __init__(self, weights, device="cuda", amp=True):
        from model.ddpm_trans_modules.unet import UNet   # repo root must be on sys.path
        sd = torch.load(weights, map_location="cpu", weights_only=True)
        sd = {k[len("denoise_fn."):]: v for k, v in sd.items() if k.startswith("denoise_fn.")}
        self.net = UNet(**UNET_KW)
        self.net.load_state_dict(sd, strict=True)
        self.net.eval().to(device)
        self.device, self.amp = device, amp and str(device).startswith("cuda")
        betas = torch.tensor(np.linspace(LINEAR_START, LINEAR_END, N_TIMESTEP), dtype=torch.float32, device=device)
        self.alpha_bar = (1.0 - betas).cumprod(dim=0)   # as in p_sample_ddim2 (float32 cumprod)

    @torch.no_grad()
    def __call__(self, bgr):
        """BGR uint8 HxWx3 -> enhanced BGR uint8 of the same shape."""
        h, w = bgr.shape[:2]
        x = torch.from_numpy(np.ascontiguousarray(bgr[..., ::-1])).to(self.device).permute(2, 0, 1)[None].float()
        x = x / 127.5 - 1.0                                            # RGB in [-1, 1], as transform_augment
        ph, pw = (-h) % 8, (-w) % 8
        cond = F.pad(x, (0, pw, 0, ph), mode="reflect") if ph or pw else x
        g = torch.Generator(device=self.device).manual_seed(NOISE_SEED)
        img = torch.randn(cond.shape, device=self.device, generator=g)
        for j, t in enumerate(STEPS):
            at = self.alpha_bar[t]
            at_next = self.alpha_bar[STEPS[j + 1]] if j + 1 < len(STEPS) else torch.ones_like(at)
            tt = torch.full((1,), t, device=self.device, dtype=torch.long)
            with torch.autocast("cuda", dtype=torch.float16, enabled=self.amp):
                et = self.net(torch.cat([cond, img], dim=1), tt)
            et = et.float()
            x0 = (img - et * (1 - at).sqrt()) / at.sqrt()
            img = at_next.sqrt() * x0 + (1 - at_next).sqrt() * et      # eta = 0
        out = img[0, :, :h, :w].clamp(-1, 1)                           # repo saves after clamping to [-1, 1]
        out = ((out + 1) * 127.5).round().byte().permute(1, 2, 0).cpu().numpy()
        return np.ascontiguousarray(out[..., ::-1])
''')
code(r"""
# Pinned repo and checkpoint
DM_DIR = SCRATCH / "DM_underwater"
if not (DM_DIR / ".git").exists():
    subprocess.run(["git", "clone", "-q", DM_REPO, str(DM_DIR)], check=True)
subprocess.run(["git", "-C", str(DM_DIR), "checkout", "-q", DM_COMMIT], check=True)
sys.path[:0] = [str(DM_DIR), str(SCRATCH)]

def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()

weights = Path(DM_WEIGHTS) if DM_WEIGHTS else next(iter(sorted(INPUT.rglob("I950000_E3369_gen.pth"))), None)
if weights is None:
    weights = SCRATCH / "I950000_E3369_gen.pth"
    if not weights.exists():
        import gdown
        gdown.download(id=DM_GDRIVE_ID, output=str(weights), quiet=True)
got = sha256(weights)
assert got == DM_SHA256, f"checkpoint {weights} sha256 {got} != expected {DM_SHA256}"
print("checkpoint OK:", weights)

import importlib, lobster_diffusion_enhance as DM
importlib.reload(DM)
enh_device = "cuda" if torch.cuda.is_available() else "cpu"
enhancer = DM.Enhancer(weights, device=enh_device, amp=ENHANCE_AMP)
DM_MANIFEST_KEY = dict(repo_commit=DM_COMMIT, weights_sha256=DM_SHA256, amp=enhancer.amp, steps=list(DM.STEPS),
                       noise_seed=DM.NOISE_SEED)

# Check 1: identical to the repo's own sampler (fp32, 128x128 crop of a val frame)
from model.ddpm_trans_modules import diffusion as repo_diffusion, unet as repo_unet
gd = repo_diffusion.GaussianDiffusion(repo_unet.UNet(**DM.UNET_KW), 256, 3, "l1", True, None)
missing_keys = gd.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True), strict=False).missing_keys
assert not [k for k in missing_keys if k.startswith("denoise_fn.")], missing_keys[:5]
gd.set_new_noise_schedule(dict(schedule="linear", n_timestep=DM.N_TIMESTEP, linear_start=DM.LINEAR_START,
                               linear_end=DM.LINEAR_END), enh_device)
gd.eval().to(enh_device)
probe = cv2.imread(str(by_stem[val_rows[0]["id"]]))
crop = np.ascontiguousarray(probe[400:528, 800:928])
x = torch.from_numpy(crop[..., ::-1].copy()).permute(2, 0, 1)[None].float().to(enh_device) / 127.5 - 1
ref = gd.super_resolution({"SR": x, "style": x})   # returns ret_img[-1]: the final image, no batch dim
ref = ref if ref.dim() == 3 else ref[0]
ref = ((ref.clamp(-1, 1) + 1) * 127.5).round().byte().permute(1, 2, 0).cpu().numpy()[..., ::-1]
amp_was, enhancer.amp = enhancer.amp, False
ours = enhancer(crop)
diff_repo = int(np.abs(ref.astype(int) - ours.astype(int)).max())
print(f"check 1, repo sampler vs this module (fp32, 128x128): max difference {diff_repo} grey levels")
assert diff_repo <= 1, "this module does not reproduce the repo's sampler"
del gd, ref, x
torch.cuda.empty_cache() if torch.cuda.is_available() else None

# Check 2: fp16 vs fp32 on a 768x512 centre crop (a full frame in fp32 does not fit a 16 GB T4: measured 27 Oct)
check = dict(repo_vs_module_max_diff=diff_repo)
mid = np.ascontiguousarray(probe[probe.shape[0] // 2 - 256:probe.shape[0] // 2 + 256,
                                 probe.shape[1] // 2 - 384:probe.shape[1] // 2 + 384])
mid32 = enhancer(mid)
enhancer.amp = amp_was
if enhancer.amp:
    d = np.abs(enhancer(mid).astype(int) - mid32.astype(int))
    check.update(fp16_vs_fp32_mean=round(float(d.mean()), 3), fp16_vs_fp32_p999=float(np.percentile(d, 99.9)))
    print(f"check 2, fp16 vs fp32 on a 768x512 crop: mean {d.mean():.2f}, "
          f"99.9th percentile {np.percentile(d, 99.9):.0f} grey levels")

# Check 3: one full frame at the run's precision fits in GPU memory
if torch.cuda.is_available():
    torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
_ = enhancer(probe)
check["full_frame_peak_gb"] = round(torch.cuda.max_memory_allocated() / 1e9, 2) if torch.cuda.is_available() else None
print(f"check 3, full {probe.shape[1]}x{probe.shape[0]} frame ({'fp16' if enhancer.amp else 'fp32'}): "
      f"peak GPU memory {check['full_frame_peak_gb']} GB")
""")
code(r"""
# Enhance all frames in ENHANCE_SPLITS (resumable; reuses a matching attached earlier run)
ENH_DIR.mkdir(parents=True, exist_ok=True)
split_rows = dict(train=train_rows, val=val_rows, test=test_rows)
todo_rows = [r for s in ENHANCE_SPLITS for r in split_rows[s]]
manifest_path = ENH_DIR / "manifest.json"
manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else dict(DM_MANIFEST_KEY, images={})
assert {k: manifest[k] for k in DM_MANIFEST_KEY} == DM_MANIFEST_KEY, "ENH_DIR holds frames from other settings"

raw_md5 = {}
def raw_hash(rid):
    if rid not in raw_md5:
        raw_md5[rid] = md5(by_stem[rid])
    return raw_md5[rid]

enh_path, reused = {}, Counter()
for rid, m in manifest["images"].items():     # resumed session
    p = ENH_DIR / f"{rid}.png"
    if rid in rec_by_id and p.exists() and m["raw_md5"] == raw_hash(rid):
        enh_path[rid] = p; reused["this session folder"] += 1
for mp in sorted(INPUT.rglob("diffusion_enhanced/manifest.json")):   # attached earlier run
    old = json.loads(mp.read_text())
    if {k: old.get(k) for k in DM_MANIFEST_KEY} != DM_MANIFEST_KEY:
        print("ignored (different settings):", mp); continue
    for rid, m in old["images"].items():
        p = mp.parent / f"{rid}.png"
        if rid in rec_by_id and rid not in enh_path and p.exists() and m["raw_md5"] == raw_hash(rid):
            enh_path[rid] = p; manifest["images"][rid] = m; reused[str(mp.parent)] += 1
print("reused enhanced frames:", dict(reused) or "none")

todo = [r for r in todo_rows if r["id"] not in enh_path]
t0, n_timed = time.time(), 0
for i, r in enumerate(todo):
    rid = r["id"]
    raw = cv2.imread(str(by_stem[rid]))
    if raw is None or raw.shape[:2] != (r["height"], r["width"]):
        raise ValueError(f"{rid}: cannot read, or size differs from canonical-v2")
    out = enhancer(raw)
    assert out.shape == raw.shape and out.dtype == np.uint8
    p = ENH_DIR / f"{rid}.png"
    cv2.imwrite(str(p), out)
    enh_path[rid] = p
    manifest["images"][rid] = dict(raw_md5=raw_hash(rid), split=r["split"])
    n_timed += 1
    if n_timed == 5:
        per = (time.time() - t0) / 5
        hours = per * len(todo) / 3600
        print(f"{per:.1f} s per frame -> {len(todo)} frames in about {hours:.1f} h")
        if hours > MAX_ENHANCE_HOURS and not SMOKE_TEST:
            manifest_path.write_text(json.dumps(manifest))
            raise SystemExit(f"Projected {hours:.1f} h > MAX_ENHANCE_HOURS. Options: ENHANCE_SPLITS = ('train', 'val') "
                             "to skip test; or Save Version with the frames done so far and attach that output to "
                             "a new run to continue (frames are reused).")
    if (i + 1) % 100 == 0:
        manifest_path.write_text(json.dumps(manifest))   # resumable checkpoint
        print(f"  {i + 1}/{len(todo)} frames, {(time.time() - t0) / 60:.0f} min")
manifest_path.write_text(json.dumps(manifest))
missing_enh = [r["id"] for r in todo_rows if r["id"] not in enh_path]
assert not missing_enh, f"{len(missing_enh)} frames not enhanced"
enhance_info = dict(DM_MANIFEST_KEY, checks=check, enhanced_now=n_timed, reused=dict(reused),
                    minutes=round((time.time() - t0) / 60, 1),
                    seconds_per_frame=round((time.time() - t0) / n_timed, 2) if n_timed else None,
                    frames={s: len(split_rows[s]) for s in ENHANCE_SPLITS})
print(json.dumps(enhance_info, indent=1))

# One folder of links per arm: E.predict finds val frames by file stem, so raw and enhanced files (same names, e.g.
# from an attached earlier run) must never share the folder it searches
def link_folder(name, paths):
    d = SCRATCH / name
    shutil.rmtree(d, ignore_errors=True); d.mkdir()
    for rid, p in paths.items():
        (d / f"{rid}{Path(p).suffix}").symlink_to(Path(p).resolve())
    return d
RAW_ALL = link_folder("raw_all", {r["id"]: by_stem[r["id"]] for r in val_rows})
ENH_ALL = link_folder("enhanced_all", enh_path)
""")

md("""## 6. Visual and detail check before training
**First sheet:** 8 random val frames, raw (left) beside enhanced (right), boxes in white.
**Second sheet:** close-ups of boxed lobsters, raw beside enhanced, to look for invented texture or lobsters smoothed
away. If the enhanced lobsters look worse, stop here and do not spend GPU time on training.

**Detail numbers** (train + val, high-pass grey SD as in the augmentation notebook): `box` = inside lobster boxes,
`seabed` = random empty patches away from boxes and the black border. Ratio enhanced/raw: seabed < 1 means noise or
grain was removed; box < seabed ratio means lobsters lost more detail than the background did.""")
code(r"""
def highpass_sd(img, x0, y0, x1, y1):
    reg = cv2.GaussianBlur(cv2.cvtColor(img[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY).astype(np.float32), (0, 0), 1.2)
    return float((reg - cv2.GaussianBlur(reg, (0, 0), 6)).std())

rng = random.Random(SEED)
ratios = dict(box=[], seabed=[])
for r in rng.sample(train_rows + val_rows, min(150, len(train_rows) + len(val_rows))):
    raw, en = cv2.imread(str(by_stem[r["id"]])), cv2.imread(str(enh_path[r["id"]]))
    boxes = [tuple(int(round(v)) for v in b) for b in xyxy_px(r)]
    for x1, y1, x2, y2 in boxes:
        x1, y1, x2, y2 = max(0, x1), max(0, y1), min(r["width"], x2), min(r["height"], y2)
        if x2 - x1 >= 16 and y2 - y1 >= 16:
            a = highpass_sd(raw, x1, y1, x2, y2)
            if a > 0.3:
                ratios["box"].append(highpass_sd(en, x1, y1, x2, y2) / a)
    for _ in range(3):
        s = 96
        x, y = rng.randint(0, r["width"] - s), rng.randint(0, r["height"] - s)
        if any(x < b[2] and b[0] < x + s and y < b[3] and b[1] < y + s for b in boxes):
            continue
        if (raw[y:y + s, x:x + s].max(2) < 16).mean() > 0.05:
            continue
        a = highpass_sd(raw, x, y, x + s, y + s)
        if a > 0.3:
            ratios["seabed"].append(highpass_sd(en, x, y, x + s, y + s) / a)
detail = {k: dict(n=len(v), median_ratio=round(float(np.median(v)), 3) if v else None,
                  p10=round(float(np.percentile(v, 10)), 3) if v else None,
                  p90=round(float(np.percentile(v, 90)), 3) if v else None) for k, v in ratios.items()}
enhance_info["detail_ratio_enhanced_over_raw"] = detail
print(json.dumps(detail, indent=1))

pairs, zooms = [], []
for r in random.Random(SEED).sample(val_rows, min(8, len(val_rows))):
    raw, en = cv2.imread(str(by_stem[r["id"]])), cv2.imread(str(enh_path[r["id"]]))
    clean_raw, clean_en = raw.copy(), en.copy()
    for x1, y1, x2, y2 in xyxy_px(r):
        for im in (raw, en):
            cv2.rectangle(im, (int(x1), int(y1)), (int(x2), int(y2)), (255, 255, 255), 2)
        cx, cy, half = int((x1 + x2) / 2), int((y1 + y2) / 2), int(0.8 * max(x2 - x1, y2 - y1, 40))
        sl = np.s_[max(0, cy - half):cy + half, max(0, cx - half):cx + half]
        if len(zooms) < 24 and clean_raw[sl].size:
            zooms += [tile(clean_raw[sl], 256, 256, "raw"), tile(clean_en[sl], 256, 256, "diffusion")]
    pairs += [tile(raw, 640, 360, f"raw {r['group']}"), tile(en, 640, 360, "diffusion")]
contact_sheet(pairs, 4, "diffusion_examples.jpg")
contact_sheet(zooms, 6, "diffusion_zooms.jpg")
""")

md("""## 7. Train and evaluate each arm
`baseline` trains and is scored on raw frames; `diffusion` trains and is scored on enhanced frames. Same labels.
The training log prints minutes per epoch.""")
code(r"""
evals, arm_info = {}, {}
for arm in RUN_ARMS:
    print(f"\n=== {arm}")
    if arm == "baseline":
        arm_info[arm] = dict(train_images=len(train_rows), images="raw")
        if BASELINE_WEIGHTS == "find":
            hits = sorted(INPUT.rglob("runs/baseline/weights/best.pt"))
            assert hits, "BASELINE_WEIGHTS='find' but no runs/baseline/weights/best.pt under the inputs"
            print("baseline weights:", hits[0], f"({len(hits)} found)")
            w = hits[0]
        else:
            items = lambda rows: [(by_stem[r["id"]], label_text(r["id"]), r["id"]) for r in rows]
            w = Path(BASELINE_WEIGHTS) if BASELINE_WEIGHTS else train(arm, make_view(arm, items(train_rows), items(val_rows)))
        images_dir = RAW_ALL
    elif arm == "diffusion":
        arm_info[arm] = dict(train_images=len(train_rows), images="DM_underwater enhanced", **enhance_info)
        items = lambda rows: [(enh_path[r["id"]], label_text(r["id"]), r["id"]) for r in rows]
        w = train(arm, make_view(arm, items(train_rows), items(val_rows)))
        images_dir = ENH_ALL
    else:
        raise ValueError(f"unknown arm {arm}")
    arm_info[arm]["weights"] = str(w)
    evals[arm] = evaluate(w, arm, images_dir)[0]
""")

md("""## 8. Compare with the baseline (validation only)
Paired group bootstrap: deployments are resampled and the *same* resample is applied to both models.
If the 95% interval for the difference (diffusion − baseline) is entirely above 0, the arm is better on this
validation set. One seed per model: treat it as a screening result. Before adopting it, confirm under the
pre-registered rule in `docs/EVALUATION.md` (5 folds, at least 2 seeds, no slice regression, FP per negative image
not rising).

Per-condition slices go to `reports/slices_val.csv` / `.json`. **Holdout val has no red-lit frames; red-lit effects
need the 5-fold CV.**""")
code(r"""
for b in [a for a in evals if a != "baseline"]:
    if "baseline" not in evals:
        break
    cmp = E.compare({"holdout": [evals["baseline"]]}, {"holdout": [evals[b]]}, n=2000)
    cmp.update(a="baseline", b=b, split="val", seeds=1, note="single seed screening; confirm with folds/seeds")
    (WORK / "reports" / f"comparison_{b}_vs_baseline_val.json").write_text(json.dumps(cmp, indent=2))
    print(f"\n{b} vs baseline")
    for m in ("ap50_95", "ap50", "recall@0.5fppi", "recall@0.1fppi"):
        c = cmp[m]
        print(f"  {m:15s} baseline {c['a']:.3f} | {b} {c['b']:.3f} | diff {c['diff']:+.3f} "
              f"(95% CI {c['ci_low']:+.3f} to {c['ci_high']:+.3f}) | P({b} better) {c['prob_b_better']:.2f}")
    print(f"  deployments where {b} is better: {cmp['groups_b_better']} / {len(cmp['per_group_ap50_95_diff'])}")

import csv
preds = {a: E.load_predictions(WORK / "predictions" / f"{a}_val.jsonl") for a in evals}
slice_rows = []
for tag in ("all",) + E.TAGS:
    rows = val_rows if tag == "all" else [r for r in val_rows if tag in tags(r["id"])]
    if not rows:
        print(f"slice {tag}: no val frames" + (" -> needs the 5-fold CV (docs/EVALUATION.md)" if tag == "red_lit" else ""))
        continue
    groups = len({r["group"] for r in rows})
    ev = {a: E.Evaluation(rows, preds[a], conditions) for a in evals}
    for a in evals:
        s = ev[a].summary()
        row = dict(arm=a, slice=tag, images=len(rows), groups=groups, gt_boxes=s["gt_boxes"], ap50_95=s["ap50_95"],
                   ap50=s["ap50"], recall_at_0_5fppi=s["recall@0.5fppi"])
        if a != "baseline" and "baseline" in ev and groups >= 2 and s["ap50_95"] is not None:
            c = E.compare({"h": [ev["baseline"]]}, {"h": [ev[a]]}, n=2000)["ap50_95"]
            row.update(ap50_95_diff=c["diff"], ci_low=c["ci_low"], ci_high=c["ci_high"], prob_better=c["prob_b_better"])
        slice_rows.append(row)
(WORK / "reports" / "slices_val.json").write_text(json.dumps(slice_rows, indent=2))
with open(WORK / "reports" / "slices_val.csv", "w", newline="") as f:
    cols = ["arm", "slice", "images", "groups", "gt_boxes", "ap50_95", "ap50", "recall_at_0_5fppi",
            "ap50_95_diff", "ci_low", "ci_high", "prob_better"]
    wr = csv.DictWriter(f, fieldnames=cols); wr.writeheader(); wr.writerows(slice_rows)
fmt = lambda v, f: "-" if v is None else format(v, f)
print(f"\n{'slice':13s} {'arm':9s} {'imgs':>5s} {'grp':>3s} {'AP50-95':>7s} {'AP50':>6s} {'diff':>7s}  95% CI")
for r in slice_rows:
    ci = f"{r['ci_low']:+.3f} to {r['ci_high']:+.3f}" if r.get("ci_low") is not None else ""
    print(f"{r['slice']:13s} {r['arm']:9s} {r['images']:5d} {r['groups']:3d} {fmt(r['ap50_95'], '.3f'):>7s} "
          f"{fmt(r['ap50'], '.3f'):>6s} {fmt(r.get('ap50_95_diff'), '+.3f'):>7s}  {ci}")
""")

md("## 9. Package results\nDownload `lobster_results.zip` from the Output panel and send it to Claude.")
code(r"""
import platform, zipfile
(WORK / "run_info.json").write_text(json.dumps(dict(
    experiment="diffusion_enhancement_v1", smoke_test=SMOKE_TEST, model=MODEL, imgsz=IMGSZ, epochs=EPOCHS,
    patience=PATIENCE, batch=BATCH, seed=SEED, baseline_weights=BASELINE_WEIGHTS, run_arms=RUN_ARMS, arms=arm_info,
    enhancer=dict(repo=DM_REPO, commit=DM_COMMIT, weights_sha256=DM_SHA256, amp=ENHANCE_AMP,
                  splits=ENHANCE_SPLITS, saved_enhanced=SAVE_ENHANCED),
    ultralytics=ultralytics.__version__, torch=torch.__version__, python=platform.python_version(),
    gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
    canonical=summary["version"], canonical_fingerprint=summary["content_fingerprint"]), indent=2, default=str))
shutil.copy2(SCRATCH / "lobster_diffusion_enhance.py", WORK / "lobster_diffusion_enhance.py")
with zipfile.ZipFile(WORK / "lobster_results.zip", "w", zipfile.ZIP_DEFLATED) as z:
    for p in [WORK / "run_info.json", WORK / "lobster_diffusion_enhance.py", ENH_DIR / "manifest.json",
              *WORK.glob("reports/*"), *WORK.glob("predictions/*"), *WORK.glob("runs/*/weights/best.pt"),
              *WORK.glob("runs/*/results.csv"), *WORK.glob("runs/*/args.yaml"), *WORK.glob("runs/*/results.png")]:
        if p.is_file():
            z.write(p, p.relative_to(WORK) if p.is_relative_to(WORK) else Path("diffusion_enhanced") / p.name)
shutil.rmtree(SCRATCH, ignore_errors=True)   # repo, views, run folders, sheets (and enhanced frames if not saved)
leftover = [str(q.relative_to(WORK)) for q in WORK.rglob("*") if q.suffix.lower() in (".png", ".jpg", ".jpeg")
            and q.name != "results.png" and "diffusion_enhanced" not in q.parts]
assert not leftover, f"image files left in the output: {leftover[:5]}"
print("wrote", WORK / "lobster_results.zip", f"{(WORK / 'lobster_results.zip').stat().st_size/1e6:.1f} MB")
""")

nb = nbf.v4.new_notebook(cells=cells, metadata={
    "kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
    "language_info": {"name": "python"},
    "kaggle": {"accelerator": "nvidiaTeslaT4", "isInternetEnabled": True, "isGpuEnabled": True}})
out = Path(__file__).with_name("Lobster_Diffusion_Enhancement_Training.ipynb")
nbf.write(nb, out)
print("cells", len(cells), "->", out)
