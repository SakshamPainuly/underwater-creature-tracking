"""Build Tritonia_OneDrive_to_Kaggle.ipynb: copy the labelled videos (or TIF days) from OneDrive into
private Kaggle datasets, from inside a Kaggle notebook (nothing passes through your laptop).

    python tritonia/build_transfer_notebook.py

What the notebook does:
  1. reads two Kaggle Secrets you create: RCLONE_CONFIG (your rclone OneDrive sign-in) and
     KAGGLE_KEY (+ KAGGLE_USERNAME) for creating datasets
  2. lists the OneDrive folder and keeps only labelled files (a .mp4/.tif with its .mdf, plus its _PT.csv)
  3. splits them into batches that fit the notebook's disk
  4. per batch: rclone copy -> check sizes -> kaggle datasets create (private) -> delete local copy
Re-running skips batches whose dataset already exists, so it continues after a 12 h stop.
DRY_RUN = True (the default) only lists and plans: run that first.
"""
from __future__ import annotations

import json
from pathlib import Path

from build_notebook import code, md

HERE = Path(__file__).resolve().parent
OUT = HERE / "Tritonia_OneDrive_to_Kaggle.ipynb"

INTRO = """
# OneDrive → Kaggle dataset (sea-slug videos)

Copies the **labelled videos** (each `.mp4` with its `.mp4.mdf` track file and `_PT.csv`; TIF stacks work too)
from your StFX OneDrive into **private** Kaggle datasets named `<DATASET_PREFIX>-part01`, `-part02`, … — straight
from Kaggle, nothing on your laptop. For the professor's folder that is 64 videos, about 124 GB.
The training notebook (`Tritonia_Slug_Tracking_v2.ipynb`) uses all attached parts together.

### One-time setup (you do this: it signs in to your accounts)
1. **rclone sign-in (laptop, ~1 MB tool):** install rclone, run `rclone config` → `n` (new remote) → name `onedrive`
   → storage `onedrive` → leave client id/secret empty → region `global` → advanced `n` → auto config `y`
   → sign in with your StFX account in the browser → choose **OneDrive (business)** → pick your drive → `y`.
   If the browser says *admin approval required*, StFX blocks this: use the lab-PC route instead (see README).
2. Run `rclone config file` to see where the config is; open it and copy **everything** in it.
3. In this notebook: **Add-ons → Secrets → Add secret**:
   - `RCLONE_CONFIG` = the text you copied
   - `KAGGLE_USERNAME` = your Kaggle username
   - `KAGGLE_KEY` = the `key` from kaggle.com → Settings → API → *Create New Token* (in the downloaded kaggle.json)
   and tick all three for this notebook. Never paste them into a cell.
4. Right panel: **Internet ON**. Accelerator **None** (CPU is enough; saves GPU quota).

### Run
1. Set `ONEDRIVE_FOLDER` below, keep `DRY_RUN = True`, **Run All**: check the list and the batch plan.
2. Set `DRY_RUN = False`, **Save Version → Save & Run All** (runs in the background, up to 12 h).
3. If it stopped before the last batch, run it again: finished parts are skipped.
4. When done, revoke the rclone sign-in if you like (Microsoft account → My Apps), and delete the secrets.
"""

SETTINGS = '''
# ======================= SETTINGS =======================
ONEDRIVE_FOLDER = "onedrive:Full Sea Slugs data 150 GB"   # remote:path in YOUR OneDrive ("My files")
DATASET_PREFIX = "sea-slugs"            # datasets become sea-slugs-part01, -part02, ...
BATCH_GB = 15                           # max size of one part (also limited by free disk, checked below)
ONLY_LABELLED = True                    # skip videos/TIFs without a matching .mdf
DRY_RUN = True                          # True = list + plan only. Set False to copy and upload.
RCLONE_VERSION = "v1.76.0"              # pinned rclone release (same as on your Mac), downloaded from downloads.rclone.org
'''

SETUP = '''
# ---- Secrets, rclone, kaggle CLI, disk ----
import json, os, shutil, stat, subprocess, sys, time, zipfile, urllib.request
from pathlib import Path

def secret(name):
    """Kaggle Secret (or an environment variable when testing outside Kaggle)."""
    try:
        from kaggle_secrets import UserSecretsClient
        return UserSecretsClient().get_secret(name)
    except Exception:
        v = os.environ.get(name)
        if not v:
            raise RuntimeError(f"Secret {name} missing: Add-ons -> Secrets -> add {name} and tick it for this notebook.")
        return v

TMP = Path(os.environ.get("TRANSFER_TMP", "/tmp/onedrive_transfer"))
OUTDIR = Path(os.environ.get("TRANSFER_OUT", "/kaggle/working"))
TMP.mkdir(parents=True, exist_ok=True)
OUTDIR.mkdir(parents=True, exist_ok=True)

# rclone config from the secret, readable only by us
conf = TMP / "rclone.conf"
conf.write_text(secret("RCLONE_CONFIG"))
conf.chmod(stat.S_IRUSR | stat.S_IWUSR)
os.environ["RCLONE_CONFIG"] = str(conf)

RCLONE = shutil.which("rclone")
if RCLONE is None:
    url = f"https://downloads.rclone.org/{RCLONE_VERSION}/rclone-{RCLONE_VERSION}-linux-amd64.zip"
    print("Downloading rclone", RCLONE_VERSION)
    zpath = TMP / "rclone.zip"
    urllib.request.urlretrieve(url, zpath)
    with zipfile.ZipFile(zpath) as z:
        member = next(n for n in z.namelist() if n.endswith("/rclone"))
        target = TMP / "rclone"
        target.write_bytes(z.read(member))
    target.chmod(0o755)
    RCLONE = str(target)

os.environ["KAGGLE_USERNAME"] = secret("KAGGLE_USERNAME")
os.environ["KAGGLE_KEY"] = secret("KAGGLE_KEY")
KAGGLE_USER = os.environ["KAGGLE_USERNAME"]
KAGGLE = shutil.which("kaggle") or [sys.executable, "-m", "kaggle"]
KAGGLE = KAGGLE if isinstance(KAGGLE, list) else [KAGGLE]

def run(cmd, check=True, quiet=False):
    r = subprocess.run(cmd, capture_output=True, text=True)
    if check and r.returncode != 0:
        raise RuntimeError(f"{' '.join(map(str, cmd[:3]))} ... failed:\\n{r.stderr[-2000:]}")
    if not quiet and r.stdout.strip():
        print(r.stdout.strip()[-1500:])
    return r

print(run([RCLONE, "version"], quiet=True).stdout.splitlines()[0])
free_gb = shutil.disk_usage(TMP).free / 1e9
print(f"Free disk for transfers: {free_gb:.0f} GB")
BATCH_LIMIT_GB = min(BATCH_GB, free_gb * 0.8)
print(f"Batch size used: {BATCH_LIMIT_GB:.1f} GB")
'''

LIST = '''
# ---- List OneDrive, pair each .tif with its .mdf ----
r = run([RCLONE, "lsjson", "-R", "--files-only", "--no-mimetype", ONEDRIVE_FOLDER], quiet=True)
entries = json.loads(r.stdout or "[]")

MEDIA = (".tif", ".tiff", ".mp4", ".avi", ".mov", ".mkv")
def key(name):
    n = name[:-4] if name.lower().endswith(".mdf") else name
    if n.endswith("_PT.csv"):
        return n[:-7]
    for ext in sorted(MEDIA, key=len, reverse=True):
        if n.lower().endswith(ext):
            return n[: -len(ext)]
    return n

tifs, mdfs, csvs, dups = {}, {}, {}, []   # tifs = media files (videos or TIF stacks)
for e in entries:
    name = e["Name"]
    if name.startswith("._"):
        continue
    low = name.lower()
    table = (tifs if low.endswith(MEDIA) else mdfs if low.endswith(".mdf") else
             csvs if name.endswith("_PT.csv") else None)
    if table is None:
        continue
    k = key(name)
    if k in table:
        dups.append(e["Path"])
    else:
        table[k] = e

pairs = sorted(k for k in tifs if k in mdfs)
unlabelled = sorted(k for k in tifs if k not in mdfs)
orphans = sorted(k for k in mdfs if k not in tifs)
size_of = lambda k: tifs[k]["Size"] + mdfs.get(k, {"Size": 0})["Size"] + csvs.get(k, {"Size": 0})["Size"]
gb = lambda ks: sum(size_of(k) for k in ks) / 1e9
print(f"Files listed: {len(entries)}")
print(f"Labelled (video/TIF + .mdf): {len(pairs)}  = {gb(pairs):.1f} GB   (with _PT.csv: {sum(k in csvs for k in pairs)})")
print(f"Without .mdf (skipped): {len(unlabelled)} = {gb(unlabelled):.1f} GB")
print(f".mdf without video/TIF: {len(orphans)} {orphans[:5]}")
if dups:
    print(f"WARNING: {len(dups)} duplicate names skipped, e.g. {dups[:3]}")
if not pairs:
    raise RuntimeError(f"No labelled files found under {ONEDRIVE_FOLDER}. Check the path: run "
                       f"`rclone lsf {ONEDRIVE_FOLDER}` on your laptop.")
days = pairs if ONLY_LABELLED else sorted(tifs)
'''

PLAN = '''
# ---- Plan batches (each becomes one private dataset) ----
batches, cur, cur_gb = [], [], 0.0
for k in days:
    size = size_of(k) / 1e9
    if size > BATCH_LIMIT_GB:
        raise RuntimeError(f"{k} is {size:.1f} GB, larger than one batch ({BATCH_LIMIT_GB:.1f} GB).")
    if cur and cur_gb + size > BATCH_LIMIT_GB:
        batches.append(cur)
        cur, cur_gb = [], 0.0
    cur.append(k)
    cur_gb += size
if cur:
    batches.append(cur)

def slug(i):
    return f"{DATASET_PREFIX}-part{i + 1:02d}"

plan = [{"dataset": f"{KAGGLE_USER}/{slug(i)}", "days": b, "gb": round(gb(b), 2)} for i, b in enumerate(batches)]
for p in plan:
    print(f"{p['dataset']}: {len(p['days'])} files, {p['gb']} GB")
(OUTDIR / "transfer_plan.json").write_text(json.dumps(plan, indent=2))
print(f"\\n{len(plan)} part(s). Plan saved to {OUTDIR / 'transfer_plan.json'}")
'''

TRANSFER = '''
# ---- Copy + upload, one part at a time (skips parts that already exist) ----
def dataset_exists(ref):
    return run(KAGGLE + ["datasets", "status", ref], check=False, quiet=True).returncode == 0

manifest_path = OUTDIR / "transfer_manifest.json"
manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
if DRY_RUN:
    print("DRY_RUN is True: nothing copied or uploaded. Check the plan above, then set DRY_RUN = False.")
else:
    for p in plan:
        ref, name = p["dataset"], p["dataset"].split("/", 1)[1]
        if dataset_exists(ref):
            print(f"{ref}: already exists, skipping.")
            manifest.setdefault(ref, {"days": p["days"], "status": "existed"})
            continue
        t0 = time.time()
        bdir = TMP / name
        shutil.rmtree(bdir, ignore_errors=True)
        bdir.mkdir(parents=True)
        files = ([tifs[k]["Path"] for k in p["days"]] + [mdfs[k]["Path"] for k in p["days"] if k in mdfs]
                 + [csvs[k]["Path"] for k in p["days"] if k in csvs])
        flist = TMP / f"{name}.txt"
        flist.write_text("\\n".join(files) + "\\n")
        print(f"{ref}: copying {len(files)} files ({p['gb']} GB) from OneDrive ...")
        run([RCLONE, "copy", ONEDRIVE_FOLDER, str(bdir), "--files-from-raw", str(flist), "--transfers", "4",
             "--checkers", "8", "--retries", "5", "--low-level-retries", "20"], quiet=True)
        # flatten (Kaggle would zip sub-folders) and check every size against OneDrive's listing
        want = {e["Name"]: e["Size"] for e in entries if e["Path"] in set(files)}
        for f in [f for f in bdir.rglob("*") if f.is_file() and f.parent != bdir]:
            f.rename(bdir / f.name)
        got = {f.name: f.stat().st_size for f in bdir.iterdir() if f.is_file()}
        bad = {n: (s, got.get(n)) for n, s in want.items() if got.get(n) != s}
        if bad:
            raise RuntimeError(f"{ref}: size mismatch after copy (expected, got): {list(bad.items())[:5]}")
        for d in [d for d in bdir.iterdir() if d.is_dir()]:
            shutil.rmtree(d)
        (bdir / "dataset-metadata.json").write_text(json.dumps({
            "title": f"{DATASET_PREFIX} part {p['dataset'][-2:]}"[:50], "id": ref,
            "licenses": [{"name": "unknown"}], "isPrivate": True,
            "description": f"Sea-slug tracking data: labelled videos/TIFs with MTrackJ .mdf (+ _PT.csv). Files: {', '.join(p['days'])}",
        }, indent=2))
        print(f"{ref}: uploading to Kaggle (private) ...")
        run(KAGGLE + ["datasets", "create", "-p", str(bdir), "-r", "skip", "-q"])
        shutil.rmtree(bdir)
        manifest[ref] = {"days": p["days"], "gb": p["gb"], "status": "uploaded",
                         "minutes": round((time.time() - t0) / 60, 1)}
        manifest_path.write_text(json.dumps(manifest, indent=2))
        print(f"{ref}: done in {manifest[ref]['minutes']} min")
    manifest_path.write_text(json.dumps(manifest, indent=2))
'''

DONE = '''
# ---- Summary ----
left = [p["dataset"] for p in plan if p["dataset"] not in manifest]
if DRY_RUN:
    print("Dry run finished.")
elif left:
    print(f"NOT FINISHED: {len(left)} part(s) left: {left}. Run again (finished parts are skipped).")
else:
    print("ALL PARTS UPLOADED. Kaggle may take a few minutes to process each one.")
    print("In Tritonia_Slug_Tracking_v2: Add Input -> Datasets -> Your Datasets -> attach every part:")
    for p in plan:
        print("   ", p["dataset"])
shutil.rmtree(TMP, ignore_errors=True)  # also removes the rclone config copy
'''


def build():
    cells = [md(INTRO), code(SETTINGS), code(SETUP),
             md("### List what's in OneDrive"), code(LIST),
             md("### Plan the parts"), code(PLAN),
             md("### Copy and upload"), code(TRANSFER),
             md("### Summary"), code(DONE)]
    nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                       "language_info": {"name": "python"}},
          "nbformat": 4, "nbformat_minor": 5}
    for i, c in enumerate(nb["cells"]):
        c["id"] = f"cell-{i:02d}"
    OUT.write_text(json.dumps(nb, indent=1) + "\n")
    print(f"Wrote {OUT} ({len(cells)} cells)")


if __name__ == "__main__":
    build()
