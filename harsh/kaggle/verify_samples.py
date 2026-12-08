"""Exercise the Kaggle helpers on the available local source images."""
from pathlib import Path
import tempfile
import json
import cv2
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from prepare_dataset import discover, assign_splits, preview_stages, prepare
from unittest.mock import patch

root = Path(__file__).resolve().parents[1]
output = root / 'artifacts' / 'kaggle_preprocessing_check'
output.mkdir(parents=True, exist_ok=True)
source = Path(tempfile.mkdtemp(prefix='input-', dir=output))
data = root/'AI Lobster Training Dataset'/'Image Data'
for folder in (data/'Set 100', data/'Set 2000'/'batch_2 (2k - imgOnly)', data/'Set 2000'/'batch_2_2k_labels'):
    for file in folder.iterdir():
        if file.suffix in ('.png', '.txt'):
            (source/file.name).symlink_to(file.resolve())
rows = discover(source)
assign_splits(rows)
print('Verified all image/label filenames and labels:',len(rows), flush=True)
print('Deployments:',len({r['deployment'] for r in rows}), flush=True)
chosen = []
for split in ('train','val','test'):
    for background in (True,False):
        chosen.append(next(r for r in rows if r['split']==split and r['background']==background))
# Exercise the complete write pipeline on a bounded real-image sample.
with patch('prepare_dataset.discover', return_value=chosen):
    work, processed, summary = prepare(source, output)
for row in processed:
    raw=cv2.imread(row['source']); out=cv2.imread(row['processed'])
    assert raw.shape==out.shape
    label=work/'dataset/labels'/row['split']/(row['image_id']+'.txt')
    assert label.read_text()==row['label_text']
figures=preview_stages(processed, count=3)
for i,figure in enumerate(figures):
    figure.savefig(output/f'stages-{i}.jpg', dpi=75)
    plt.close(figure)
(output/'verification.json').write_text(json.dumps(summary,indent=2))
print('Verified processed files, unchanged labels, and stage previews:',output, flush=True)
