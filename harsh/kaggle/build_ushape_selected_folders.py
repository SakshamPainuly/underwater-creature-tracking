"""Create the folder-scoped variant without modifying the earlier notebook."""
from pathlib import Path
import nbformat as nbf

root = Path(__file__).resolve().parent
nb = nbf.read(root / 'Lobster_UShape_Transformer_Enhancement.ipynb', as_version=4)
nb.cells[0].source = '''# Enhance Set 100 and zExtra Photos with U-Shape Transformer

Attach your lobster dataset with its **Set 100** and **zExtra Photos** folders, and the official **generator_795.pth** checkpoint. Enable Internet for repository setup and select a GPU. Run all cells.

This variant processes **all images in those two folders only**, including subfolders. It preserves the source folder layout in the outputs and displays before/after previews. Output PNG filenames retain the original extension before `.png` to avoid collisions. Labels are not copied; the manifest maps each output to its source.

This is the official U-Shape architecture workflow. The HeniathV4 checkpoints from the originally linked Kaggle notebook have not been verified as compatible and must not be substituted. The earlier claim that the two models were the same was incorrect.

The model works at 256×256. A second output copy is resized to the original dimensions; that does not recover lost detail. Check lobster boundaries before using the results for detection.
'''
nb.cells[1].source = '''## Model and evaluation

This notebook uses the [official U-Shape Transformer implementation](https://github.com/LintaoPeng/U-shape_Transformer_for_Underwater_Image_Enhancement) and its `generator_795.pth` weights. It converts RGB images to tensors in [0,1], processes them at 256×256, and selects output index 3. This wrapper clamps output to [0,1]; it does not use the original demo's per-image save normalization, so saved appearance may differ from that demo.

Visual improvement does not establish better lobster detection. Compare held-out detection mAP/recall or segmentation IoU with the same split and evaluation conditions. No clean reference images are assumed, so PSNR/SSIM are not reported.
'''
nb.cells[2].source = nb.cells[2].source.replace("import os, sys, subprocess, json, random, zipfile", "import os, sys, subprocess, json, random, zipfile\nfrom datetime import datetime")
nb.cells[2].source = nb.cells[2].source.replace("Path('/kaggle/working/ushape_lobster_outputs')", "Path('/kaggle/working') / ('ushape_selected_' + datetime.now().strftime('%Y%m%d_%H%M%S'))")
nb.cells[2].source = nb.cells[2].source.replace('MAX_IMAGES = 20                 # change to 100 after the small preview looks good', 'MAX_IMAGES = None  # all images in the two selected folders')
s = nb.cells[3].source
start = s.index('if checkpoint is None:')
end = s.index('repo_from_input = None')
s = s[:start] + "if checkpoint is None:\n    raise FileNotFoundError('Attach the official generator_795.pth checkpoint as a Kaggle input, then rerun. Other model checkpoints are not selected automatically.')\n" + s[end:]
nb.cells[3].source = s
selection = '''IMAGE_EXTS = {'.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff', '.webp'}
def folder_key(name):
    return ''.join(c for c in name.lower() if c.isalnum())

wanted = {'set100', 'zextraphotos', 'zextra'}
selected_roots = sorted(p for p in INPUT_ROOT.rglob('*')
                        if p.is_dir() and folder_key(p.name) in wanted)
if not selected_roots:
    raise FileNotFoundError('Attach your dataset with Set 100 and zExtra Photos folders intact. Neither folder was found.')
found = {folder_key(p.name) for p in selected_roots}
if 'set100' not in found or not (found & {'zextra', 'zextraphotos'}):
    raise FileNotFoundError('Both Set 100 and zExtra Photos must be attached. Found: ' + str(selected_roots))
all_images = sorted({p for folder in selected_roots for p in folder.rglob('*')
                     if p.is_file() and p.suffix.lower() in IMAGE_EXTS})
if not all_images:
    raise FileNotFoundError('The selected folders contain no supported images.')
sample = all_images if MAX_IMAGES is None else random.Random(RANDOM_SEED).sample(all_images, min(MAX_IMAGES, len(all_images)))
for folder in selected_roots:
    print(folder, ':', sum(p.is_file() and p.suffix.lower() in IMAGE_EXTS for p in folder.rglob('*')), 'images')
print('Images to enhance:', len(sample))
'''
s = nb.cells[5].source
s = selection + s[s.index('\ndef read_rgb'):]
s = s.replace("out_name = path.stem + '.png'", "out_name = path.relative_to(INPUT_ROOT)\n        out_name = out_name.with_name(out_name.name + '.png')\n        (MODEL_NATIVE_DIR / out_name).parent.mkdir(parents=True, exist_ok=True)\n        (RESTORED_DIR / out_name).parent.mkdir(parents=True, exist_ok=True)")
s = s.replace('for path in sample:', 'for image_index, path in enumerate(sample, 1):')
s = s.replace("with open(WORK_ROOT / 'manifest.json', 'w') as f:", "        if image_index % 10 == 0 or image_index == len(sample):\n            print(f'Enhanced {image_index}/{len(sample)}')\nwith open(WORK_ROOT / 'manifest.json', 'w') as f:")
nb.cells[5].source = s
nb.cells[7].source = nb.cells[7].source.replace("Path('/kaggle/working/ushape_lobster_outputs.zip')", "WORK_ROOT.with_suffix('.zip')")
for cell in nb.cells:
    if cell.cell_type == 'code':
        cell.outputs = []
        cell.execution_count = None
        compile(cell.source, '<notebook-cell>', 'exec')
nbf.validate(nb)
out = root / 'Lobster_UShape_Set100_zExtra.ipynb'
nbf.write(nb, out)
# Exercise actual selection code against the local dataset, without loading a model.
namespace = {'INPUT_ROOT': root.parent / 'AI Lobster Training Dataset', 'MAX_IMAGES': None}
exec(selection, namespace)
assert len(namespace['sample']) == 541
outputs = [str(p.relative_to(namespace['INPUT_ROOT'])) + '.png' for p in namespace['sample']]
assert len(outputs) == len(set(outputs))
print('Validated folder selection, unique output paths, and notebook syntax:', out)
