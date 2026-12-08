import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from zipfile import ZipFile
import cv2
import numpy as np
from underwater_lobster.augmentation import digest, export, verify
from underwater_lobster.compare_augmentation import configuration


class ExportTests(unittest.TestCase):
    def test_portable_zip_coverage_and_equal_training_budgets(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            (root/'README.md').write_text('fixture')
            (root/'compare_training.py').write_text('# fixture')
            rows=[]
            for i, split in enumerate(['train','val','test']):
                im=np.full((90,160,3),50+i*25,np.uint8)
                image=root/f'{i}.png'; cv2.imwrite(str(image),im)
                label=root/f'{i}.txt'; label.write_text('0 0.5 0.5 0.2 0.2\n' if i!=1 else '')
                rows.append(dict(id=str(i),group=str(i),split=split,image=str(image),label=str(label),
                    boxes=[[0,.5,.5,.2,.2]] if i!=1 else [],height=90,width=160,source_sha256=digest(image.read_bytes())))
            with contextlib.redirect_stdout(io.StringIO()):
                export(rows,{},root)
                verify(root)
            report=json.loads((root/'verification.json').read_text())
            self.assertEqual(report['image_label_pairs'],6)
            self.assertEqual(report['split_outputs'],dict(train=4,val=1,test=1))
            with ZipFile(root/'lobster_raw_augmented.zip') as z:
                for split in ['train','val','test']:
                    names=z.read(f'{split}_originals.txt').decode().splitlines()
                    self.assertEqual(len(names),1)
                    self.assertIn(names[0][2:],z.namelist())
                self.assertEqual(z.read('labels/val/1__original.txt'),b'')
            baseline,steps=configuration(root,'baseline',10,42,'cpu')
            augmented,other_steps=configuration(root,'augmented',10,42,'cpu')
            self.assertEqual(steps,other_steps)
            self.assertEqual(baseline['epochs'],augmented['epochs']*4)
            self.assertEqual(baseline['augmentations'],[])
            with self.assertRaises(FileExistsError): export(rows,{},root)


if __name__=='__main__': unittest.main()
