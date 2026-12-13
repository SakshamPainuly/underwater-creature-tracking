import random
import unittest
import numpy as np
from underwater_lobster.augmentation import (augment, border_mask, deployment, flip,
                                            photometric, safe_crop, validate_boxes)


class AugmentationTests(unittest.TestCase):
    def setUp(self):
        self.im = np.full((90,160,3), 100, np.uint8)
        self.boxes = np.array([[0,.4,.5,.2,.4]], dtype=float)

    def test_deployment_merges_camera_clips(self):
        a = '06_HERR_10_CW_20200905_GP113167_04951'
        b = '06_HERR_10_CW_20200905_GP123167_00001'
        self.assertEqual(deployment(a), deployment(b))

    def test_flip_exact_position_and_double_identity(self):
        self.im[20,30] = 250
        im, boxes = flip(self.im,self.boxes)
        np.testing.assert_array_equal(im[20,129],self.im[20,30])
        self.assertAlmostEqual(boxes[0,1],.6)
        im, boxes = flip(im,boxes)
        np.testing.assert_array_equal(im,self.im)
        np.testing.assert_allclose(boxes,self.boxes)

    def test_safe_crop_projects_coordinates_and_keeps_objects(self):
        for seed in range(30):
            im,b,p = safe_crop(self.im,self.boxes,random.Random(seed))
            x,y,w,h = p['crop_xywh']
            self.assertEqual(w*90,h*160)
            self.assertGreaterEqual(w/160,.85)
            self.assertAlmostEqual(b[0,1],(.4*160-x)/w)
            self.assertAlmostEqual(b[0,4],.4*90/h)
            validate_boxes(b)
            self.assertEqual(im.shape,self.im.shape)

    def test_edge_boxes_cannot_be_discarded(self):
        boxes = np.array([[0,.05,.05,.1,.1],[0,.95,.95,.1,.1]])
        for seed in range(20):
            _,b,p = safe_crop(self.im,boxes,random.Random(seed))
            self.assertEqual(p['crop_xywh'],[0,0,160,90])
            np.testing.assert_array_equal(b,boxes)

    def test_border_preservation_excludes_isolated_dark_spot(self):
        self.im[:10] = 4
        self.im[40:43,40:43] = 4
        mask = border_mask(self.im)
        self.assertTrue(mask[0,50]); self.assertFalse(mask[41,41])
        for seed in range(10):
            im,p = photometric(self.im,random.Random(seed),colour=True)
            np.testing.assert_array_equal(im[mask],self.im[mask])
            self.assertIn(p['lighting'],['exposure','gamma','contrast'])

    def test_failed_crop_retries_fall_back_to_full_frame(self):
        class MinimumRng:
            def randint(self, low, high): return low
        boxes = np.array([[0,.5,.5,1.,1.]])
        im, b, params = safe_crop(self.im, boxes, MinimumRng())
        self.assertTrue(params['fallback'])
        self.assertEqual(params['attempts'],20)
        np.testing.assert_array_equal(im,self.im)
        np.testing.assert_array_equal(b,boxes)

    def test_invalid_annotation_rejected(self):
        for b in [[[1,.5,.5,.1,.1]],[[0,.95,.5,.2,.1]],[[0,.5,.5,0,.1]],[[0,float('nan'),.5,.1,.1]]]:
            with self.assertRaises(ValueError): validate_boxes(b)

    def test_empty_labels_and_determinism(self):
        for b in [self.boxes,np.empty((0,5))]:
            for recipe in ['original','A','B','C']:
                im,boxes,p = augment(self.im,b,'example',recipe)
                im2,boxes2,p2 = augment(self.im,b,'example',recipe)
                np.testing.assert_array_equal(im,im2)
                np.testing.assert_array_equal(boxes,boxes2)
                self.assertEqual(p,p2)
                self.assertEqual(len(boxes),len(b))


if __name__=='__main__': unittest.main()
