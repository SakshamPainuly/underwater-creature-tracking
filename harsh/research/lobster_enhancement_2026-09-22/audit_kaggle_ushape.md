# Audit: `ohmahler91/underwater-image-enhancement`

The linked Kaggle notebook runs the official **U-Shape Transformer for Underwater Image Enhancement**. Its inference path resizes each image to 256×256, converts BGR to RGB, scales pixels to `[0,1]`, runs the pretrained `Generator`, selects the fourth output, and saves it. The model combines channel-wise multi-scale feature fusion with spatial-wise global feature modeling and was trained on paired underwater data with RGB/LAB/LCH losses.

It is a reasonable candidate for reducing color cast, haze, and low contrast before lobster detection, but it was not trained for lobster morphology. The fixed resize can change aspect ratio and erase small antenna or leg details. The new notebook saves both the model-native 256×256 image and a copy resized to the original canvas.

Without a clean reference image, PSNR/SSIM are unavailable. UCIQE/UIQM can be diagnostics, but they should not decide the winner. The meaningful test is downstream: keep the detector and split fixed, then compare validation mAP, recall, and false positives for raw versus enhanced images.

The checkpoint is required, and GPU is recommended. The notebook searches for `generator_795.pth`, clones the official implementation only when needed, and stops clearly if the checkpoint is missing. References: [official implementation](https://github.com/LintaoPeng/U-shape_Transformer_for_Underwater_Image_Enhancement), [paper](https://arxiv.org/abs/2111.11843), [linked Kaggle notebook](https://www.kaggle.com/code/ohmahler91/underwater-image-enhancement).
