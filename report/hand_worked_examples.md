# Hand-worked checks (CSE281)

The repository keeps the original team NumPy implementations and unit tests.
Run `python -m pytest -q tests` for executable comparisons. Every value below
uses the same formula and border convention as the corresponding implementation.
Use 0/1 notation on paper, but stored segmentation masks are uint8 0/255.

| Operation | Manual check | Expected result / library comparison |
| --- | --- | --- |
| MSE | A=[0,0], B=[10,10]. (100+100)/2 | 100; PSNR=10 log10(65025/100)=28.1308 dB |
| IoU | A=[1,1,0], B=[0,1,1]. Intersection 1, union 3 | 1/3 |
| Count error | prediction 5, reference 3 | 2 |
| Histogram equalization | [1,1,1; 2,2,3]. CDF=3,5,6; minimum=3; N=6 | [0,0,0;170,170,255], cv2.equalizeHist |
| Correlation | 3x3 patch 1..9 with all-ones kernel/9, center sum 45/9 | 5, cv2.filter2D; odd kernel P=1, S=1, output=(3-3+2)/1+1=3 |
| Median | [10,200,30;40,50,60;70,80,255]. Sorted middle | 60, cv2.medianBlur, replicate |
| Alpha trimmed | Drop 10 and 255, remaining sum 530 / 7 | 75.714 -> 76; d=0 equals mean, d=8 equals median |
| Butterworth | 5x5 centered grid, D0=1, order=1. At center D=0 and neighbor D=1 | 1 and 0.5; D=2 gives 0.2 |
| DFT | constant 3x3 image with pixel 10: 9 pixels sum to 90 | DC=90, all other coefficients zero, inverse returns 10 |
| Sobel | [10,20,30;10,20,30;10,20,30] | Gx=80, Gy=0, magnitude=80; cv2.Sobel, reflect-101 |
| Otsu | [50,50,200,200]: w0=w1=.5, difference 150 | between-class variance=.25*22500=5625; threshold 50 (first maximum) |
| Erosion | 5x5 binary with centered 3x3 block of 1s; 3x3 all-ones SE | center survives only; cv2.erode, outside=1 |
| Dilation | 5x5 binary with center 1; same SE | centered 3x3 block; cv2.dilate, outside=0 |
| Small object removal | mask with isolated 1 and separate 2-pixel 4-connected pair, minimum area 2 | singleton removed, pair kept; skimage.remove_small_objects |
| Hole filling | 3x3 all 1 except center 0 | all 1; scipy.ndimage.binary_fill_holes (4-connected background) |
| Measurement | 2x3 mask [1,1,0;0,0,1] with 8-connectivity | one component, 3/6=50%, bbox (0,0,2,3) exclusive |
| RLE | flattened mask [0,0,1,1,1,0] | first 0 and lengths [2,3,1]; decode is exact |

## Borders and value ranges

- Source: uint8 grayscale after RGB conversion and area resize, 0–255.
- Spatial convolution, Sobel, Laplacian, Gaussian and mean: reflect-101 border
  unless restoration mean explicitly uses replication.
- Median and order-statistic restoration: replicate.
- Adaptive threshold: OpenCV's replicate border. Dark raw cracks use inverse
  threshold; black-hat responses use bright threshold.
- DFT: periodic boundary; centered complex spectrum, real inverse with clipping.
  Ringing is measured before clipping. Gaussian spatial/frequency comparisons
  have matching interior transfer functions but differing boundary conditions.
- Binary morphology: neutral constant border; erosion outside=foreground,
  dilation outside=background. Component connectivity is 8 in the final chain;
  holes use 4-connected background. Pixel count is not calibrated physical area.

## Additional point and frequency operations

- Negative transform: 8-bit input [0, 64, 255] maps to [255, 191, 0]
  with s = 255 - r.
- Linear stretching: input [50, 100, 150] using the observed range [50, 150]
  maps to [0, 128, 255] (before rounding, middle = 127.5).
- Ideal low pass with cutoff radius 1: H(0)=1, H(1)=1, H(2)=0.
  Gaussian with radius 1: H(0)=1, H(1)=exp(-1/2)≈0.6065, H(2)≈0.1353.
- Opening (erosion then dilation) removes a singleton when a 3×3 square
  cannot fit inside the component. Closing (dilation then erosion) bridges
  a one-pixel gap between wide foreground components with that SE.
  The precise output depends on the border and connectivity convention.
