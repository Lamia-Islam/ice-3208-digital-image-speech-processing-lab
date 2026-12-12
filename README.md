# ICE-3208: Digital Image and Speech Processing Sessional

Lab programs built from the course syllabus: image enhancement, noise removal, edge detection, segmentation, frequency-domain filtering and DCT compression; and speech analysis with pitch, formants, MFCC and short-time features.

These are written from the syllabus topics. They are not my original lab questions, which I no longer have.

## Contents

| File | Topics |
|---|---|
| `python/image_processing.py` | Histogram equalisation; mean, Gaussian and median filters scored by PSNR on Gaussian and salt-and-pepper noise; Sobel, Laplacian of Gaussian, Canny; Otsu thresholding, morphology, labelling; ideal low-pass and high-pass in the Fourier domain; 8x8 DCT compression |
| `python/speech_processing.py` | Pitch by autocorrelation; formants by LPC; spectrogram; MFCC written from scratch; short-time energy and zero-crossing rate |
| `results/` | Text output and the figures `image_processing.png`, `speech_processing.png` |

## Run

```bash
pip install numpy scipy matplotlib scikit-image
python python/image_processing.py
python python/speech_processing.py
```

## Notes and limitations

- Images are the standard test images that ship with scikit-image (`camera`, `coins`).
- The speech is synthetic, made from a 120 Hz pulse train through three resonators near 730, 1090 and 2440 Hz. LPC recovers 725, 1090 and 2437 Hz, and pitch comes out at 121 Hz. Real recorded speech would be harder.
- Coin segmentation finds 25 objects for 24 coins because one coin is split in two. Median filtering wins on salt-and-pepper noise (30.0 dB), while Gaussian smoothing wins on Gaussian noise (27.2 dB).
- The DCT experiment keeps coefficients but does not do real quantisation or entropy coding, so the percentages are not file sizes.
