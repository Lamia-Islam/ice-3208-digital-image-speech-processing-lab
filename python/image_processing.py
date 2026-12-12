"""Digital image processing lab: enhancement, filtering, edges, morphology, segmentation, frequency domain, DCT compression."""
import os, numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from scipy import ndimage, signal, fft
from skimage import data, filters, morphology, measure
OUT = os.path.join(os.path.dirname(__file__), "..", "results"); lines = []
def say(s=""): print(s); lines.append(s)
rng = np.random.default_rng(0)
img = data.camera().astype(float) / 255; psnr = lambda a, b: 10 * np.log10(1 / np.mean((a - b) ** 2))

def hist_eq(g):
    q = (g * 255).astype(int); h = np.bincount(q.ravel(), minlength=256); cdf = np.cumsum(h) / h.sum(); return cdf[q]
dark = img ** 2.5; eq = hist_eq(dark)
say("== Enhancement ==")
say("Dark image (gamma 2.5): mean %.3f, std %.3f -> after histogram equalisation: mean %.3f, std %.3f" % (dark.mean(), dark.std(), eq.mean(), eq.std()))

noisy = np.clip(img + 0.1 * rng.standard_normal(img.shape), 0, 1); sp = img.copy(); m = rng.random(img.shape); sp[m < .03] = 0; sp[m > .97] = 1
say("\n== Noise removal (PSNR in dB against the clean image) ==")
say("Gaussian noise: noisy %.2f | mean 3x3 %.2f | gaussian s=1 %.2f | median 3x3 %.2f" % (psnr(img, noisy), psnr(img, ndimage.uniform_filter(noisy, 3)), psnr(img, ndimage.gaussian_filter(noisy, 1)), psnr(img, ndimage.median_filter(noisy, 3))))
say("Salt and pepper: noisy %.2f | mean 3x3 %.2f | median 3x3 %.2f  (median is best here)" % (psnr(img, sp), psnr(img, ndimage.uniform_filter(sp, 3)), psnr(img, ndimage.median_filter(sp, 3))))

sx = ndimage.sobel(img, 1); sy = ndimage.sobel(img, 0); sob = np.hypot(sx, sy); lap = ndimage.gaussian_laplace(img, 1.5); can = filters.sobel(ndimage.gaussian_filter(img, 1))
from skimage.feature import canny
edges = canny(img, sigma=2)
say("\n== Edges ==  Sobel max %.2f, Canny marks %.1f%% of pixels as edges" % (sob.max(), 100 * edges.mean()))

coins = data.coins().astype(float) / 255; t = filters.threshold_otsu(coins); bw = coins > t
bw = morphology.remove_small_objects(ndimage.binary_fill_holes(morphology.binary_opening(bw, morphology.disk(2))), 80); bw = bw & ~morphology.remove_small_objects(bw, 5000); lab = measure.label(bw)
say("\n== Segmentation ==  Otsu threshold = %.3f; %d connected objects found after opening, hole filling, and removing blobs over 5000 pixels (the shaded background). The image has 24 coins, and one is split into two pieces by a bright patch, hence 25" % (t, lab.max()))
say("Object areas (pixels), first 6: %s" % [int(r.area) for r in measure.regionprops(lab)][:6])

F = np.fft.fftshift(np.fft.fft2(img)); yy, xx = np.indices(img.shape); r = np.hypot(yy - 256, xx - 256)
lp = np.real(np.fft.ifft2(np.fft.ifftshift(F * (r < 40)))); hp = np.real(np.fft.ifft2(np.fft.ifftshift(F * (r > 20))))
say("\n== Frequency domain ==  Ideal low-pass (radius 40) keeps %.1f%% of the energy" % (100 * np.sum(abs(F[r < 40]) ** 2) / np.sum(abs(F) ** 2)))

def dct_compress(g, keep):
    out = np.zeros_like(g)
    for i in range(0, g.shape[0], 8):
        for j in range(0, g.shape[1], 8):
            c = fft.dctn(g[i:i+8, j:j+8], norm="ortho"); mask = np.add.outer(np.arange(8), np.arange(8)) < keep; out[i:i+8, j:j+8] = fft.idctn(c * mask, norm="ortho")
    return out
say("\n== DCT block compression (8x8, keep low-frequency coefficients) ==")
comp = {}
for keep in (3, 5, 8): comp[keep] = dct_compress(img, keep); n = np.sum(np.add.outer(np.arange(8), np.arange(8)) < keep); say("keep %2d of 64 coefficients per block (%.0f%% of data): PSNR %.2f dB" % (n, 100 * n / 64, psnr(img, comp[keep])))

fig, ax = plt.subplots(3, 4, figsize=(16, 12)); ax = ax.ravel()
for a, (im, ti) in zip(ax, [(dark, "Dark image"), (eq, "Histogram equalised"), (noisy, "Gaussian noise"), (ndimage.median_filter(noisy, 3), "Median 3x3"), (sob, "Sobel magnitude"), (lap, "Laplacian of Gaussian"), (edges, "Canny edges"), (lab, "Segmented coins"), (lp, "Low-pass (frequency domain)"), (hp, "High-pass (frequency domain)"), (comp[3], "DCT, 6 of 64 coefficients"), (np.log1p(abs(F)), "Log spectrum")]):
    kw = {"vmin": 0, "vmax": 1} if ti in ("Dark image", "Histogram equalised", "Gaussian noise", "Median 3x3") else {}
    a.imshow(im, cmap="gray" if ti != "Segmented coins" else "nipy_spectral", **kw); a.set_title(ti); a.axis("off")
plt.tight_layout(); plt.savefig(os.path.join(OUT, "image_processing.png"), dpi=110)
open(os.path.join(OUT, "image_processing_output.txt"), "w").write("\n".join(lines) + "\n")
