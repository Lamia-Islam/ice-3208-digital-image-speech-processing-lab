"""Speech processing lab on a synthetic vowel-like signal: pitch, formants by LPC, spectrogram, MFCC, short-time energy."""
import os, numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from scipy import signal, fft
OUT = os.path.join(os.path.dirname(__file__), "..", "results"); lines = []
def say(s=""): print(s); lines.append(s)
fs = 8000; dur = 0.6; t = np.arange(0, dur, 1 / fs); f0 = 120
# source: glottal pulse train; filter: three formant resonators (about the vowel /a/)
src = np.zeros(len(t)); src[::fs // f0] = 1; x = src
for F, bw in [(730, 90), (1090, 110), (2440, 160)]:
    r = np.exp(-np.pi * bw / fs); th = 2 * np.pi * F / fs; x = signal.lfilter([1], [1, -2 * r * np.cos(th), r * r], x)
x = x / abs(x).max(); x += 0.01 * np.random.default_rng(1).standard_normal(len(x))

def autocorr_pitch(seg, fs, lo=60, hi=400):
    r = np.correlate(seg, seg, "full")[len(seg) - 1:]; a, b = int(fs / hi), int(fs / lo); return fs / (a + np.argmax(r[a:b]))
seg = x[2000:2000 + 512]; say("== Pitch ==  autocorrelation estimate %.1f Hz (true %d Hz)" % (autocorr_pitch(seg, fs), f0))

def lpc(seg, p):
    seg = seg * np.hamming(len(seg)); r = np.correlate(seg, seg, "full")[len(seg) - 1:len(seg) + p]
    R = np.array([[r[abs(i - j)] for j in range(p)] for i in range(p)]); a = np.linalg.solve(R, r[1:p + 1]); return np.concatenate([[1], -a])
a = lpc(seg, 8); roots = [z for z in np.roots(a) if z.imag > 0]; fr = sorted(np.angle(roots) * fs / (2 * np.pi))
say("\n== Formants by 8th-order LPC ==  estimated %s Hz (resonators were set at 730, 1090, 2440 Hz)" % np.round(fr[:4]))

def mfcc(x, fs, nfilt=26, ncep=13, frame=256, hop=128):
    fr = np.array([x[i:i + frame] * np.hamming(frame) for i in range(0, len(x) - frame, hop)]); P = abs(np.fft.rfft(fr, 512)) ** 2 / 512
    mel = lambda f: 2595 * np.log10(1 + f / 700); inv = lambda m: 700 * (10 ** (m / 2595) - 1)
    pts = inv(np.linspace(mel(0), mel(fs / 2), nfilt + 2)); bins = np.floor((512 + 1) * pts / fs).astype(int); fb = np.zeros((nfilt, 257))
    for m in range(1, nfilt + 1):
        for k in range(bins[m - 1], bins[m]): fb[m - 1, k] = (k - bins[m - 1]) / (bins[m] - bins[m - 1])
        for k in range(bins[m], bins[m + 1]): fb[m - 1, k] = (bins[m + 1] - k) / (bins[m + 1] - bins[m])
    return fft.dct(np.log(P @ fb.T + 1e-10), norm="ortho")[:, :ncep]
C = mfcc(x, fs); say("\n== MFCC ==  %d frames x %d coefficients; mean of coefficients 1 to 4: %s" % (C.shape[0], C.shape[1], np.round(C.mean(0)[:4], 2)))
frame, hop = 256, 128; E = np.array([np.sum(x[i:i + frame] ** 2) for i in range(0, len(x) - frame, hop)]); zc = np.array([np.mean(np.abs(np.diff(np.sign(x[i:i + frame])))) / 2 for i in range(0, len(x) - frame, hop)])
say("Short-time energy mean %.2f, zero-crossing rate mean %.3f" % (E.mean(), zc.mean()))
fig, ax = plt.subplots(2, 3, figsize=(15, 7)); ax = ax.ravel()
ax[0].plot(t[:800], x[:800], "k"); ax[0].set_title("Synthetic vowel, first 0.1 s"); ax[0].set_xlabel("s")
w, H = signal.freqz([1], a, 1024, fs=fs); ax[1].plot(*signal.welch(x, fs, nperseg=512), "C7", label="spectrum (Welch)"); ax[1].set_yscale("log"); ax2 = ax[1].twinx(); ax2.plot(w, 20 * np.log10(abs(H)), "k", label="LPC envelope"); ax[1].set_title("Spectrum and LPC envelope"); ax[1].set_xlabel("Hz")
f_, tt, S = signal.spectrogram(x, fs, nperseg=256, noverlap=192); ax[2].pcolormesh(tt, f_, 10 * np.log10(S + 1e-12), cmap="gray_r", shading="auto"); ax[2].set_title("Spectrogram")
ax[3].imshow(C.T, aspect="auto", origin="lower", cmap="gray_r"); ax[3].set_title("MFCC"); ax[3].set_xlabel("frame")
ax[4].plot(E / E.max(), "k", label="energy"); ax[4].plot(zc / zc.max(), "C7", label="zero-crossing rate"); ax[4].legend(); ax[4].set_title("Short-time features")
r = np.correlate(seg, seg, "full")[len(seg) - 1:]; ax[5].plot(r[:200] / r[0], "k"); ax[5].set_title("Autocorrelation (pitch peak)"); ax[5].set_xlabel("lag (samples)")
plt.tight_layout(); plt.savefig(os.path.join(OUT, "speech_processing.png"), dpi=120)
open(os.path.join(OUT, "speech_processing_output.txt"), "w").write("\n".join(lines) + "\n")
