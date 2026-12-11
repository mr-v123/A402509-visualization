import time
import numpy as np
from scipy.fft import rfft, irfft
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import os, webbrowser

t0 = time.time()
N = 5_000_000
M = 2 * N + 8

# time: ~0.08s
is_prime = np.ones(M + 1, dtype=np.uint8)
is_prime[0:2] = 0
is_prime[4::2] = 0
for i in range(3, int(M ** 0.5) + 1, 2):
    if is_prime[i]:
        is_prime[i*i : M+1 : 2*i] = 0
print(f"[{time.time() - t0:.2f}s] Elemental sieve completed")

# time: ~1.5s
U = (M + 1) // 2
F = is_prime[1:2*U:2].astype(np.float64)
F[0] = 0.0

L = 1 << 24 
f_hat = rfft(F, n=L)
ff_int = np.rint(irfft(f_hat * f_hat, n=L)[:U]).astype(np.int64)
print(f"[{time.time() - t0:.2f}s] Elemental convolution ff completed")

# time: ~2.5s
G = np.zeros(U, dtype=np.int64)
vs = np.arange(3, U)
vs_p = vs[is_prime[2*vs + 1] == 1]
fv = ((vs_p >= 3) & ((vs_p & 1) == 1) & (is_prime[vs_p] == 1)).astype(np.int64)
G[vs_p] = (ff_int[vs_p - 1] + fv) // 2

B = 1024
fg_lo = irfft(f_hat * rfft((G % B).astype(np.float64), n=L), n=L)[:U]
fg_hi = irfft(f_hat * rfft((G // B).astype(np.float64), n=L), n=L)[:U]
fg_int = np.rint(fg_lo).astype(np.int64) + B * np.rint(fg_hi).astype(np.int64)

a_vec = fg_int[4 : N + 4]
print(f"[{time.time() - t0:.2f}s] Done a(1)..a({N}), max = {a_vec.max():,}")

# time: ~0.15s
xmin, xmax = 0.0, 5.25e6
ymin, ymax = -0.26e9, 6.7e9
W, H = 2200, 1400  # Resolution of ~300 DPI on a 7.6 x 4.75 inch frame

n_all = np.arange(1, N + 1, dtype=np.float64)
ix = ((n_all - xmin) / (xmax - xmin) * W).astype(np.int32)
iy = ((a_vec.astype(np.float64) - ymin) / (ymax - ymin) * H).astype(np.int32)

valid = (ix >= 0) & (ix < W) & (iy >= 0) & (iy < H)
counts = np.zeros((H, W), dtype=np.int32)
np.add.at(counts, (iy[valid], ix[valid]), 1)


alpha = 1.0 - np.power(1.0 - 0.38, counts)
rgba = np.zeros((H, W, 4), dtype=np.float32)
rgba[..., 0] = 0.106  # R
rgba[..., 1] = 0.212  # G
rgba[..., 2] = 0.533  # B
rgba[..., 3] = alpha

# time: ~0.3s
fig, ax = plt.subplots(figsize=(7.6, 4.75), dpi=300)
ax.imshow(rgba, origin="lower", extent=[xmin, xmax, ymin, ymax], aspect="auto", interpolation="nearest", zorder=2)
ax.axhline(1, color="#64748b", linestyle=":", linewidth=0.85, zorder=1)

ax.set_xlim(xmin, xmax)
ax.set_ylim(ymin, ymax)
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)

ax.set_xticks([1e6, 2e6, 3e6, 4e6, 5e6])
ax.set_xticklabels([r"$10^6$", r"$2\cdot 10^6$", r"$3\cdot 10^6$", r"$4\cdot 10^6$", r"$5\cdot 10^6$"])
ax.xaxis.set_minor_locator(ticker.MultipleLocator(2e5))

ax.set_yticks([1, 1e9, 2e9, 3e9, 4e9, 5e9, 6e9])
ax.set_yticklabels([r"$1$", r"$10^9$", r"$2\cdot 10^9$", r"$3\cdot 10^9$", r"$4\cdot 10^9$", r"$5\cdot 10^9$", r"$6\cdot 10^9$"])
ax.yaxis.set_minor_locator(ticker.FixedLocator(np.arange(2e8, 6.8e9, 2e8)))

ax.set_xlabel(r"$n$", loc="right")
ax.set_ylabel(r"$a(n)$", loc="top", rotation=0, labelpad=-26)

fig.savefig("figure_A402509_full_5M.png", dpi=300, bbox_inches="tight")
fig.savefig("figure_A402509_full_5M.pdf", dpi=300, bbox_inches="tight")
plt.close(fig)
print(f"[{time.time() - t0:.2f}s] time: ~0.3s] Finish PNG and PDF!")
print("File location:", os.path.abspath("figure_A402509_full_5M.png"))
webbrowser.open("file://" + os.path.abspath("figure_A402509_full_5M.png"))