
import os
import gc
import time
try:
    import resource
    def peak_gb():
        return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1048576  # Linux: KB -> GB
except ImportError:  # Windows
    try:
        import psutil
        _proc = psutil.Process()
        def peak_gb():
            m = _proc.memory_info()
            return getattr(m, "peak_wset", m.rss) / 2**30
    except ImportError:
        def peak_gb():
            return float("nan")
        
import numpy as np
from scipy.fft import rfft, irfft, next_fast_len
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker

# ==============================================================================
# CONFIG (can be overridden with environment variables N and K)
#   Full run  : N = 500_000_000, K = 16  (~15 GB peak RAM; K = 8 is ~20% faster but ~21 GB)
#   Quick test: N = 5_000_000,   K = 4
# Memory is dominated by the cached spectra of f: about 16*U bytes ~ 8 GB for any K.
# Larger K -> smaller temporaries but MORE FFTs (cost ~ (K+1) * U).
# ==============================================================================
N = int(os.environ.get("N", 150_000_000))
K = int(os.environ.get("K", 12))
B_SHIFT = 11                 # split base B = 2^11 = 2048 for g = g_lo + B * g_hi
B = 1 << B_SHIFT
ERR_LIMIT = 0.25             # abort if any FFT output is further than this from an integer
OPEN_BROWSER = os.environ.get("OPEN", "0") == "1"

t0 = time.time()
def log(msg):
    print(f"[{time.time() - t0:8.2f}s | peak RSS {peak_gb():5.1f} GB] {msg}", flush=True)

M = 2 * N + 8
U = (M + 1) // 2             # = N + 4 ; compressed index u  <->  odd number 2u+1
out_dir = os.path.dirname(os.path.abspath(__file__)) if "__file__" in globals() else os.getcwd()

# ------------------------------------------------------------------------------
# 1. Sieve on odd numbers only (index u <-> 2u+1)
# ------------------------------------------------------------------------------
odd_prime = np.ones(U, dtype=np.uint8)
odd_prime[0] = 0                                   # 1 is not prime
for p in range(3, int(M ** 0.5) + 1, 2):
    if odd_prime[p >> 1]:
        odd_prime[(p * p) >> 1 :: p] = 0
log(f"sieve done up to M = {M:,}")

S = (U + K - 1) // K
Lb = next_fast_len(2 * S, real=True)
spec_len = Lb // 2 + 1
log(f"K = {K} blocks | S = {S:,} | Lb = {Lb:,}")

def get_f_hat(i):
    a = i * S
    b = min(a + S, U)
    return rfft(odd_prime[a:b].astype(np.float64), n=Lb, workers=-1)

f_hats = [get_f_hat(i) for i in range(K)]
log("spectra of f cached")

def round_block(cur, prev_tail):
    """Round FFT output, check error, overlap-add the previous block's tail."""
    lo = np.rint(cur[:S])
    hi = np.rint(cur[S:2 * S])
    err = max(float(np.abs(cur[:S] - lo).max()), float(np.abs(cur[S:2 * S] - hi).max()))
    if err > ERR_LIMIT:
        raise RuntimeError(f"FFT rounding error {err:.3f} > {ERR_LIMIT}: increase K or lower B")
    blk = lo.astype(np.int64)
    blk += prev_tail
    return blk, hi.astype(np.int64), err

# ------------------------------------------------------------------------------
# 2. f * f  ->  G  (G[v] = r2_odd(2v) for odd primes 2v+1 >= 7, else 0)
#    compressed convolution index s  <->  even number 2(s+1)
# ------------------------------------------------------------------------------
G = np.zeros(U, dtype=np.int32)
acc = np.empty(spec_len, dtype=np.complex128)
tmp = np.empty(spec_len, dtype=np.complex128)
prev_tail = np.zeros(S, dtype=np.int64)
max_err_ff = 0.0

for s in range(K):
    acc.fill(0.0)
    for i in range(s // 2 + 1):
        j = s - i
        np.multiply(f_hats[i], f_hats[j], out=tmp)
        if i != j:
            tmp *= 2.0
        acc += tmp
    cur = irfft(acc, n=Lb, workers=-1)
    blk, prev_tail, err = round_block(cur, prev_tail)
    max_err_ff = max(max_err_ff, err)
    del cur

    v_start = max(3, s * S + 1)
    v_end = min(U, (s + 1) * S + 1)
    if v_start < v_end:
        vp = np.flatnonzero(odd_prime[v_start:v_end]).astype(np.int64)
        vp += v_start                                              # primes 2v+1
        diag = ((vp & 1) == 1) & (odd_prime[vp >> 1] == 1)         # f(m), m = v
        G[vp] = ((blk[vp - 1 - s * S] + diag) >> 1).astype(np.int32)
    del blk
    log(f"ff -> G: block {s + 1}/{K}  (err {err:.2e})")

del acc, tmp, prev_tail
gc.collect()
log(f"G done | max(G) = {int(G.max()):,} | max_err_ff = {max_err_ff:.2e}")

# ------------------------------------------------------------------------------
# 3. f * g  ->  a(n) = conv_index(n + 3);  a stored as float32 (plot only, 2 GB)
#    exact int64 values kept for the first 1000 terms and for the checkpoints
# ------------------------------------------------------------------------------
a_plot = np.empty(N, dtype=np.float32)
checkpoints = [c for c in (1, 10, 100, 1000, 10**4, 10**5, 10**6, 10**7, 10**8, N) if c <= N]
exact = {}
head = None
max_val, max_n = 0, 1
max_err_fg = 0.0

acc_lo = np.empty(spec_len, dtype=np.complex128)
acc_hi = np.empty(spec_len, dtype=np.complex128)
prev_lo = np.zeros(S, dtype=np.int64)
prev_hi = np.zeros(S, dtype=np.int64)

for s in range(K):
    acc_lo.fill(0.0)
    acc_hi.fill(0.0)
    for i in range(s + 1):
        j = s - i
        ga, gb = j * S, min(j * S + S, U)
        gs = G[ga:gb]
        t = rfft((gs & (B - 1)).astype(np.float64), n=Lb, workers=-1)
        t *= f_hats[i]
        acc_lo += t
        t = rfft((gs >> B_SHIFT).astype(np.float64), n=Lb, workers=-1)
        t *= f_hats[i]
        acc_hi += t
        del t

    cur = irfft(acc_lo, n=Lb, workers=-1)
    blk_lo, prev_lo, e1 = round_block(cur, prev_lo)
    cur = irfft(acc_hi, n=Lb, workers=-1)
    blk_hi, prev_hi, e2 = round_block(cur, prev_hi)
    del cur
    max_err_fg = max(max_err_fg, e1, e2)
    blk_lo += B * blk_hi
    del blk_hi

    u_start = max(4, s * S)
    u_end = min(N + 4, (s + 1) * S)
    if u_start < u_end:
        sl = blk_lo[u_start - s * S : u_end - s * S]               # n = u_start-3 ... u_end-4
        a_plot[u_start - 4 : u_end - 4] = sl
        k = int(np.argmax(sl))
        if int(sl[k]) > max_val:
            max_val, max_n = int(sl[k]), u_start - 3 + k
        if head is None:
            head = sl[:1000].copy()
        for ck in checkpoints:
            if u_start - 3 <= ck <= u_end - 4:
                exact[ck] = int(sl[ck - (u_start - 3)])
    del blk_lo
    log(f"fg -> a(n): block {s + 1}/{K}  (err {max(e1, e2):.2e})")

del acc_lo, acc_hi, prev_lo, prev_hi, G, odd_prime, f_hats
gc.collect()
log(f"a(1..{N:,}) done | max a({max_n:,}) = {max_val:,} | max_err_fg = {max_err_fg:.2e}")
for ck in checkpoints:
    print(f"  n = {ck:>13,} -> a(n) = {exact[ck]:,}")

# ------------------------------------------------------------------------------
# 3b. Independent brute-force check of the first terms (direct definition)
# ------------------------------------------------------------------------------
def brute_head(nmax):
    L = 2 * nmax + 9
    sv = np.ones(L + 1, dtype=bool); sv[:2] = False; sv[4::2] = False
    for p in range(3, int(L ** 0.5) + 1, 2):
        if sv[p]: sv[p * p :: 2 * p] = False
    pr = [int(x) for x in np.flatnonzero(sv) if x % 2 == 1]
    ps = set(pr)
    def r2(m):                      # unordered odd-prime pairs summing to m
        return sum(1 for p in pr if p <= m - p and (m - p) in ps)
    g = {q: r2(q - 1) for q in pr if q >= 7}
    return [sum(g[q] for q in g if (2 * n + 8 - q) in ps) for n in range(1, nmax + 1)]

nchk = min(300, len(head))
assert list(head[:nchk]) == brute_head(nchk), "Mismatch with brute-force definition!"
log(f"brute-force check of a(1..{nchk}) PASSED")

# ------------------------------------------------------------------------------
# 4. Density image (np.bincount instead of np.add.at: ~20-50x faster)
# ------------------------------------------------------------------------------
xmin, xmax = 0.0, N * 1.05
Y_TOP_TICK = 3e12
y_top = max(max_val, Y_TOP_TICK)
ymin, ymax = -0.038 * y_top, y_top * 1.03
W, H = 2200, 1400
counts = np.zeros(H * W, dtype=np.int64)
scale_x, scale_y = W / (xmax - xmin), H / (ymax - ymin)
chunk = 5_000_000
for start in range(0, N, chunk):
    end = min(start + chunk, N)
    ix = ((np.arange(start + 1, end + 1, dtype=np.float64) - xmin) * scale_x).astype(np.int64)
    iy = ((a_plot[start:end].astype(np.float64) - ymin) * scale_y).astype(np.int64)
    ok = (ix >= 0) & (ix < W) & (iy >= 0) & (iy < H)
    counts += np.bincount(iy[ok] * W + ix[ok], minlength=H * W)
counts = counts.reshape(H, W)
del a_plot
gc.collect()
log("binning done")

dot_alpha = 0.38 if N <= 10_000_000 else max(0.03, 0.38 * (5_000_000 / N) ** 0.45)
alpha = 1.0 - np.power(1.0 - dot_alpha, counts)
rgba = np.zeros((H, W, 4), dtype=np.float32)
rgba[..., 0], rgba[..., 1], rgba[..., 2], rgba[..., 3] = 0.106, 0.212, 0.533, alpha

# ------------------------------------------------------------------------------
# 5. Figure
# ------------------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(7.6, 4.75), dpi=300)
ax.imshow(rgba, origin="lower", extent=[xmin, xmax, ymin, ymax],
          aspect="auto", interpolation="nearest", zorder=2)
ax.axhline(1, color="#64748b", linestyle=":", linewidth=0.85, zorder=1)
ax.set_xlim(xmin, xmax)
ax.set_ylim(ymin, ymax)
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)

xticks = np.linspace(N / 5, N, 5)
exp_x = int(np.floor(np.log10(N)))
base_x = 10 ** exp_x
ax.set_xticks(xticks)
ax.set_xticklabels([
    rf"$10^{{{exp_x}}}$" if np.isclose(x / base_x, 1.0)
    else rf"${x / base_x:g}\cdot 10^{{{exp_x}}}$" for x in xticks])
ax.xaxis.set_minor_locator(ticker.MultipleLocator(N / 25))

exp_y = int(np.floor(np.log10(max_val)))
base_y = 10 ** exp_y
step_y = np.ceil((max_val / base_y) / 6.0) * base_y
yticks_upper = np.arange(step_y, ymax, step_y)
ax.set_yticks(np.concatenate(([1.0], yticks_upper)))
ax.set_yticklabels([r"$1$"] + [
    rf"$10^{{{exp_y}}}$" if np.isclose(y / base_y, 1.0)
    else rf"${y / base_y:g}\cdot 10^{{{exp_y}}}$" for y in yticks_upper])
ax.yaxis.set_minor_locator(ticker.FixedLocator(np.arange(step_y / 5, ymax, step_y / 5)))
ax.set_xlabel(r"$n$", loc="right")
ax.set_ylabel(r"$a(n)$", loc="top", rotation=0, labelpad=-26)

out_png = os.path.join(out_dir, f"figure_A402509_full_{N}.png")
out_pdf = os.path.join(out_dir, f"figure_A402509_full_{N}.pdf")
fig.savefig(out_png, dpi=300, bbox_inches="tight")
fig.savefig(out_pdf, dpi=300, bbox_inches="tight")
plt.close(fig)
log("DONE")
print("PNG:", out_png)
print("PDF:", out_pdf)
if OPEN_BROWSER:
    import webbrowser
    webbrowser.open("file://" + out_png)
    os.startfile(out_dir)