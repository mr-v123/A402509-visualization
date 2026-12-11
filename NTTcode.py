import time

def transform(arr, invert, n, MOD, G):
    j = 0
    for i in range(1, n):
        bit = n >> 1
        while j & bit:
            j ^= bit
            bit >>= 1
        j ^= bit
        if i < j:
            arr[i], arr[j] = arr[j], arr[i]
    length = 2
    while length <= n:
        wlen = pow(G, (MOD - 1) // length, MOD)
        if invert:
            wlen = pow(wlen, MOD - 2, MOD)
        for i in range(0, n, length):
            w = 1
            half = length >> 1
            for k in range(half):
                u = arr[i + k]
                v = arr[i + k + half] * w % MOD
                arr[i + k] = u + v if u + v < MOD else u + v - MOD
                arr[i + k + half] = u - v if u - v >= 0 else u - v + MOD
                w = w * wlen % MOD
        length <<= 1
    if invert:
        inv_n = pow(n, MOD - 2, MOD)
        for i in range(n):
            arr[i] = arr[i] * inv_n % MOD

def ntt_single(a, b, MOD, G):
    n = 1
    while n < len(a) + len(b) - 1:
        n <<= 1
    fa = a + [0] * (n - len(a))
    fb = b + [0] * (n - len(b))

    transform(fa, False, n, MOD, G)
    transform(fb, False, n, MOD, G)
    for i in range(n):
        fa[i] = fa[i] * fb[i] % MOD
    transform(fa, True, n, MOD, G)
    return fa[:len(a) + len(b) - 1]

def exact_convolve(a, b):
    M1, G1 = 2281701377, 3  # 17 * 2^27 + 1 (supports up to 2^27)
    M2, G2 = 2483027969, 3  # 37 * 2^26 + 1 (supports up to 2^26)
    c1 = ntt_single(a, b, M1, G1)
    c2 = ntt_single(a, b, M2, G2)
    inv_m1 = pow(M1, M2 - 2, M2)
    res = [0] * len(c1)
    for i in range(len(c1)):
        x1 = c1[i]
        x2 = (c2[i] - x1) * inv_m1 % M2
        res[i] = x1 + x2 * M1
    return res

M = 10_000_000
t0 = time.time()

is_prime = bytearray(b'\x01') * (M + 1)
is_prime[0:2] = b'\x00\x00'
for i in range(4, M + 1, 2):
    is_prime[i] = 0
for i in range(3, int(M**0.5) + 1, 2):
    if is_prime[i]:
        is_prime[i*i : M+1 : 2*i] = b'\x00' * len(range(i*i, M+1, 2*i))

f = [1 if (i >= 3 and i % 2 == 1 and is_prime[i]) else 0 for i in range(M + 1)]

ff = exact_convolve(f, f)
g = [0] * (M + 1)
for k in range(7, M + 1, 2):
    if f[k]:
        g[k] = (ff[k - 1] + f[(k - 1) // 2]) // 2

fg = exact_convolve(f, g)
N = (M - 8) // 2
a_vec = [fg[2 * n + 8] for n in range(1, N + 1)]

print(f"Done in {time.time() - t0:.2f}s | Total computed: a(1)...a({N})")
for n in [1, 10, 100, 1000, 10000, 100000, 1000000, N]:
    if n <= N:
        print(f"n = {n} (E = {2*n+8}) -> a(n) = {a_vec[n - 1]}")
