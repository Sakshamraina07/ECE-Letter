"""Task 39: self-test of the new code paths of task39_pad.py on random data. CPU, a few seconds, no files needed.

 1. tap_forecast (least-squares Prony of order N per tap, rolled forward) against a plain loop with numpy.linalg.lstsq, for every order of the grid;
    for N = L / 2 the function calls task25_core.pad_forecast, which is compared in the same way.
 2. A single complex exponential per tap is extrapolated exactly by orders 1, 2 and 3.
 3. predictions() with threshold 1 reproduces a clean single-exponential channel for the one- and the two-dimensional transforms (the transforms are unitary
    and inverse to each other).
Prints the largest differences and ends with "SELF-TEST PASSED" or stops with an error.

Usage: python task39_selftest.py
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import task25_core as t25           # noqa: E402
import task39_pad as t39            # noqa: E402

rng = np.random.default_rng(1)
b, S, L, H = 3, 7, 12, 5
x = rng.standard_normal((b, S, L)) + 1j * rng.standard_normal((b, S, L))
worst = 0.0
for N in t39.ORDERS[L]:
    idx = np.arange(L - N)[:, None] + np.arange(N)[None, :]
    ref = np.empty((b, S, H), complex)
    for i in range(b):
        for s in range(S):
            c = np.linalg.lstsq(x[i, s, idx], x[i, s, N:], rcond=None)[0]
            buf = list(x[i, s, -N:])
            for h in range(H):
                buf.append(np.dot(buf[-N:], c))
                ref[i, s, h] = buf[-1]
    f = t39.tap_forecast(x, H, N)
    d = float(np.abs(f - ref).max() / np.abs(ref).max())
    worst = max(worst, d)
    print("order %d (%s): largest relative difference to the lstsq loop %.1e" % (N, "task25_core.pad_forecast" if 2 * N == L else "least-squares branch", d))
if worst > 1e-9:
    sys.exit("STOP: tap_forecast differs from the lstsq loop")
z = np.exp(1j * rng.uniform(-1, 1, (b, S, 1)))
a = rng.standard_normal((b, S, 1)) + 1j * rng.standard_normal((b, S, 1))
full = a * z ** np.arange(L + H)[None, None, :]
for N in (1, 2, 3):
    d = float(np.abs(t39.tap_forecast(full[:, :, :L].copy(), H, N) - full[:, :, L:]).max())
    print("single exponential, order %d: largest absolute error %.1e" % (N, d))
    if d > 1e-9:
        sys.exit("STOP: an exponential is not extrapolated exactly")
A, K = 8, 16
zz = np.exp(1j * rng.uniform(-0.5, 0.5))
amp = rng.standard_normal((2, 1, A, K)) + 1j * rng.standard_normal((2, 1, A, K))
h = amp * zz ** np.arange(L + H)[None, :, None, None]
hist = np.stack([h[:, :L].real, h[:, :L].imag], axis=1)
worst = 0.0
for tr in ("1d", "2x4", "4x2"):
    w = float(np.abs(t39.from_ad(t39.to_ad(h, tr), tr) - h).max())
    n = abs(float(np.linalg.norm(t39.to_ad(h, tr)) / np.linalg.norm(h)) - 1.0)
    print("transform %s: round trip %.1e, change of the norm %.1e" % (tr, w, n))
    if w > 1e-9 or n > 1e-9:
        sys.exit("STOP: the transform %s is not unitary or not inverted" % tr)
    for key, v in t39.predictions(hist, H, (1, 2), trs=(tr,)).items():
        if key[2] == 1.0:
            worst = max(worst, float(np.abs((v[:, 0] + 1j * v[:, 1]) - h[:, L:]).max()))
print("predictions() with threshold 1 on a single-exponential channel: largest absolute error %.1e" % worst)
if worst > 1e-9:
    sys.exit("STOP: predictions() does not reproduce a single-exponential channel")
print("the 1d transform equals task25_core.to_angle_delay: %s" % bool(np.array_equal(t39.to_ad(h, "1d"), t25.to_angle_delay(h))))
print("SELF-TEST PASSED")
