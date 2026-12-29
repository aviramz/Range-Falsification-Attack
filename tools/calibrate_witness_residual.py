"""Null calibration of the witness-residual gate (Sec. 6.3.1), ranging-stack
cross-check Stage A. Residual = |reported - witness| with reported noise
0.05 m and witness noise 0.5 m (simulate.py / ranging.py defaults); 420
cycles at 70 % witness availability = 294 samples per link. Prints the
per-link probability that C_w crosses h_w at least once under no attack."""
import sys
import numpy as np
rng = np.random.default_rng(0)
L = int(sys.argv[1]) if len(sys.argv) > 1 else 1_000_000
T = 294
sig = float(np.hypot(0.5, 0.05))
def pfa(k, h):
    C = np.zeros(L); fired = np.zeros(L, bool)
    for _ in range(T):
        C = np.maximum(0.0, C + np.abs(rng.normal(0.0, sig, L)) - k)
        fired |= C > h
    return fired.mean()
print(f"links per cell {L}, samples per link {T}, residual sigma {sig:.4f}")
print(f"null mean |res| {sig*np.sqrt(2/np.pi):.3f} m, sd {sig*np.sqrt(1-2/np.pi):.3f} m")
print("k_w  h_w  P(false alarm per link per run)")
for k, h in [(0.15, 3.0), (0.6, 4.0), (0.7, 3.0), (0.7, 4.0), (0.8, 3.0), (0.8, 4.0)]:
    print(f"{k:4.2f} {h:4.1f}  {pfa(k, h):.2e}")
