"""Check that KetGPT #160 (no two-qubit gates) gives a closed-form classical map.
Exact state-vector simulation in numpy vs the formula, random inputs and weights."""
import json, sys, numpy as np
ket = json.load(open(sys.argv[1]))["circuits"]["160"]["ser"]
n = 8; rng = np.random.default_rng(0)
I2 = np.eye(2); Z = np.diag([1., -1.])
def ry(t): c, s = np.cos(t/2), np.sin(t/2); return np.array([[c, -s], [s, c]], complex)
def u2(p, d): return np.array([[1, -np.exp(1j*d)], [np.exp(1j*p), np.exp(1j*(p+d))]]) / np.sqrt(2)
def apply1(psi, U, q):
    psi = psi.reshape([2]*n); psi = np.moveaxis(np.tensordot(U, psi, axes=([1], [q])), 0, q); return psi.reshape(-1)
def expz(psi, q):
    p = (np.abs(psi.reshape([2]*n))**2); p = np.moveaxis(p, q, 0).reshape(2, -1).sum(1); return p[0]-p[1]
def sim(x, w):
    psi = np.zeros(2**n, complex); psi[0] = 1
    for i in range(n): psi = apply1(psi, ry(x[i]), i)
    k = 0
    for op in ket:
        q = op["wires"][0]
        if op["kind"] == "train": psi = apply1(psi, u2(w[k], w[k+1]), q); k += 2
        else: psi = apply1(psi, np.array(op["U_re"]) + 1j*np.array(op["U_im"]), q)
    return np.array([expz(psi, q) for q in range(n)])
def formula(x, w):
    # per-qubit gate lists of #160: q0 U2,H; q1,q3,q5,q6 U2; q2,q4,q7 H
    (p0, d0), (p1, d1), (p3, d3), (p5, d5), (p6, d6) = w.reshape(5, 2)
    f = np.empty(n)
    f[0] = np.cos(p0)*np.cos(x[0]) - np.sin(p0)*np.sin(d0)*np.sin(x[0])
    f[1], f[3], f[5], f[6] = (-np.cos(d)*np.sin(x[i]) for d, i in [(d1, 1), (d3, 3), (d5, 5), (d6, 6)])
    f[2], f[4], f[7] = np.sin(x[2]), np.sin(x[4]), np.sin(x[7])
    return f
worst = 0
for _ in range(200):
    x = rng.uniform(-1, 1, n); w = rng.uniform(0, 2*np.pi, 10)
    worst = max(worst, np.abs(sim(x, w) - formula(x, w)).max())
print("max |simulation - closed form| over 200 draws:", worst)
xs = np.linspace(-1, 1, 2001); print("max |sin(x) - x| on [-1,1]:", np.abs(np.sin(xs)-xs).max(), "; corr(sin x, x) =", np.corrcoef(np.sin(xs), xs)[0, 1])
