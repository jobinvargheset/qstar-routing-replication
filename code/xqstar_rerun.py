# %% [markdown]
# # Paper 9 rerun: XQ-STAR (selective quantum-classical transfer learning) on Fashion-MNIST
# Pre-specified design: `DESIGN.md` (fixed 10 Dec 2026; revised 15 Dec 2026 to test QSTAR v2's Candidate #160; before any result).
# Runs on a Kaggle **CPU** session (no GPU quota needed). Internet must be **On**
# (Fashion-MNIST, Ants & Bees, PennyLane and the KetGPT circuit library (~480 MB, to /tmp) are downloaded).
# Re-running the notebook skips seeds that are already finished in `results/`.

# %%
import os, sys, json, time, math, random, zipfile, urllib.request, itertools, traceback
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy import stats

SMOKE = os.environ.get("XQ_SMOKE", "0") == "1"
ON_KAGGLE = os.path.isdir("/kaggle/working")
OUT = os.environ.get("XQ_OUT", "/kaggle/working/results" if ON_KAGGLE else "./results")
DATA = os.environ.get("XQ_DATA", "/kaggle/working/data" if ON_KAGGLE else "./data")
os.makedirs(OUT, exist_ok=True); os.makedirs(DATA, exist_ok=True)

SEEDS = [0, 1] if SMOKE else list(range(10))
SHAP_SEEDS = [0] if SMOKE else [0, 1, 2, 3, 4]
AB_SEEDS = [0] if SMOKE else [0, 1, 2, 3, 4]
TAUS = [0.70, 0.80, 0.90]
N_POOL_TRAIN = 600 if SMOKE else 20000
N_DRAW = 400 if SMOKE else 5000
VAL_FRAC = 0.15
EPOCHS_C = 1 if SMOKE else 10
EPOCHS_Q = 1 if SMOKE else 5
EPOCHS_Q_EQUAL = 2 if SMOKE else 10
N_CAND = 2 if SMOKE else 8
QTL_GRID = [(4, 1), (8, 2)] if SMOKE else [(q, L) for q in (4, 6, 8) for L in (1, 2, 4)]
SHOTS = [10, 20, 50, 100, 500, 1000]
SHOT_REPS = 5
N_CLASSES = 10
D = 8
TIME_LIMIT_H = 11.0
T0 = time.time()

DEV_BACKBONE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
DEV = torch.device("cpu")  # small circuits run faster on CPU than as many tiny GPU kernels
N_THREADS_MAX = max(1, os.cpu_count() or 1)
# Small batched circuits are ~4x faster on 1 thread than on 12 (measured 10 Dec 2026);
# all threads are used only for the ResNet18 feature extraction and Grad-CAM.
torch.set_num_threads(1)

LOG = open(os.path.join(OUT, "log.txt"), "a", buffering=1)
def log(*a):
    s = time.strftime("%H:%M:%S") + f" [{(time.time()-T0)/3600:.2f}h] " + " ".join(str(x) for x in a)
    print(s); LOG.write(s + "\n")

def seed_all(s):
    random.seed(s); np.random.seed(s % (2**32)); torch.manual_seed(s)

log(f"SMOKE={SMOKE} OUT={OUT} backbone device={DEV_BACKBONE} torch={torch.__version__}")

# %% [markdown]
# ## Batched exact state-vector simulator (wire 0 = most significant bit, as in PennyLane)

# %%
class QSim:
    _cache = {}
    def __init__(self, n):
        self.n, self.dim = n, 2 ** n
        idx = torch.arange(self.dim)
        self.bits = ((idx[:, None] >> (n - 1 - torch.arange(n))[None, :]) & 1)  # (dim, n)
        self.zsign = (1 - 2 * self.bits).to(torch.float32)                     # (dim, n)
        self.perm = {}
    @classmethod
    def get(cls, n):
        if n not in cls._cache: cls._cache[n] = QSim(n)
        return cls._cache[n]
    def zero(self, B):
        psi = torch.zeros(B, self.dim, dtype=torch.complex64)
        psi[:, 0] = 1
        return psi
    def apply1(self, psi, U, w):
        """U: (2,2) or (B,2,2) complex; psi (B, dim)."""
        B = psi.shape[0]
        p = psi.reshape(B, 2 ** w, 2, 2 ** (self.n - w - 1))
        if U.dim() == 2:
            p = torch.einsum("ij,bajc->baic", U, p)
        else:
            p = torch.einsum("bij,bajc->baic", U, p)
        return p.reshape(B, self.dim)
    def cnot(self, psi, c, t):
        key = (c, t)
        if key not in self.perm:
            idx = torch.arange(self.dim)
            ctrl = self.bits[:, c] == 1
            self.perm[key] = torch.where(ctrl, idx ^ (1 << (self.n - 1 - t)), idx)
        return psi[:, self.perm[key]]
    def expz(self, psi):
        return (psi.real ** 2 + psi.imag ** 2) @ self.zsign

def _c(x): return x.to(torch.complex64)
def m_rx(t):
    c, s = torch.cos(t / 2), torch.sin(t / 2)
    return torch.stack([torch.stack([_c(c), -1j * _c(s)], -1), torch.stack([-1j * _c(s), _c(c)], -1)], -2)
def m_ry(t):
    c, s = torch.cos(t / 2), torch.sin(t / 2)
    return torch.stack([torch.stack([_c(c), _c(-s)], -1), torch.stack([_c(s), _c(c)], -1)], -2)
def m_rz(t):
    z = torch.zeros_like(t)
    e1 = torch.exp(-0.5j * _c(t)); e2 = torch.exp(0.5j * _c(t))
    return torch.stack([torch.stack([e1, _c(z)], -1), torch.stack([_c(z), e2], -1)], -2)
def m_phase(t):
    z = torch.zeros_like(t); o = torch.ones_like(t)
    return torch.stack([torch.stack([_c(o), _c(z)], -1), torch.stack([_c(z), torch.exp(1j * _c(t))], -1)], -2)
def m_rot(phi, theta, omega):  # PennyLane Rot = RZ(omega) RY(theta) RZ(phi)
    return m_rz(omega) @ m_ry(theta) @ m_rz(phi)

def embed(sim, x):
    """AngleEmbedding with RX: x (B, n)."""
    psi = sim.zero(x.shape[0])
    for i in range(sim.n):
        psi = sim.apply1(psi, m_rx(x[:, i]), i)
    return psi

def sel_layers(sim, psi, W):
    """StronglyEntanglingLayers, W (L, n, 3), default ranges."""
    n = sim.n; L = W.shape[0]
    for l in range(L):
        for i in range(n):
            psi = sim.apply1(psi, m_rot(W[l, i, 0], W[l, i, 1], W[l, i, 2]), i)
        if n > 1:
            r = (l % (n - 1)) + 1
            for i in range(n):
                psi = sim.cnot(psi, i, (i + r) % n)
    return psi

def autoq_circuit(sim, psi, seq, w):
    k = 0
    zero = torch.zeros((), dtype=w.dtype)
    for g, a, b, _ in seq:
        if g == "CNOT":
            psi = sim.cnot(psi, a, b)
        elif g == "RX": psi = sim.apply1(psi, m_rx(w[k]), a); k += 1
        elif g == "RY": psi = sim.apply1(psi, m_ry(w[k]), a); k += 1
        elif g == "RZ": psi = sim.apply1(psi, m_rz(w[k]), a); k += 1
        elif g == "U1": psi = sim.apply1(psi, m_phase(w[k]), a); k += 1
        elif g == "U2": psi = sim.apply1(psi, m_rot(w[k], w[k + 1], zero), a); k += 2
    return psi

# %% [markdown]
# ## Check against PennyLane (needs Internet; the run stops if the simulators disagree)

# %%
def check_against_pennylane():
    try:
        import pennylane as qml
    except ImportError:
        if ON_KAGGLE:
            os.system("pip -q install pennylane")
        try:
            import pennylane as qml
        except ImportError:
            log("WARNING: PennyLane not available; simulator check skipped (it was verified locally)")
            return None
    rs = np.random.RandomState(123)
    worst = 0.0
    for n, L in [(4, 2), (6, 4), (8, 2)]:
        x = rs.uniform(0, np.pi, size=(3, n)); W = rs.uniform(0, 2 * np.pi, size=(L, n, 3))
        dev = qml.device("default.qubit", wires=n)
        @qml.qnode(dev)
        def c(xx, ww):
            qml.AngleEmbedding(xx, wires=range(n)); qml.StronglyEntanglingLayers(ww, wires=range(n))
            return [qml.expval(qml.PauliZ(i)) for i in range(n)]
        ref = np.array([np.array(c(xi, W)) for xi in x])
        sim = QSim.get(n)
        mine = sim.expz(sel_layers(sim, embed(sim, torch.tensor(x, dtype=torch.float32)), torch.tensor(W, dtype=torch.float32))).numpy()
        worst = max(worst, np.abs(ref - mine).max())
    rand = np.random.RandomState(7)
    for _ in range(3):
        seq = sample_gate_sequence(8, 40, rand); npar = count_params(seq)
        x = rs.uniform(0, np.pi, size=(2, 8)); w = rs.uniform(0, 2 * np.pi, size=npar)
        dev = qml.device("default.qubit", wires=8)
        @qml.qnode(dev)
        def c2(xx, ww):
            qml.AngleEmbedding(xx, wires=range(8)); k = 0
            for g, a, b, _ in seq:
                if g == "CNOT": qml.CNOT(wires=[a, b])
                elif g == "RX": qml.RX(ww[k], wires=a); k += 1
                elif g == "RY": qml.RY(ww[k], wires=a); k += 1
                elif g == "RZ": qml.RZ(ww[k], wires=a); k += 1
                elif g == "U1": qml.PhaseShift(ww[k], wires=a); k += 1
                elif g == "U2": qml.Rot(ww[k], ww[k + 1], 0.0, wires=a); k += 2
            return [qml.expval(qml.PauliZ(i)) for i in range(8)]
        ref = np.array([np.array(c2(xi, w)) for xi in x])
        sim = QSim.get(8)
        mine = sim.expz(autoq_circuit(sim, embed(sim, torch.tensor(x, dtype=torch.float32)), seq, torch.tensor(w, dtype=torch.float32))).numpy()
        worst = max(worst, np.abs(ref - mine).max())
    log(f"PennyLane {qml.__version__} check: max |diff| = {worst:.2e}")
    if worst > 1e-4:
        raise RuntimeError("Simulator disagrees with PennyLane; stopping.")
    return float(worst)

# %% [markdown]
# ## Models (as in the trainer's notebook)

# %%
GATE_LIBRARY = ["RX", "RY", "RZ", "U1", "U2", "CNOT"]
PARAMETRIC = {"RX", "RY", "RZ", "U1", "U2"}

def sample_gate_sequence(n_qubits, n_gates, rand):
    seq = []
    for _ in range(n_gates):
        g = rand.choice(GATE_LIBRARY)
        if g == "CNOT":
            a, b = rand.choice(n_qubits, size=2, replace=False)
            seq.append((g, int(a), int(b), None))
        else:
            w = int(rand.randint(0, n_qubits))
            seq.append((str(g), w, None, 2 if g == "U2" else 1))
    return seq

def count_params(seq):
    return sum(it[3] for it in seq if it[0] in PARAMETRIC)

def generate_candidates(n_cand, n_qubits, p_min, p_max, g_max, seed):
    rand = np.random.RandomState(seed)
    out, tries = [], 0
    while len(out) < n_cand and tries < 20000:
        tries += 1
        seq = sample_gate_sequence(n_qubits, int(rand.randint(5, g_max)), rand)
        p = count_params(seq)
        if p_min <= p <= p_max and len(seq) <= g_max:
            out.append(dict(seq=seq, n_qparams=p, n_gates=len(seq)))
    return out

class Compression(nn.Module):
    def __init__(self, d): super().__init__(); self.net = nn.Sequential(nn.Linear(512, d), nn.ReLU())
    def forward(self, z): return self.net(z)

class LinearHead(nn.Module):
    def __init__(self, d=D, c=N_CLASSES): super().__init__(); self.fc = nn.Linear(d, c)
    def forward(self, h): return self.fc(h)

class MLPHead(nn.Module):
    def __init__(self, d=D, hidden=16, c=N_CLASSES):
        super().__init__(); self.net = nn.Sequential(nn.Linear(d, hidden), nn.ReLU(), nn.Linear(hidden, c))
    def forward(self, h): return self.net(h)

class SELHead(nn.Module):
    def __init__(self, n, L, c=N_CLASSES):
        super().__init__(); self.n = n
        self.W = nn.Parameter(torch.rand(L, n, 3) * 2 * math.pi)
        self.readout = nn.Linear(n, c)
    def measure(self, h):
        sim = QSim.get(self.n)
        return sim.expz(sel_layers(sim, embed(sim, torch.clamp(h, -math.pi, math.pi)), self.W))
    def forward(self, h): return self.readout(self.measure(h))

class AutoQHead(nn.Module):
    def __init__(self, n, seq, n_qparams, c=N_CLASSES):
        super().__init__(); self.n, self.seq = n, seq
        self.w = nn.Parameter(torch.rand(n_qparams) * 2 * math.pi)
        self.readout = nn.Linear(n, c)
    def measure(self, h):
        sim = QSim.get(self.n)
        return sim.expz(autoq_circuit(sim, embed(sim, torch.clamp(h, -math.pi, math.pi)), self.seq, self.w))
    def forward(self, h): return self.readout(self.measure(h))

class FullModel(nn.Module):
    def __init__(self, head, d=D, compress=None):
        super().__init__()
        self.compress = compress if compress is not None else Compression(d)
        self.head = head
    def forward(self, z): return self.head(self.compress(z))

def n_trainable(m): return sum(p.numel() for p in m.parameters() if p.requires_grad)

def train(model, Z, y, epochs, seed, lr=1e-3, bs=32):
    torch.manual_seed(seed)
    g = torch.Generator().manual_seed(seed)
    opt = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=lr)
    losses, t0 = [], time.time()
    n = len(y)
    for ep in range(epochs):
        model.train(); perm = torch.randperm(n, generator=g); tot = 0.0
        for i in range(0, n, bs):
            b = perm[i:i + bs]
            opt.zero_grad(); loss = F.cross_entropy(model(Z[b]), y[b]); loss.backward(); opt.step()
            tot += loss.item() * len(b)
        losses.append(tot / n)
    return time.time() - t0, losses

@torch.no_grad()
def logits_of(model, Z, bs=2048):
    model.eval()
    return torch.cat([model(Z[i:i + bs]) for i in range(0, len(Z), bs)])

def metrics(y, probs):
    from sklearn.metrics import f1_score, roc_auc_score
    y = np.asarray(y); pred = probs.argmax(1)
    acc = (pred == y).mean() * 100
    f1 = f1_score(y, pred, average="macro")
    try:
        auc = roc_auc_score(y, probs, multi_class="ovr", average="macro") if probs.shape[1] > 2 else roc_auc_score(y, probs[:, 1])
    except Exception:
        auc = float("nan")
    return acc, f1, auc

# %% [markdown]
# ## QSTAR v2 protocol arm: KetGPT circuits, incl. Candidate #160 (added 15 Dec 2026, before any result)
# Settings copied from the authors' public code (github.com/eBrain4Everyone/QSTAR, commit d595db67):
# compressor Linear(512, 8) + Tanh; AngleEmbedding with RY; the KetGPT circuit with its u2/ry/u1/rz/rx gates made
# trainable (u1 applied as RZ, as in their code) and every other gate kept fixed; 8 Pauli-Z expectations -> Linear(8, 10);
# matched MLP = Linear(8, 8) + Tanh + Linear(8, 10); Adam lr 1e-3, weight decay 1e-5, batch 16, 10 epochs,
# best epoch by validation accuracy. Quantum heads are evaluated with 100 measurement shots (as in QSTAR).

# %%
import copy
QS_EPOCHS = 1 if SMOKE else 10
QS_BS = 16
QS_WD = 1e-5
QS_SHOTS = 100
QS_SHOT_REPS = 5            # realisation 0 is the primary result; the mean of 5 is reported alongside
KET_IDS = [160, 180]        # QSTAR v2's headline circuit and its v1 headline circuit
N_KET_POOL = 3 if SMOKE else 8   # per seed: #160, #180 and random eligible library circuits; best by validation
KET_FILTER = dict(n_qubits=8, p_min=10, p_max=80, g_max=150)   # QSTAR's search filter
KET_EXPECTED = {160: (8, 10, 9), 180: (8, 58, 49)}             # (qubits, params, gates) as published in QSTAR v2
KET_TRAINABLE = {"u2": 2, "ry": 1, "u1": 1, "rz": 1, "rx": 1}
EQ_MARGIN = {"low_acc": 2.0, "full_acc": 1.0}  # equivalence margins in pp (DESIGN.md)
KET_DIR = "/tmp/ketgpt" if ON_KAGGLE else os.path.join(DATA, "ketgpt")

def m_u2(phi, delta):
    """PennyLane U2(phi, delta) = 1/sqrt2 [[1, -e^{i delta}], [e^{i phi}, e^{i(phi+delta)}]]."""
    r = 1 / math.sqrt(2); one = torch.ones_like(phi)
    return r * torch.stack([torch.stack([_c(one), -torch.exp(1j * _c(delta))], -1),
                            torch.stack([torch.exp(1j * _c(phi)), torch.exp(1j * _c(phi + delta))], -1)], -2)

def _applyk(self, psi, U, wires):
    """Fixed k-qubit unitary U (2^k x 2^k, first listed wire = most significant) on the listed wires."""
    B, n, k = psi.shape[0], self.n, len(wires)
    order = [0] + [w + 1 for w in wires] + [i + 1 for i in range(n) if i not in wires]
    p = psi.reshape([B] + [2] * n).permute(order).reshape(B, 2 ** k, -1)
    p = torch.einsum("ij,bjr->bir", U, p).reshape([B] + [2] * n)
    inv = [0] * (n + 1)
    for i, o in enumerate(order): inv[o] = i
    return p.permute(inv).reshape(B, self.dim)
QSim.applyk = _applyk

def embed_y(sim, x):
    """AngleEmbedding with RY (QSTAR's KetGPT heads); x (B, n), no clamping (inputs come from Tanh)."""
    psi = sim.zero(x.shape[0])
    for i in range(sim.n):
        psi = sim.apply1(psi, m_ry(x[:, i]), i)
    return psi

def ket_circuit(sim, psi, ops, w):
    k = 0
    for op in ops:
        if op["kind"] == "fixed":
            psi = sim.applyk(psi, op["Ut"], op["wires"])
            continue
        g, a = op["gate"], op["wires"][0]
        if g == "u2": psi = sim.apply1(psi, m_u2(w[k], w[k + 1]), a); k += 2
        elif g == "ry": psi = sim.apply1(psi, m_ry(w[k]), a); k += 1
        elif g == "rx": psi = sim.apply1(psi, m_rx(w[k]), a); k += 1
        else: psi = sim.apply1(psi, m_rz(w[k]), a); k += 1   # rz, and u1 applied as RZ (QSTAR's code)
    return psi

def ket_count(ser):
    return sum(KET_TRAINABLE[o["gate"]] for o in ser if o["kind"] == "train")

def ket_to_torch(ser):
    out = []
    for o in ser:
        o = dict(o)
        if o["kind"] == "fixed":
            o["Ut"] = torch.tensor(np.array(o["U_re"]) + 1j * np.array(o["U_im"]), dtype=torch.complex64)
        out.append(o)
    return out

def ket_serialize(ops, qml):
    """PennyLane ops -> plain records. Ops whose matrix cannot be built are dropped and logged
    (QSTAR's code also skips any op that fails to apply; the PennyLane check below catches any difference)."""
    ser, dropped = [], []
    for op in ops:
        name = op.name.lower(); wires = [int(x) for x in op.wires]
        if len(op.parameters) > 0 and name in KET_TRAINABLE:
            if len(wires) != 1: raise RuntimeError(f"trainable gate {op.name} on {wires}")
            ser.append(dict(kind="train", gate=name, wires=wires)); continue
        try:
            U = np.asarray(qml.matrix(op), dtype=complex)
        except Exception:
            dropped.append(op.name); continue
        if U.shape != (2 ** len(wires), 2 ** len(wires)):
            dropped.append(op.name); continue
        ser.append(dict(kind="fixed", name=op.name, wires=wires, U_re=U.real.tolist(), U_im=U.imag.tolist()))
    return ser, dropped

def ket_shape(ops):
    """(qubits, params, gates) counted exactly as QSTAR does."""
    wires = [int(x) for op in ops for x in op.wires]
    q = max(wires) + 1 if wires else 0
    p = sum(KET_TRAINABLE[op.name.lower()] for op in ops if len(op.parameters) > 0 and op.name.lower() in KET_TRAINABLE)
    return q, p, len(ops)

def ket_synthetic_library(n=200, seed=5):
    """SMOKE only: random 8-qubit circuits in the same record format (no PennyLane, no download)."""
    rs = np.random.RandomState(seed)
    H = np.array([[1, 1], [1, -1]]) / math.sqrt(2)
    CNOT = np.eye(4)[[0, 1, 3, 2]]; CZ = np.diag([1, 1, 1, -1])
    lib = {}
    for cid in range(n):
        ser = []
        for _ in range(int(rs.randint(8, 40))):
            r = rs.rand()
            if r < 0.5:
                ser.append(dict(kind="train", gate=str(rs.choice(list(KET_TRAINABLE))), wires=[int(rs.randint(8))]))
            else:
                a, b = (int(x) for x in rs.choice(8, 2, replace=False))
                U, ws = [(H, [a]), (CNOT, [a, b]), (CZ, [a, b])][int(rs.randint(3))]
                ser.append(dict(kind="fixed", name="g", wires=ws, U_re=np.real(U).tolist(), U_im=np.imag(U).tolist()))
        lib[cid] = dict(ser=ser, q=8, p=ket_count(ser), g=len(ser))
    return lib

def check_ket_against_pennylane(qml, raw_by_id, ser_by_id):
    """QSTAR's own circuit code (analytic) vs this simulator, random inputs in (-1, 1) and random weights."""
    rs = np.random.RandomState(321); worst = 0.0
    for cid, ops in raw_by_id.items():
        npar = ket_count(ser_by_id[cid])
        dev = qml.device("default.qubit", wires=8)
        @qml.qnode(dev)
        def c(inputs, weights):
            qml.AngleEmbedding(inputs, wires=range(8), rotation="Y")
            k = 0
            for op in ops:
                name = op.name.lower()
                if len(op.parameters) > 0 and name in ["u2", "ry", "u1", "rz", "rx"]:
                    wires = list(op.wires)
                    if name == "u2": qml.U2(weights[k], weights[k + 1], wires=wires); k += 2
                    elif name == "ry": qml.RY(weights[k], wires=wires); k += 1
                    elif name == "rx": qml.RX(weights[k], wires=wires); k += 1
                    else: qml.RZ(weights[k], wires=wires); k += 1
                else:
                    try: qml.apply(op)
                    except Exception: pass
            return [qml.expval(qml.PauliZ(i)) for i in range(8)]
        x = rs.uniform(-1, 1, size=(2, 8)); w = rs.uniform(0, 2 * np.pi, size=npar)
        ref = np.array([np.array(c(xi, w)) for xi in x])
        sim = QSim.get(8)
        mine = sim.expz(ket_circuit(sim, embed_y(sim, torch.tensor(x, dtype=torch.float32)), ket_to_torch(ser_by_id[cid]),
                                    torch.tensor(w, dtype=torch.float32))).numpy()
        worst = max(worst, float(np.abs(ref - mine).max()))
    return worst

def ket_library():
    """Load KetGPT (PennyLane dataset 'ketgpt', ~480 MB, downloaded on Kaggle only), check #160/#180 against the
    published counts, pick each seed's candidate pool, check every used circuit against PennyLane, and save the
    used circuits to results/ketgpt_circuits.json (so a resumed run needs no download)."""
    path = os.path.join(OUT, "ketgpt_circuits.json")
    if os.path.exists(path):
        d = json.load(open(path)); log(f"KetGPT circuits loaded from {path}")
        if not SMOKE and "synthetic" in d["info"]["source"]:
            raise RuntimeError("STOP: ketgpt_circuits.json comes from a smoke run")
        missing = [s for s in SEEDS if str(s) not in d["pool_ids"]]
        if missing: raise RuntimeError(f"STOP: ketgpt_circuits.json has no pool for seeds {missing}")
        return d
    info = {}
    if SMOKE:
        lib = ket_synthetic_library()
        eligible = [c for c, v in lib.items() if KET_FILTER["p_min"] <= v["p"] <= KET_FILTER["p_max"]]
        info.update(source="synthetic (SMOKE)", library_size=len(lib))
    else:
        import pennylane as qml
        os.makedirs(KET_DIR, exist_ok=True)
        try:
            [ds] = qml.data.load("ketgpt", folder_path=KET_DIR, attributes=["circuits"])
        except Exception as e:
            log(f"partial KetGPT load failed ({type(e).__name__}); loading the full dataset")
            [ds] = qml.data.load("ketgpt", folder_path=KET_DIR)
        circs = ds.circuits
        shapes = {i: ket_shape(c) for i, c in enumerate(circs)}
        for cid, exp in KET_EXPECTED.items():
            if shapes[cid] != exp:
                raise RuntimeError(f"STOP: KetGPT #{cid} has (qubits, params, gates) {shapes[cid]}, QSTAR reports {exp}")
        eligible = [i for i, (q, p, g) in shapes.items() if q == KET_FILTER["n_qubits"]
                    and KET_FILTER["p_min"] <= p <= KET_FILTER["p_max"] and g <= KET_FILTER["g_max"]]
        info.update(source="pennylane qml.data.load('ketgpt')", pennylane=qml.__version__, library_size=len(circs))
    info["eligible"] = len(eligible)
    if not SMOKE:
        q8 = {i: v for i, v in shapes.items() if v[0] == KET_FILTER["n_qubits"]}
        info["n_8qubit"] = len(q8)
        info["n_8qubit_params_ok"] = sum(KET_FILTER["p_min"] <= p <= KET_FILTER["p_max"] for q, p, g in q8.values())
        info["n_8qubit_gates_ok"] = sum(g <= KET_FILTER["g_max"] for q, p, g in q8.values())
        log(f"KetGPT library {len(circs)}: {info['n_8qubit']} with 8 qubits, {info['n_8qubit_params_ok']} of them with "
            f"{KET_FILTER['p_min']}-{KET_FILTER['p_max']} params, {info['n_8qubit_gates_ok']} with <= {KET_FILTER['g_max']} gates; "
            f"eligible {len(eligible)}: {sorted(eligible)[:50]}")
    pool_ids = {}
    others = [c for c in eligible if c not in KET_IDS]
    need = N_KET_POOL - len(KET_IDS)
    take = min(need, len(others))      # fix 17 Dec 2026: the real library has fewer eligible circuits than planned
    info.update(pool_others_planned=need, pool_others_used=take, pool_others_available=len(others))
    if take < need:
        log(f"DEVIATION: only {len(others)} eligible circuits besides #160/#180 (planned {need}); "
            f"every seed's pool uses all of them: {sorted(others)}")
    for s in SEEDS:
        rs = np.random.RandomState(60000 + s)
        picks = rs.choice(others, take, replace=False) if take else []
        pool_ids[str(s)] = KET_IDS + [int(c) for c in picks]
    used = sorted({c for v in pool_ids.values() for c in v})
    circuits, dropped_all = {}, {}
    if SMOKE:
        for c in used: circuits[str(c)] = lib[c]
    else:
        raw = {c: circs[c] for c in used}
        for c in used:
            ser, dropped = ket_serialize(raw[c], qml)
            q, p, g = shapes[c]
            if ket_count(ser) != p: raise RuntimeError(f"STOP: KetGPT #{c} parameter count mismatch")
            circuits[str(c)] = dict(ser=ser, q=q, p=p, g=g, op_names=[op.name for op in raw[c]])
            if dropped: dropped_all[str(c)] = dropped
        worst = check_ket_against_pennylane(qml, raw, {c: circuits[str(c)]["ser"] for c in used})
        info["pennylane_ket_max_diff"] = worst
        log(f"KetGPT check vs PennyLane ({len(used)} circuits): max |diff| = {worst:.2e}")
        if worst > 1e-4:
            raise RuntimeError("STOP: KetGPT circuits disagree with PennyLane")
    info["dropped_ops"] = dropped_all
    for c in KET_IDS:
        v = circuits[str(c)]; log(f"KetGPT #{c}: qubits {v['q']}, params {v['p']}, gates {v['g']}, ops {v.get('op_names', '')}")
    d = dict(info=info, pool_ids=pool_ids, circuits=circuits)
    json.dump(d, open(path, "w"))
    log(f"KetGPT: library {info['library_size']}, eligible {info['eligible']}, used {len(used)}")
    return d

class QSCompression(nn.Module):
    def __init__(self, d=D): super().__init__(); self.net = nn.Sequential(nn.Linear(512, d), nn.Tanh())
    def forward(self, z): return self.net(z)

class QSMLPHead(nn.Module):
    def __init__(self, d=D, hidden=8, c=N_CLASSES):
        super().__init__(); self.net = nn.Sequential(nn.Linear(d, hidden), nn.Tanh(), nn.Linear(hidden, c))
    def forward(self, h): return self.net(h)

def shot_expz(psi, shots, gen=None):
    """Finite-shot Pauli-Z estimates as on a shots=S device: S joint 8-qubit bitstrings per sample,
    so the 8 estimates share the same shots (as in PennyLane default.qubit(shots=100))."""
    sim = QSim.get(8)
    pr = (psi.real ** 2 + psi.imag ** 2).clamp_min(0)
    idx = torch.multinomial(pr / pr.sum(1, keepdim=True), int(shots), replacement=True, generator=gen)  # (B, S)
    return sim.zsign[idx].mean(1)                                                                         # (B, 8)

class KetHead(nn.Module):
    def __init__(self, ser, c=N_CLASSES, train_shots=0):
        super().__init__()
        self.ops = ket_to_torch(ser); self.train_shots = train_shots
        self.w = nn.Parameter(torch.rand(ket_count(ser)) * 2 * math.pi)   # TorchLayer default U(0, 2pi)
        self.readout = nn.Linear(8, c)
    def state(self, h):
        sim = QSim.get(8)
        return ket_circuit(sim, embed_y(sim, h), self.ops, self.w)
    def measure(self, h):
        psi = self.state(h); m = QSim.get(8).expz(psi)
        if self.training and self.train_shots:   # sensitivity arm: 100-shot noise in the forward pass (straight-through)
            m = m + (shot_expz(psi.detach(), self.train_shots) - m).detach()
        return m
    def forward(self, h): return self.readout(self.measure(h))

def train_qs(model, Ztr, ytr, Zva, yva, epochs, seed, bs=QS_BS, lr=1e-3, wd=QS_WD):
    """QSTAR's training: Adam with weight decay, batch 16, keep the epoch with the best validation accuracy."""
    torch.manual_seed(seed); g = torch.Generator().manual_seed(seed)
    opt = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=wd)
    t0, n, hist = time.time(), len(ytr), []
    best, best_ep, best_state = -1.0, 0, None
    for ep in range(epochs):
        model.train(); perm = torch.randperm(n, generator=g); tot = 0.0
        for i in range(0, n, bs):
            b = perm[i:i + bs]
            opt.zero_grad(); loss = F.cross_entropy(model(Ztr[b]), ytr[b]); loss.backward(); opt.step()
            tot += loss.item() * len(b)
        va = float((logits_of(model, Zva).argmax(1) == yva).float().mean() * 100)
        hist.append((round(tot / n, 4), round(va, 2)))
        if va > best or best_state is None: best, best_ep, best_state = va, ep + 1, copy.deepcopy(model.state_dict())
    model.load_state_dict(best_state)
    return time.time() - t0, hist, best_ep

@torch.no_grad()
def ket_probs(model, Z, shots=0, gen=None, bs=2048):
    """Class probabilities; with shots > 0 each Pauli-Z expectation is replaced by its finite-shot estimate."""
    model.eval(); out = []
    for i in range(0, len(Z), bs):
        h = model.compress(Z[i:i + bs])
        m = shot_expz(model.head.state(h), shots, gen) if shots else model.head.measure(h)
        out.append(model.head.readout(m))
    return F.softmax(torch.cat(out), 1).numpy()

def run_qstar_arm(s, Ztr, ytr, Zva, yva, Zte, y_np, ket):
    """Primary arm. Same data split as the rest of the seed; routing by the QSTAR-protocol Linear head."""
    log(f"  -- QSTAR v2 protocol arm, seed {s}")
    rows, rrows, preds = [], [], {}
    mseed = s * 10000 + 5000
    yte = torch.as_tensor(y_np)

    def fit(name, model, extra=None):
        nonlocal mseed
        mseed += 1
        t, hist, best_ep = train_qs(model, Ztr, ytr, Zva, yva, QS_EPOCHS, mseed)
        va = float((logits_of(model, Zva).argmax(1) == yva).float().mean() * 100)
        r = dict(seed=s, model=name, trainable_params=n_trainable(model),
                 head_params=sum(p.numel() for p in model.head.parameters()), best_epoch=best_ep,
                 val_acc=va, train_s=t, history=json.dumps(hist))
        if extra: r.update(extra)
        rows.append(r)
        return model, r

    lin, rl = fit("QS-Linear", FullModel(LinearHead(), compress=QSCompression()))
    p_lin = F.softmax(logits_of(lin, Zte), 1).numpy()
    rl["test_acc"], rl["f1"], rl["auc"] = metrics(y_np, p_lin)
    mlp, rm = fit("QS-MLP8", FullModel(QSMLPHead(), compress=QSCompression()))
    p_mlp = F.softmax(logits_of(mlp, Zte), 1).numpy()
    rm["test_acc"], rm["f1"], rm["auc"] = metrics(y_np, p_mlp)
    log(f"  QS-Linear test {rl['test_acc']:.2f}   QS-MLP8 test {rm['test_acc']:.2f}  ({rl['train_s']:.0f}s, {rm['train_s']:.0f}s)")

    gen = torch.Generator().manual_seed(9000 + s)
    def evaluate(name, model, r):
        p_exact = ket_probs(model, Zte)
        reps = [ket_probs(model, Zte, QS_SHOTS, gen) for _ in range(QS_SHOT_REPS)]
        r["test_acc_exact"], _, _ = metrics(y_np, p_exact)
        r["test_acc"], r["f1"], r["auc"] = metrics(y_np, reps[0])
        r["test_acc_shots_mean5"] = float(np.mean([(p.argmax(1) == y_np).mean() * 100 for p in reps]))
        log(f"  {name:<24} val {r['val_acc']:6.2f}  test@100 {r['test_acc']:6.2f}  exact {r['test_acc_exact']:6.2f}  ({r['train_s']:.0f}s)")
        return p_exact, reps

    kprob, pool = {}, ket["pool_ids"][str(s)]
    for cid in pool:
        v = ket["circuits"][str(cid)]
        m, r = fit(f"KetGPT-{cid}", FullModel(KetHead(v["ser"]), compress=QSCompression()),
                   dict(ket_id=cid, n_qparams=v["p"], n_gates=v["g"], in_pool=1))
        kprob[cid] = evaluate(f"KetGPT-{cid}", m, r)
    vs = max(pool, key=lambda c: (next(r["val_acc"] for r in rows if r.get("ket_id") == c and r["model"] == f"KetGPT-{c}"), -c))
    ts = max(pool, key=lambda c: (next(r["test_acc"] for r in rows if r.get("ket_id") == c and r["model"] == f"KetGPT-{c}"), -c))
    for r in rows:
        if r.get("in_pool") == 1:
            r["selected_val"] = int(r["ket_id"] == vs); r["selected_test"] = int(r["ket_id"] == ts)
    m, r = fit("KetGPT-160-shottrain", FullModel(KetHead(ket["circuits"]["160"]["ser"], train_shots=QS_SHOTS), compress=QSCompression()),
               dict(ket_id=160, n_qparams=ket["circuits"]["160"]["p"], n_gates=ket["circuits"]["160"]["g"], in_pool=0))
    kprob["160st"] = evaluate("KetGPT-160-shottrain", m, r)
    log(f"  KetGPT pool {pool}: validation picks #{vs}, test would pick #{ts}")

    fbs = {"QS-MLP8": (p_mlp.argmax(1), None),
           "KetGPT-160@100": (kprob[160][1][0].argmax(1), [p.argmax(1) for p in kprob[160][1]]),
           "KetGPT-160@exact": (kprob[160][0].argmax(1), None),
           "KetGPT-180@100": (kprob[180][1][0].argmax(1), [p.argmax(1) for p in kprob[180][1]]),
           "KetGPT-valsel@100": (kprob[vs][1][0].argmax(1), [p.argmax(1) for p in kprob[vs][1]]),
           "KetGPT-160-shottrain@100": (kprob["160st"][1][0].argmax(1), [p.argmax(1) for p in kprob["160st"][1]])}
    prim_pred, conf = p_lin.argmax(1), p_lin.max(1)
    for subset, idx in [("all10000", np.arange(len(y_np))), ("first1000", np.arange(min(1000, len(y_np))))]:
        for tau in TAUS:
            mask = conf[idx] < tau
            for fb, (fp, reps) in fbs.items():
                r, final = route_eval(mask, prim_pred[idx], fp[idx], y_np[idx])
                r.update(seed=s, subset=subset, fallback=fb, tau=tau, val_selected=vs if fb == "KetGPT-valsel@100" else -1)
                if reps is not None:
                    ev = [route_eval(mask, prim_pred[idx], rp[idx], y_np[idx])[0] for rp in reps]
                    r["low_acc_mean5"] = float(np.mean([e["low_acc"] for e in ev]))
                    r["full_acc_mean5"] = float(np.mean([e["full_acc"] for e in ev]))
                rrows.append(r)
                if subset == "all10000": preds[f"qs|{fb}|{tau}"] = final.astype(np.int8)
    for name, fp in [("QS-Linear", prim_pred), ("QS-MLP8", p_mlp.argmax(1))] + [(k, v[0]) for k, v in fbs.items() if k.startswith("KetGPT")]:
        preds[f"qs|{name}"] = np.asarray(fp).astype(np.int8)
    np.savez_compressed(os.path.join(OUT, f"preds_qs_seed{s}.npz"), y=y_np.astype(np.int8), primary_conf=conf.astype(np.float32),
                        names=np.array(list(preds.keys())), preds=np.stack(list(preds.values())))
    return rows, rrows   # written by run_seed with the other CSVs, just before the seed is marked done

# %% [markdown]
# ## Data and frozen-backbone features (extracted once, cached)

# %%
IMNET_MEAN, IMNET_STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]

def get_backbone():
    import torchvision
    from torchvision.models import resnet18, ResNet18_Weights
    bb = resnet18(weights=None if SMOKE else ResNet18_Weights.IMAGENET1K_V1)
    bb.fc = nn.Identity(); bb.eval().to(DEV_BACKBONE)
    for p in bb.parameters(): p.requires_grad = False
    return bb

def fmnist_datasets():
    import torchvision
    from torchvision import transforms
    tf = transforms.Compose([transforms.Resize((224, 224)), transforms.ToTensor(),
                             transforms.Lambda(lambda x: x.repeat(3, 1, 1)),
                             transforms.Normalize(IMNET_MEAN, IMNET_STD)])
    if SMOKE:
        g = torch.Generator().manual_seed(0)
        class Fake(torch.utils.data.Dataset):
            def __init__(self, n, s):
                gg = torch.Generator().manual_seed(s)
                self.y = torch.randint(0, 10, (n,), generator=gg)
                self.x = torch.rand(n, 1, 28, 28, generator=gg) * 0.3
                for i in range(n):  # class-dependent stripe so the task is learnable
                    c = int(self.y[i]); self.x[i, 0, 2 * c:2 * c + 3, :] += 0.7
                self.targets = self.y
            def __len__(self): return len(self.y)
            def __getitem__(self, i):
                x = F.interpolate(self.x[i:i + 1], size=(224, 224), mode="bilinear")[0].repeat(3, 1, 1)
                return (x - 0.45) / 0.226, int(self.y[i])
        return Fake(1200, 1), Fake(300, 2)
    tr = torchvision.datasets.FashionMNIST(DATA, train=True, download=True, transform=tf)
    te = torchvision.datasets.FashionMNIST(DATA, train=False, download=True, transform=tf)
    return tr, te

@torch.no_grad()
def extract(bb, ds, idx, bs=128):
    sub = torch.utils.data.Subset(ds, list(map(int, idx)))
    dl = torch.utils.data.DataLoader(sub, batch_size=bs, shuffle=False, num_workers=2 if ON_KAGGLE else 0)
    Zs, ys = [], []
    for i, (x, y) in enumerate(dl):
        Zs.append(bb(x.to(DEV_BACKBONE)).float().cpu()); ys.append(torch.as_tensor(y))
        if i % 20 == 0: log(f"  extract {i * bs}/{len(sub)}")
    return torch.cat(Zs), torch.cat(ys)

def stratified_pick(labels, n, rs):
    labels = np.asarray(labels); classes = np.unique(labels)
    per = {c: np.where(labels == c)[0] for c in classes}
    out = []
    for c in classes:
        k = int(round(n * len(per[c]) / len(labels)))
        out.extend(rs.choice(per[c], size=min(k, len(per[c])), replace=False))
    out = np.array(out)
    if len(out) > n: out = rs.choice(out, n, replace=False)
    return np.sort(out)

def load_features():
    path = os.path.join(OUT, "features.pt")
    tr, te = fmnist_datasets()
    if os.path.exists(path):
        f = torch.load(path); log("features loaded from cache"); return f, tr, te
    torch.set_num_threads(N_THREADS_MAX)
    bb = get_backbone()
    ytr = np.asarray(tr.targets)
    pool = stratified_pick(ytr, N_POOL_TRAIN, np.random.RandomState(2026))
    te_idx = np.arange(len(te))
    log(f"extracting {len(pool)} train-pool + {len(te_idx)} test features on {DEV_BACKBONE}")
    Ztr, ytr_t = extract(bb, tr, pool); Zte, yte_t = extract(bb, te, te_idx)
    f = dict(Ztr=Ztr, ytr=ytr_t, pool_idx=torch.tensor(pool), Zte=Zte, yte=yte_t)
    torch.save(f, path)
    torch.set_num_threads(1)
    return f, tr, te

# %% [markdown]
# ## Routing, calibration, statistics helpers

# %%
def fit_temperature(logits, y):
    logT = torch.zeros(1, requires_grad=True)
    opt = torch.optim.LBFGS([logT], lr=0.1, max_iter=200)
    def closure():
        opt.zero_grad(); l = F.cross_entropy(logits / logT.exp(), y); l.backward(); return l
    opt.step(closure)
    return float(logT.exp())

def ece(probs, y, bins=15):
    conf = probs.max(1); pred = probs.argmax(1); acc = (pred == y)
    edges = np.linspace(0, 1, bins + 1); e = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any(): e += m.mean() * abs(acc[m].mean() - conf[m].mean())
    return float(e)

def brier(probs, y):
    oh = np.eye(probs.shape[1])[y]
    return float(((probs - oh) ** 2).mean())

def nll(probs, y): return float(-np.log(np.clip(probs[np.arange(len(y)), y], 1e-12, 1)).mean())

def entropy(p): return -(p * np.log(np.clip(p, 1e-12, 1))).sum(1) / np.log(p.shape[1])

def route_eval(mask, prim_pred, fb_pred, y):
    from sklearn.metrics import f1_score
    final = prim_pred.copy(); final[mask] = fb_pred[mask]
    low_acc = (fb_pred[mask] == y[mask]).mean() * 100 if mask.any() else float("nan")
    low_f1 = f1_score(y[mask], fb_pred[mask], average="macro") if mask.any() else float("nan")
    prim_low = (prim_pred[mask] == y[mask]).mean() * 100 if mask.any() else float("nan")
    return dict(routed_pct=mask.mean() * 100, low_acc=low_acc, low_f1=low_f1, primary_low_acc=prim_low,
                full_acc=(final == y).mean() * 100, full_f1=f1_score(y, final, average="macro")), final

def mcnemar(a_correct, b_correct):
    b = int(np.sum(a_correct & ~b_correct)); c = int(np.sum(~a_correct & b_correct))
    if b + c == 0: return 0.0, 1.0, b, c
    chi2 = (abs(b - c) - 1) ** 2 / (b + c)
    return float(chi2), float(stats.chi2.sf(chi2, 1)), b, c

def append_csv(rows, name):
    if not rows: return
    p = os.path.join(OUT, name); df = pd.DataFrame(rows)
    df.to_csv(p, mode="a", header=not os.path.exists(p), index=False)

def done_seeds():
    p = os.path.join(OUT, "seeds_done.json")
    return set(json.load(open(p))) if os.path.exists(p) else set()

def mark_done(s):
    d = done_seeds(); d.add(s); json.dump(sorted(d), open(os.path.join(OUT, "seeds_done.json"), "w"))

def topo_store():
    p = os.path.join(OUT, "candidates.json")
    return json.load(open(p)) if os.path.exists(p) else {}

def save_topo(store): json.dump(store, open(os.path.join(OUT, "candidates.json"), "w"))

# %% [markdown]
# ## One seed

# %%
def run_seed(s, feats):
    log(f"===== seed {s} =====")
    seed_all(s)
    rs = np.random.RandomState(1000 + s)
    ypool = feats["ytr"].numpy()
    draw = stratified_pick(ypool, N_DRAW, rs)
    from sklearn.model_selection import train_test_split
    tr_i, va_i = train_test_split(draw, test_size=VAL_FRAC, random_state=s, stratify=ypool[draw])
    Ztr, ytr = feats["Ztr"][tr_i], feats["ytr"][tr_i]
    Zva, yva = feats["Ztr"][va_i], feats["ytr"][va_i]
    Zte, yte = feats["Zte"], feats["yte"]; y_np = yte.numpy()
    qs_rows, qs_rrows = run_qstar_arm(s, Ztr, ytr, Zva, yva, Zte, y_np, KET)   # primary arm (QSTAR v2 protocol)
    rows, preds, models, mseed = [], {}, {}, s * 10000

    def fit(name, family, model, epochs, extra=None):
        nonlocal mseed
        mseed += 1
        t, losses = train(model, Ztr, ytr, epochs, mseed)
        pv = F.softmax(logits_of(model, Zva), 1).numpy(); pt = F.softmax(logits_of(model, Zte), 1).numpy()
        va = (pv.argmax(1) == yva.numpy()).mean() * 100
        acc, f1, auc = metrics(y_np, pt)
        r = dict(seed=s, model=name, family=family, epochs=epochs, trainable_params=n_trainable(model),
                 val_acc=va, test_acc=acc, f1=f1, auc=auc, train_s=t, final_loss=losses[-1],
                 losses=json.dumps([round(x, 4) for x in losses]))
        if extra: r.update(extra)
        rows.append(r); preds[name] = pt.argmax(1).astype(np.int8); models[name] = model
        log(f"  {name:<22} val {va:6.2f}  test {acc:6.2f}  ({t:.0f}s)")
        return model, pt

    lin, p_lin = fit("Linear", "classical", FullModel(LinearHead()), EPOCHS_C)
    fit("MLP-16", "classical", FullModel(MLPHead(hidden=16)), EPOCHS_C)
    for q, L in QTL_GRID:
        fit(f"QTL-q{q}-L{L}", "qtl", FullModel(SELHead(q, L), d=q), EPOCHS_Q, dict(n_qubits=q, depth=L, n_qparams=L * q * 3))

    store = topo_store()
    sel = {}
    for regime, (pmin, pmax, gmax) in {"main": (20, 80, 150), "compact": (5, 25, 30)}.items():
        cands = generate_candidates(N_CAND, 8, pmin, pmax, gmax, seed=50000 + 100 * s + (0 if regime == "main" else 1))
        res = []
        for i, c in enumerate(cands):
            m, pt = fit(f"AutoQ-{regime}-{i}", f"autoq_{regime}", FullModel(AutoQHead(8, c["seq"], c["n_qparams"])), EPOCHS_Q,
                        dict(n_qubits=8, n_qparams=c["n_qparams"], n_gates=c["n_gates"], cand=i))
            res.append((rows[-1]["val_acc"], rows[-1]["test_acc"], i, m, pt))
        bv = max(res, key=lambda r: (r[0], -r[2])); bt = max(res, key=lambda r: (r[1], -r[2]))
        sel[regime] = dict(model=bv[3], probs=bv[4], cand=bv[2], topo=cands[bv[2]],
                           val_sel_test=bv[1], test_sel_test=bt[1], test_sel_cand=bt[2])
        for r in rows:
            if r["model"].startswith(f"AutoQ-{regime}-"):
                r["selected_val"] = int(r.get("cand") == bv[2]); r["selected_test"] = int(r.get("cand") == bt[2])
        store.setdefault(str(s), {})[regime] = dict(cands=cands, selected_val=bv[2], selected_test=bt[2])
    save_topo(store)
    preds["AutoQ-main-sel"] = sel["main"]["probs"].argmax(1).astype(np.int8)
    preds["AutoQ-compact-sel"] = sel["compact"]["probs"].argmax(1).astype(np.int8)

    # parameter-matched MLP fallback
    target = n_trainable(sel["main"]["model"])
    hid = min(range(1, 64), key=lambda h: abs(n_trainable(FullModel(MLPHead(hidden=h))) - target))
    mm, p_mm = fit("MLP-matched", "classical", FullModel(MLPHead(hidden=hid)), EPOCHS_C, dict(hidden=hid, matched_to=target))

    # calibration of the primary (Linear)
    lv = logits_of(lin, Zva); lt = logits_of(lin, Zte)
    T = fit_temperature(lv, yva)
    p_raw = F.softmax(lt, 1).numpy(); p_cal = F.softmax(lt / T, 1).numpy()
    cal = dict(seed=s, T=T, ece_raw=ece(p_raw, y_np), ece_cal=ece(p_cal, y_np), brier_raw=brier(p_raw, y_np),
               brier_cal=brier(p_cal, y_np), nll_raw=nll(p_raw, y_np), nll_cal=nll(p_cal, y_np))
    log(f"  calibration T={T:.3f} ECE {cal['ece_raw']:.4f}->{cal['ece_cal']:.4f}")

    # routing
    prim_pred = p_raw.argmax(1)
    fbs = {"MLP-matched": p_mm.argmax(1), "AutoQ-main": sel["main"]["probs"].argmax(1),
           "AutoQ-compact": sel["compact"]["probs"].argmax(1)}
    rrows = []
    for tau in TAUS:
        m_raw = p_raw.max(1) < tau
        m_cal = p_cal.max(1) < tau
        k = int(m_raw.sum()); m_ent = np.zeros_like(m_raw)
        if k > 0: m_ent[np.argsort(-entropy(p_raw), kind="stable")[:k]] = True
        for crit, mask in [("softmax-raw", m_raw), ("softmax-calibrated", m_cal), ("entropy-matched", m_ent)]:
            for fb, fp in fbs.items():
                r, final = route_eval(mask, prim_pred, fp, y_np)
                r.update(seed=s, criterion=crit, fallback=fb, tau=tau); rrows.append(r)
                preds[f"route|{crit}|{fb}|{tau}"] = final.astype(np.int8)

    # fixed topology (seed-0 selection) retrained on this seed
    frows = []
    for regime in ("main", "compact"):
        topo = store["0"][regime]["cands"][store["0"][regime]["selected_val"]]
        for ep in (EPOCHS_Q, EPOCHS_Q_EQUAL):
            name = f"Fixed-AutoQ-{regime}-ep{ep}"
            m, pt = fit(name, f"fixed_{regime}", FullModel(AutoQHead(8, topo["seq"], topo["n_qparams"])), ep,
                        dict(n_qubits=8, n_qparams=topo["n_qparams"], n_gates=topo["n_gates"]))
            frows.append(dict(seed=s, model=name, regime=regime, epochs=ep, test_acc=rows[-1]["test_acc"], val_acc=rows[-1]["val_acc"]))

    # shot noise on the val-selected AutoQ-main
    srows = []
    qm = sel["main"]["model"]; qm.eval()
    with torch.no_grad():
        mvals = torch.cat([qm.head.measure(qm.compress(Zte[i:i + 2048])) for i in range(0, len(Zte), 2048)])
        exact = (qm.head.readout(mvals).argmax(1).numpy() == y_np).mean() * 100
        gen = torch.Generator().manual_seed(777 + s)
        pr = ((1 + mvals) / 2).clamp(0, 1)
        for S in SHOTS:
            for rep in range(SHOT_REPS):
                cnt = torch.binomial(torch.full_like(pr, float(S)), pr, generator=gen)
                acc = (qm.head.readout(2 * cnt / S - 1).argmax(1).numpy() == y_np).mean() * 100
                srows.append(dict(seed=s, shots=S, rep=rep, acc=acc, exact_acc=exact))
        srows.append(dict(seed=s, shots=-1, rep=0, acc=exact, exact_acc=exact))

    # selection-bias record
    for regime in ("main", "compact"):
        rows.append(dict(seed=s, model=f"selection-{regime}", family="selection", val_sel_cand=sel[regime]["cand"],
                         test_sel_cand=sel[regime]["test_sel_cand"], val_sel_test_acc=sel[regime]["val_sel_test"],
                         test_sel_test_acc=sel[regime]["test_sel_test"]))

    append_csv(qs_rows, "qs_models.csv"); append_csv(qs_rrows, "qs_routing.csv")
    append_csv(rows, "models.csv"); append_csv(rrows, "routing.csv"); append_csv([cal], "calibration.csv")
    append_csv(frows, "fixed_topology.csv"); append_csv(srows, "shots.csv")
    np.savez_compressed(os.path.join(OUT, f"preds_seed{s}.npz"), y=y_np.astype(np.int8),
                        primary_conf_raw=p_raw.max(1).astype(np.float32), primary_conf_cal=p_cal.max(1).astype(np.float32),
                        names=np.array(list(preds.keys())), preds=np.stack(list(preds.values())))
    if s in SHAP_SEEDS:
        try:
            run_shap(s, models, sel, lin, Ztr, ytr, Zte)
        except Exception:
            log("SHAP failed:\n" + traceback.format_exc())
    if s == SEEDS[0]:
        torch.save({"linear_state": lin.state_dict(), "primary_conf_raw": p_raw.max(1)}, os.path.join(OUT, "seed0_primary.pt"))
    mark_done(s)
    log(f"seed {s} finished")

# %% [markdown]
# ## SHAP (exact Shapley over the 8 bottleneck dimensions)

# %%
def exact_shap(f, X, bg, target):
    """f: (N,d)->probs (N,C). X (m,d), bg (b,d), target (m,) class ids. Interventional exact Shapley."""
    d = X.shape[1]
    masks = torch.tensor(list(itertools.product([0, 1], repeat=d)), dtype=torch.bool)  # (2^d, d)
    sizes = masks.sum(1)
    fact = [math.factorial(k) for k in range(d + 1)]
    phi = torch.zeros(X.shape[0], d)
    for j in range(X.shape[0]):
        x = X[j]
        inp = torch.where(masks[:, None, :], x[None, None, :], bg[None, :, :])  # (2^d, b, d)
        with torch.no_grad():
            v = f(inp.reshape(-1, d))[:, target[j]].reshape(len(masks), -1).mean(1)  # (2^d,)
        for i in range(d):
            without = ~masks[:, i]
            idx_wo = torch.nonzero(without).squeeze(1)
            idx_w = idx_wo + (1 << (d - 1 - i))  # set bit i (itertools.product: first dim is MSB)
            k = sizes[idx_wo]
            w = torch.tensor([fact[int(kk)] * fact[d - int(kk) - 1] / fact[d] for kk in k])
            phi[j, i] = (w * (v[idx_w] - v[idx_wo])).sum()
    return phi

def run_shap(s, models, sel, lin, Ztr, ytr, Zte):
    rs = np.random.RandomState(9000 + s)
    bg_i = rs.choice(len(Ztr), 50, replace=False); ex_i = rs.choice(len(Zte), 20 if SMOKE else 100, replace=False)
    rows = []
    def head_fn(m): return lambda h: F.softmax(m.head(h), 1)
    # own bottleneck: within-model summaries only
    for name, m in [("Linear", lin), ("MLP-16", models["MLP-16"]), ("AutoQ-main", sel["main"]["model"])]:
        m.eval()
        with torch.no_grad():
            Hbg = m.compress(Ztr[bg_i]); Hex = m.compress(Zte[ex_i]); Hall = m.compress(Zte)
            tgt = m.head(Hex).argmax(1)
        phi = exact_shap(head_fn(m), Hex, Hbg, tgt).abs().mean(0).numpy()
        dead = (Hall.max(0).values <= 0).numpy()
        for i in range(D):
            rows.append(dict(seed=s, setting="own", model=name, dim=i, mean_abs_shap=phi[i], dead_unit=int(dead[i])))
    # shared bottleneck: freeze the Linear model's compression, train heads on it
    comp = lin.compress
    for p in comp.parameters(): p.requires_grad = False
    shared = {"Linear": lin}
    topo = sel["main"]["topo"]
    for name, head in [("MLP-16", MLPHead(hidden=16)), ("AutoQ-main", AutoQHead(8, topo["seq"], topo["n_qparams"]))]:
        m = FullModel(head, compress=comp)
        train(m, Ztr, ytr, EPOCHS_C if name == "MLP-16" else EPOCHS_Q, 70000 + s)
        shared[name] = m
    with torch.no_grad():
        Hbg = comp(Ztr[bg_i]); Hex = comp(Zte[ex_i])
    imp = {}
    for name, m in shared.items():
        m.eval()
        with torch.no_grad():
            tgt = m.head(Hex).argmax(1)
            acc = (logits_of(m, Zte).argmax(1).numpy() == FEATS["yte"].numpy()).mean() * 100
        imp[name] = exact_shap(head_fn(m), Hex, Hbg, tgt).abs().mean(0).numpy()
        for i in range(D):
            rows.append(dict(seed=s, setting="shared", model=name, dim=i, mean_abs_shap=imp[name][i], test_acc=acc))
    for p in comp.parameters(): p.requires_grad = True
    append_csv(rows, "shap.csv")
    log(f"  SHAP seed {s} done")

# %% [markdown]
# ## Grad-CAM (seed 0 primary) and Ants & Bees

# %%
def run_gradcam(feats, te_ds):
    st = torch.load(os.path.join(OUT, "seed0_primary.pt"), weights_only=False)
    lin = FullModel(LinearHead()); lin.load_state_dict(st["linear_state"]); lin.eval()
    conf = st["primary_conf_raw"]; order = np.argsort(conf)
    k = 10 if SMOKE else 100
    low, high = order[:k], order[-k:]
    torch.set_num_threads(N_THREADS_MAX)
    bb = get_backbone(); bb.to(DEV_BACKBONE); lin.to(DEV_BACKBONE)
    acts = {}
    h = bb.layer4.register_forward_hook(lambda m, i, o: acts.__setitem__("a", o))
    def cam_of(idx):
        x, _ = te_ds[int(idx)]
        x = x[None].to(DEV_BACKBONE).requires_grad_(True)
        z = bb(x); a = acts["a"]; a.retain_grad()
        out = lin(z); out[0, out.argmax()].backward()
        w = a.grad.mean((2, 3), keepdim=True)
        cam = F.relu((w * a).sum(1, keepdim=True))
        cam = F.interpolate(cam, size=(224, 224), mode="bilinear")[0, 0].detach().cpu().numpy()
        return cam, x.detach().cpu()[0, 0].numpy()
    rows, ex = [], {"low_img": [], "low_cam": [], "high_img": [], "high_cam": [], "low_idx": low[:6], "high_idx": high[-6:]}
    for grp, ids in (("routed_low_conf", low), ("kept_high_conf", high)):
        for j, i in enumerate(ids):
            cam, img = cam_of(i)
            tot = cam.sum() + 1e-12; flat = np.sort(cam.ravel())[::-1]
            conc = flat[: len(flat) // 10].sum() / tot
            p = cam.ravel() / tot; ent = -(p[p > 0] * np.log(p[p > 0])).sum() / np.log(p.size)
            rows.append(dict(group=grp, test_idx=int(i), conf=float(conf[i]), cam_top10_share=float(conc), cam_entropy=float(ent)))
            key = "low" if grp.startswith("routed") else "high"
            if (key == "low" and j < 6) or (key == "high" and j >= len(ids) - 6):
                ex[f"{key}_img"].append(img); ex[f"{key}_cam"].append(cam.astype(np.float16))
    h.remove(); torch.set_num_threads(1)
    pd.DataFrame(rows).to_csv(os.path.join(OUT, "gradcam.csv"), index=False)
    np.savez_compressed(os.path.join(OUT, "gradcam_examples.npz"), **{k: np.array(v) for k, v in ex.items()})
    log("Grad-CAM done")

def run_antsbees():
    if SMOKE:
        log("Ants & Bees skipped in smoke mode"); return
    import torchvision
    from torchvision import transforms
    root = os.path.join(DATA, "hymenoptera_data")
    if not os.path.exists(root):
        zp = os.path.join(DATA, "hymenoptera_data.zip")
        urllib.request.urlretrieve("https://download.pytorch.org/tutorial/hymenoptera_data.zip", zp)
        zipfile.ZipFile(zp).extractall(DATA)
    tf = transforms.Compose([transforms.Resize((224, 224)), transforms.ToTensor(), transforms.Normalize(IMNET_MEAN, IMNET_STD)])
    tr = torchvision.datasets.ImageFolder(os.path.join(root, "train"), transform=tf)
    va = torchvision.datasets.ImageFolder(os.path.join(root, "val"), transform=tf)
    torch.set_num_threads(N_THREADS_MAX)
    bb = get_backbone()
    Ztr, ytr = extract(bb, tr, range(len(tr))); Zva, yva = extract(bb, va, range(len(va)))
    torch.set_num_threads(1)
    topo = topo_store()["0"]["main"]; topo = topo["cands"][topo["selected_val"]]
    rows = []
    for s in AB_SEEDS:
        for name, mk, ep in [("Linear", lambda: FullModel(LinearHead(c=2)), EPOCHS_C),
                             ("MLP-16", lambda: FullModel(MLPHead(hidden=16, c=2)), EPOCHS_C),
                             ("AutoQ-main", lambda: FullModel(AutoQHead(8, topo["seq"], topo["n_qparams"], c=2)), EPOCHS_Q)]:
            m = mk(); train(m, Ztr, ytr, ep, 80000 + 10 * s + len(rows))
            p = F.softmax(logits_of(m, Zva), 1).numpy(); acc, f1, auc = metrics(yva.numpy(), p)
            rows.append(dict(seed=s, model=name, acc=acc, f1=f1, auc=auc, n_train=len(ytr), n_test=len(yva)))
            log(f"  AntsBees seed {s} {name}: {acc:.2f}")
    pd.DataFrame(rows).to_csv(os.path.join(OUT, "antsbees.csv"), index=False)

# %% [markdown]
# ## Pre-specified analysis (also runnable on its own: `python xqstar_rerun.py --analyse`)

# %%
def paired(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float); d = a - b; n = len(d)
    if n < 2 or np.allclose(d, d[0]):
        return dict(n=n, mean_diff=float(d.mean()), ci_lo=np.nan, ci_hi=np.nan, t=np.nan, p_t=1.0, p_wilcoxon=1.0, dz=np.nan)
    t, p = stats.ttest_rel(a, b); se = d.std(ddof=1) / np.sqrt(n); q = stats.t.ppf(0.975, n - 1)
    try: pw = stats.wilcoxon(a, b).pvalue
    except ValueError: pw = 1.0
    return dict(n=n, mean_diff=d.mean(), ci_lo=d.mean() - q * se, ci_hi=d.mean() + q * se, t=t, p_t=p, p_wilcoxon=pw, dz=d.mean() / d.std(ddof=1))

def tost(a, b, margin):
    """Paired two one-sided tests: is the mean difference inside (-margin, +margin)? Also the 90 % CI."""
    d = np.asarray(a, float) - np.asarray(b, float); n = len(d)
    if n < 2:
        return dict(margin=margin, ci90_lo=np.nan, ci90_hi=np.nan, p_tost=1.0)
    if d.std(ddof=1) == 0:   # every seed gives the same difference
        return dict(margin=margin, ci90_lo=d[0], ci90_hi=d[0], p_tost=0.0 if abs(d[0]) < margin else 1.0)
    se = d.std(ddof=1) / np.sqrt(n); m = d.mean(); q = stats.t.ppf(0.95, n - 1)
    p_lo = stats.t.sf((m + margin) / se, n - 1); p_hi = stats.t.cdf((m - margin) / se, n - 1)
    return dict(margin=margin, ci90_lo=m - q * se, ci90_hi=m + q * se, p_tost=float(max(p_lo, p_hi)))

def holm(p):
    p = np.asarray(p, float); adj = np.full(len(p), np.nan); ok = ~np.isnan(p)
    if ok.any(): adj[ok] = _holm(p[ok])
    return adj

def _holm(p):
    p = np.asarray(p, float); o = np.argsort(p); m = len(p); adj = np.empty(m); run = 0
    for r, i in enumerate(o):
        run = max(run, (m - r) * p[i]); adj[i] = min(1.0, run)
    return adj

def md(df, index=True):
    try: return df.to_markdown(index=index)
    except ImportError: return "```\n" + df.to_string(index=index) + "\n```"

def analyse(out=OUT):
    R = pd.read_csv(os.path.join(out, "routing.csv")); M = pd.read_csv(os.path.join(out, "models.csv"))
    FX = pd.read_csv(os.path.join(out, "fixed_topology.csv")); CAL = pd.read_csv(os.path.join(out, "calibration.csv"))
    tests = []
    def get(crit, fb, tau, col):
        d = R[(R.criterion == crit) & (R.fallback == fb) & (np.isclose(R.tau, tau))].sort_values("seed")
        return d.seed.values, d[col].values
    for col, lab in [("low_acc", "low-confidence acc"), ("full_acc", "full-system acc")]:
        for tau in TAUS:
            s1, a = get("softmax-raw", "AutoQ-main", tau, col); s2, b = get("softmax-raw", "MLP-matched", tau, col)
            assert (s1 == s2).all()
            tests.append(dict(test=f"{lab}: AutoQ-main vs MLP-matched fallback, raw, tau={tau}", **paired(a, b)))
    for tau in TAUS:
        _, a = get("softmax-calibrated", "AutoQ-main", tau, "full_acc"); _, b = get("softmax-raw", "AutoQ-main", tau, "full_acc")
        tests.append(dict(test=f"full-system acc: calibrated vs raw routing, AutoQ-main fallback, tau={tau}", **paired(a, b)))
    lin = M[M.model == "Linear"].sort_values("seed").test_acc.values
    for regime in ("main", "compact"):
        fx = FX[(FX.regime == regime) & (FX.epochs == FX[FX.regime == regime].epochs.min())].sort_values("seed").test_acc.values
        bf = stats.levene(fx, lin, center="median")
        tests.append(dict(test=f"seed SD of test acc: fixed AutoQ-{regime} vs Linear (Brown-Forsythe)", n=len(fx),
                          mean_diff=np.std(fx, ddof=1) - np.std(lin, ddof=1), sd_a=np.std(fx, ddof=1), sd_b=np.std(lin, ddof=1),
                          sd_ratio=np.std(fx, ddof=1) / max(np.std(lin, ddof=1), 1e-9), t=bf.statistic, p_t=bf.pvalue))
    T = pd.DataFrame(tests); T["p_holm"] = holm(T.p_t.values); T["significant_holm"] = T.p_holm < 0.05
    T.to_csv(os.path.join(out, "secondary_arm_tests.csv"), index=False)   # original-notebook arm: secondary since 15 Dec

    # ---- primary family (QSTAR v2 protocol arm), fixed 15 Dec 2026 ----
    Q = pd.read_csv(os.path.join(out, "qs_routing.csv")); QM = pd.read_csv(os.path.join(out, "qs_models.csv"))
    assert not Q.duplicated(["seed", "subset", "fallback", "tau"]).any(), "duplicate seed rows in qs_routing.csv"
    def qget(fb, tau, col, subset="all10000"):
        d = Q[(Q.subset == subset) & (Q.fallback == fb) & np.isclose(Q.tau, tau)].sort_values("seed")
        return d.seed.values, d[col].values
    prim = []
    for col, lab, fb in [("low_acc", "low-confidence acc", "KetGPT-160@100"), ("full_acc", "full-system acc", "KetGPT-160@100"),
                         ("low_acc", "low-confidence acc", "KetGPT-valsel@100")]:
        for tau in TAUS:
            s1, a = qget(fb, tau, col); s2, b = qget("QS-MLP8", tau, col)
            assert (s1 == s2).all()
            r = dict(test=f"{lab}: {fb} vs QS-MLP8 fallback, tau={tau}", quantity=col, **paired(a, b))
            if fb == "KetGPT-160@100": r.update(tost(a, b, EQ_MARGIN[col]))
            prim.append(r)
    PT = pd.DataFrame(prim); PT.insert(0, "id", [f"P{i + 1}" for i in range(len(PT))])
    PT["p_holm"] = holm(PT.p_t.values); PT["significant_holm"] = PT.p_holm < 0.05
    has_eq = PT.p_tost.notna() if "p_tost" in PT else pd.Series(False, index=PT.index)
    PT["p_tost_holm"] = np.nan
    if has_eq.any(): PT.loc[has_eq, "p_tost_holm"] = holm(PT.loc[has_eq, "p_tost"].values)
    def verdict(r):
        if r.significant_holm: return "replicated (quantum better)" if r.mean_diff > 0 else "contradicted (quantum worse)"
        if r.p_tost_holm == r.p_tost_holm and r.p_tost_holm < 0.05: return "equivalent within margin"
        return "inconclusive"
    PT["reading"] = PT.apply(verdict, axis=1)
    PT.to_csv(os.path.join(out, "primary_tests.csv"), index=False)

    # secondary: per-seed McNemar on the shared test set
    sec = []
    for f in sorted(os.listdir(out)):
        if not (f.startswith("preds_seed") and f.endswith(".npz")): continue
        z = np.load(os.path.join(out, f), allow_pickle=True); names = list(z["names"]); PR = z["preds"]; y = z["y"]
        s = int(f[len("preds_seed"):-4])
        for a, b in [("AutoQ-main-sel", "MLP-16"), ("AutoQ-main-sel", "Linear"), ("AutoQ-compact-sel", "Linear"),
                     ("route|softmax-raw|AutoQ-main|0.7", "route|softmax-raw|MLP-matched|0.7")]:
            if a in names and b in names:
                chi, p, nb, nc = mcnemar(PR[names.index(a)] == y, PR[names.index(b)] == y)
                sec.append(dict(seed=s, a=a, b=b, chi2=chi, p=p, a_only_correct=nb, b_only_correct=nc))
        fq = os.path.join(out, f"preds_qs_seed{s}.npz")
        if os.path.exists(fq):
            z = np.load(fq, allow_pickle=True); names = list(z["names"]); P_ = z["preds"]; y = z["y"]
            for a, b in [("qs|KetGPT-160@100", "qs|QS-MLP8"), ("qs|KetGPT-160@100", "qs|QS-Linear"),
                         ("qs|KetGPT-160@100|0.7", "qs|QS-MLP8|0.7"), ("qs|KetGPT-160@100|0.9", "qs|QS-MLP8|0.9")]:
                if a in names and b in names:
                    chi, p, nb, nc = mcnemar(P_[names.index(a)] == y, P_[names.index(b)] == y)
                    sec.append(dict(seed=s, a=a, b=b, chi2=chi, p=p, a_only_correct=nb, b_only_correct=nc))
    S = pd.DataFrame(sec); S.to_csv(os.path.join(out, "secondary_tests.csv"), index=False)

    fam = M[M.family.isin(["classical", "qtl", "autoq_main", "autoq_compact"])]
    summ = fam.groupby("model").test_acc.agg(["mean", "std", "min", "max", "count"]).sort_values("mean", ascending=False)
    selb = M[M.family == "selection"]; selb = selb.assign(bias=selb.test_sel_test_acc - selb.val_sel_test_acc)
    fxs = FX.groupby("model").test_acc.agg(["mean", "std", "min", "max", "count"])
    rt = R.groupby(["criterion", "fallback", "tau"])[["routed_pct", "low_acc", "full_acc"]].agg(["mean", "std"]).round(2)
    with open(os.path.join(out, "SUMMARY.md"), "w", encoding="utf-8") as fh:
        fh.write(f"# XQ-STAR rerun summary ({time.strftime('%Y-%m-%d %H:%M')})\n\n")
        fh.write(f"Seeds finished: {sorted(R.seed.unique().tolist())}\n\n")
        fh.write(f"## Primary tests: QSTAR v2 protocol arm (Holm over {len(PT)}; equivalence margins {EQ_MARGIN} pp)\n\n")
        fh.write(md(PT.round(4), False) + "\n\n")
        pub = {"QS-Linear": 80.8, "QS-MLP8": 80.0, "KetGPT-160": 80.2, "KetGPT-180": 76.7}
        qm = QM[QM.model.isin(list(pub))].groupby("model")[["test_acc", "test_acc_exact", "val_acc", "best_epoch"]].agg(["mean", "std"]).round(2)
        fh.write("## QSTAR-protocol heads (test = 10,000 images; QSTAR v2 Table 1, 1,000 images, 5 seeds: "
                 + ", ".join(f"{k} {v}" for k, v in pub.items()) + ")\n\n" + md(qm) + "\n\n")
        qr = Q.groupby(["subset", "fallback", "tau"])[["routed_pct", "low_acc", "full_acc"]].agg(["mean", "std"]).round(2)
        fh.write("## QSTAR-protocol routing (mean, SD over seeds)\n\n" + md(qr) + "\n\n")
        pool = QM[QM.get("in_pool", pd.Series(0, index=QM.index)) == 1]
        if len(pool):
            vsel = pool[pool.selected_val == 1].set_index("seed").test_acc; tsel = pool[pool.selected_test == 1].set_index("seed").test_acc
            fh.write("## KetGPT pool: validation-selected circuit per seed\n\n" + md(pool[pool.selected_val == 1][["seed", "ket_id", "val_acc", "test_acc"]], False)
                     + f"\n\nSelection bias (test-selected minus validation-selected test accuracy): mean {(tsel - vsel).mean():.2f} pp\n\n")
        fh.write(f"## Original-notebook arm (secondary; Holm over {len(T)})\n\n")
        fh.write(md(T.round(4), False) + "\n\n## Test accuracy by model (over seeds)\n\n")
        fh.write(md(summ.round(2)) + "\n\n## Fixed-topology heads\n\n" + md(fxs.round(2)) + "\n\n")
        fh.write("## Selection bias (test-selected minus val-selected test accuracy, pp)\n\n")
        fh.write(md(selb.groupby("model").bias.agg(["mean", "std", "max"]).round(2)) + "\n\n")
        fh.write("## Routing (mean, SD over seeds)\n\n" + md(rt) + "\n\n")
        fh.write("## Calibration\n\n" + md(CAL.round(4), False) + "\n\n")
        if len(S):
            fh.write("## McNemar per seed (shared test set)\n\n" + md(S.groupby(["a", "b"]).p.agg(
                n_seeds="count", n_sig=lambda p: int((p < 0.05).sum()), median_p="median")) + "\n")
    log("analysis written: primary_tests.csv, secondary_arm_tests.csv, secondary_tests.csv, SUMMARY.md")
    return PT

# %% [markdown]
# ## Main

# %%
def resume_from_input():
    """If an earlier run's results folder is attached as Kaggle input, copy it in so finished seeds are skipped."""
    import shutil, glob
    if not ON_KAGGLE or os.path.exists(os.path.join(OUT, "seeds_done.json")): return
    for f in glob.glob("/kaggle/input/**/seeds_done.json", recursive=True):
        src = os.path.dirname(f)
        for g in os.listdir(src):
            if not os.path.exists(os.path.join(OUT, g)): shutil.copy(os.path.join(src, g), os.path.join(OUT, g))
        log(f"resumed from {src}: seeds done {sorted(done_seeds())}")
        return

def main():
    info = dict(start=time.strftime("%Y-%m-%d %H:%M:%S"), smoke=SMOKE, torch=torch.__version__, seeds=SEEDS,
                cpu_count=os.cpu_count(), backbone_device=str(DEV_BACKBONE))
    info["pennylane_max_diff"] = check_against_pennylane()
    resume_from_input()
    global FEATS, KET
    KET = ket_library()
    info["ketgpt"] = KET["info"]
    FEATS, tr_ds, te_ds = load_features()
    log(f"features: train pool {tuple(FEATS['Ztr'].shape)}, test {tuple(FEATS['Zte'].shape)}")
    done = done_seeds()
    for s in SEEDS:
        if s in done:
            log(f"seed {s} already done; skipping"); continue
        if (time.time() - T0) / 3600 > TIME_LIMIT_H:
            log("time guard reached; stopping before seed", s); break
        run_seed(s, FEATS)
    for name, fn in [("gradcam", lambda: run_gradcam(FEATS, te_ds)), ("antsbees", run_antsbees)]:
        if os.path.exists(os.path.join(OUT, f"{name}.csv")): continue
        try: fn()
        except Exception: log(f"{name} failed:\n" + traceback.format_exc())
    analyse()
    info["end"] = time.strftime("%Y-%m-%d %H:%M:%S"); info["hours"] = (time.time() - T0) / 3600
    json.dump(info, open(os.path.join(OUT, "run_info.json"), "w"), indent=1)
    log("ALL DONE")

FEATS = None
KET = None
if __name__ == "__main__":
    if "--analyse" in sys.argv: analyse()
    else: main()
