# Paper 9: count KetGPT circuits only (no training). Loads KetGPT exactly as rerun/xqstar_rerun.py ket_library() does
# and applies the same counting (ket_shape) and filter (KET_FILTER). 17 Dec 2026.
import os, json, time, collections
ON_KAGGLE = os.path.isdir("/kaggle/working")
OUT = "/kaggle/working" if ON_KAGGLE else "./out"
os.makedirs(OUT, exist_ok=True)
KET_DIR = "/tmp/ketgpt" if ON_KAGGLE else "./ketgpt"
KET_IDS = [160, 180]
N_KET_POOL = 8
KET_FILTER = dict(n_qubits=8, p_min=10, p_max=80, g_max=150)
KET_EXPECTED = {160: (8, 10, 9), 180: (8, 58, 49)}
KET_TRAINABLE = {"u2": 2, "ry": 1, "u1": 1, "rz": 1, "rx": 1}
def log(m): print(time.strftime("%H:%M:%S"), m, flush=True)

def ket_shape(ops):
    """(qubits, params, gates) counted exactly as QSTAR does (copied from xqstar_rerun.py)."""
    wires = [int(x) for op in ops for x in op.wires]
    q = max(wires) + 1 if wires else 0
    p = sum(KET_TRAINABLE[op.name.lower()] for op in ops if len(op.parameters) > 0 and op.name.lower() in KET_TRAINABLE)
    return q, p, len(ops)

try:
    import pennylane as qml
except ImportError:
    os.system("pip -q install pennylane")
    import pennylane as qml
log(f"PennyLane {qml.__version__}")
os.makedirs(KET_DIR, exist_ok=True)
try:
    [ds] = qml.data.load("ketgpt", folder_path=KET_DIR, attributes=["circuits"])
    how = "partial (circuits only)"
except Exception as e:
    log(f"partial KetGPT load failed ({type(e).__name__}); loading the full dataset")
    [ds] = qml.data.load("ketgpt", folder_path=KET_DIR)
    how = "full"
circs = ds.circuits
shapes = {i: ket_shape(c) for i, c in enumerate(circs)}
log(f"KetGPT loaded ({how}): library size {len(circs)}")
for cid, exp in KET_EXPECTED.items():
    log(f"check #{cid}: found {shapes.get(cid)}, QSTAR reports {exp} -> {'OK' if shapes.get(cid) == exp else 'MISMATCH'}")

qdist = collections.Counter(q for q, p, g in shapes.values())
q8 = {i: v for i, v in shapes.items() if v[0] == KET_FILTER["n_qubits"]}
p_ok = {i for i, (q, p, g) in q8.items() if KET_FILTER["p_min"] <= p <= KET_FILTER["p_max"]}
g_ok = {i for i, (q, p, g) in q8.items() if g <= KET_FILTER["g_max"]}
eligible = sorted(p_ok & g_ok)
others = [c for c in eligible if c not in KET_IDS]
log(f"qubit counts: {dict(sorted(qdist.items()))}")
log(f"8-qubit circuits: {len(q8)}; with {KET_FILTER['p_min']}-{KET_FILTER['p_max']} params: {len(p_ok)}; "
    f"with <= {KET_FILTER['g_max']} gates: {len(g_ok)}; eligible (both): {len(eligible)}")
log(f"eligible ids: {eligible}")
log(f"eligible besides #160/#180: {len(others)} (the design needs {N_KET_POOL - len(KET_IDS)})")
log("all 8-qubit circuits (id: qubits, params, gates): " + "; ".join(f"{i}: {v}" for i, v in sorted(q8.items())[:300]))
json.dump(dict(pennylane=qml.__version__, load=how, library_size=len(circs), qubit_counts=dict(qdist),
               n_8qubit=len(q8), n_8qubit_params_ok=len(p_ok), n_8qubit_gates_ok=len(g_ok),
               eligible=eligible, eligible_besides_160_180=len(others), needed=N_KET_POOL - len(KET_IDS),
               expected_check={str(k): [list(shapes.get(k, ())), list(v)] for k, v in KET_EXPECTED.items()},
               q8_shapes={str(i): list(v) for i, v in sorted(q8.items())}, filter=KET_FILTER),
          open(os.path.join(OUT, "ketgpt_counts.json"), "w"), indent=1)
log("DONE")
