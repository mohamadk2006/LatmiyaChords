"""Check that the plugin's C++ decoding equals the Python decoder used in the experiments.
Reads the state HostTest writes (plugin_state.json, cpp_path.json), rebuilds the bars (shift 0),
applies the chord-variety correction as in src/variety.py, decodes with progression.decode logic.
Usage: python src/plugin_parity.py <HostTest output dir>
"""
import json, sys
from pathlib import Path
import numpy as np

d = Path(sys.argv[1])
st = json.loads((d / "plugin_state.json").read_text())
m = st["model"]
lp = np.array(m["logp"], float)
n, num = len(lp), int(m["num"])
edges = list(range(0, n, num)) + [n]
bounds = list(zip(edges[:-1], edges[1:]))
var = float(st.get("variety", 0.5)); lam = float(m["lambda"]) * float(st.get("stability", 1.0))
pri = np.log(np.exp(lp).mean(0) + 1e-6)
E = np.stack([lp[s:e].mean(0) for s, e in bounds]) - var * pri
for b, c in enumerate(m.get("locked", [])):
    if c >= 0:
        E[b] = -1e9; E[b, c] = 0.0
M = np.array(m["transition"], float)
D = E[0].copy(); back = []
for e in E[1:]:
    S = D[:, None] + lam * M
    back.append(S.argmax(0)); D = S.max(0) + e
path = [int(D.argmax())]
for bk in reversed(back):
    path.append(int(bk[path[-1]]))
path = path[::-1]
cpp = json.loads((d / "cpp_path.json").read_text())
same = sum(a == b for a, b in zip(path, cpp))
print(f"variety {var}, lambda {lam}: Python and C++ agree on {same}/{len(cpp)} bars")
sys.exit(0 if same == len(cpp) == len(path) else 1)
