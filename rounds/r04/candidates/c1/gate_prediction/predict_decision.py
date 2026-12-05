# Prediction of r04-c1's decision (design section 4) from the mirror's per-dot model:
# per_group = sum_i best(1, M_i, N, K); batched = best(G, S, N, K); fire iff batched < per_group
# at the reported clock and at 0.5 x it (matrix-unit rate scaled, memory bandwidth unchanged).
import sys, importlib.util
spec = importlib.util.spec_from_file_location("mirror", sys.argv[2])
sys.argv = [sys.argv[0], sys.argv[1]]
import io, contextlib
with contextlib.redirect_stdout(io.StringIO()):
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
base = m.PEAK_F16
def decide(N, K, Ms):
    out = []
    for f in (1.0, 0.5):
        m.PEAK_F16 = base * f
        per = sum(m.best(1, mi, N, K) for mi in Ms); bat = m.best(len(Ms), sum(Ms), N, K)
        out.append((per / 1e3, bat / 1e3))
    m.PEAK_F16 = base
    return out, all(b < p for p, b in out)
for w in sys.stdin:
    w = w.strip()
    if not w: continue
    d = [int(x) for x in w.split("/")[1].split("x")]
    (p1, b1), (p5, b5) = (r := decide(d[0], d[1], d[2:]))[0]
    print(f"{w:44s} G={len(d)-2} S={sum(d[2:]):5d} 1x {p1:7.2f}/{b1:7.2f}  0.5x {p5:7.2f}/{b5:7.2f}  -> {'FIRE' if r[1] else 'refuse'}")
