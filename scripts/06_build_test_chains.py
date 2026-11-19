"""Reconstruct test source videos by chaining 1-s windows via frame continuity (last(A) -> first(B)).

Output: artifacts/test_chains.csv with id, chain_id, pos (0-based second within chain), chain_len, link_rmse.
"""
import numpy as np
import pandas as pd

z = np.load("artifacts/test_thumbs.npz", allow_pickle=True)
first, last, ids = z["first"], z["last"], z["ids"].tolist()
n, dim = first.shape


def rmse(a, b):
    d = (a ** 2).sum(1)[:, None] + (b ** 2).sum(1)[None] - 2 * a @ b.T
    return np.sqrt(np.maximum(d, 0) / dim)


D = rmse(last, first)
np.fill_diagonal(D, np.inf)
intra = np.sqrt(((z["l2"] - last) ** 2).mean(1))
THR = float(np.percentile(intra, 99) * 1.5)

# Greedy global matching in ascending distance: each window has <=1 successor and <=1 predecessor
cand = np.argwhere(D < THR)
order = np.argsort(D[cand[:, 0], cand[:, 1]])
succ = -np.ones(n, dtype=int)
pred = -np.ones(n, dtype=int)
for a, b in cand[order]:
    if succ[a] == -1 and pred[b] == -1:
        # avoid cycles
        x = a
        cyc = False
        while pred[x] != -1:
            x = pred[x]
            if x == b:
                cyc = True
                break
        if cyc or x == b:
            continue
        succ[a] = b
        pred[b] = a

rows = []
cid = 0
for s in np.where(pred == -1)[0]:
    x, pos, chain = s, 0, []
    while x != -1:
        chain.append(x)
        x = succ[x]
    for p, x in enumerate(chain):
        rows.append({"id": ids[x], "chain_id": cid, "pos": p, "chain_len": len(chain),
                     "link_rmse": float(D[chain[p - 1], x]) if p > 0 else np.nan})
    cid += 1
out = pd.DataFrame(rows)
assert len(out) == n, (len(out), n)
out.to_csv("artifacts/test_chains.csv", index=False)
lens = out.groupby("chain_id")["chain_len"].first()
print(f"thr={THR:.4f} | chains={len(lens)} | len dist: {lens.value_counts().sort_index().to_dict()}")
print("total secs in chains len>=10:", lens[lens >= 10].sum())
