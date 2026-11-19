"""Save the validated test-chain clustering (subject+angle groups) used by the group decode: artifacts/test_clusters_full.csv.
Same as scripts/23_group_decode.py mode=full: full chains (>=12 windows) clustered into 12 groups by DINOv3-base CLS chain
means, cosine average linkage. Columns: id, chain_id, pos, chain_len, cluster (-1 for fragments), cluster_size."""
import sys
from pathlib import Path
import numpy as np, pandas as pd, torch
from scipy.cluster.hierarchy import fcluster, linkage
P = Path(__file__).resolve().parent.parent
src = (P / "scripts/22_final_ensemble.py").read_text().split("# ------------------------------------------------------------------ members")[0]
g = {"__file__": str(P / "scripts/22_final_ensemble.py"), "__name__": "clu"}; sys.argv = ["22"]
exec(compile(src, "ens", "exec"), g)
ch = g["ch"]
d = torch.load(P / "artifacts/features/vit_base_patch16_dinov3_lvd1689m__256x448__step3.pt", map_location="cpu", weights_only=False)
emb = torch.nn.functional.normalize(d["test_cls"].float(), dim=2).mean(1).numpy()
row = {s: i for i, s in enumerate(d["test_ids"])}
cids = sorted(ch[ch.chain_len >= 12].chain_id.unique())
ce = np.stack([emb[ch[ch.chain_id == c].id.map(row).to_numpy()].mean(0) for c in cids]); ce /= np.linalg.norm(ce, axis=1, keepdims=True)
cl = pd.Series(fcluster(linkage(ce, "average", metric="cosine"), t=12, criterion="maxclust"), index=cids)
ch["cluster"] = ch.chain_id.map(cl).fillna(-1).astype(int)
ch["cluster_size"] = ch.cluster.map(cl.value_counts()).fillna(0).astype(int)
ch[["id", "chain_id", "pos", "chain_len", "cluster", "cluster_size"]].to_csv(P / "artifacts/test_clusters_full.csv", index=False)
print("cluster sizes", sorted(cl.value_counts().tolist()))
