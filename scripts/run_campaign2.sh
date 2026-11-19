#!/usr/bin/env bash
# Continuation campaign ds4-seq-02: waits for the faris V-JEPA sweep (frees RAM/CPU), builds campaign_data2
# (= campaign_data + frozen V-JEPA ViT-g embeddings), generates the config with a budget ending 05:00 WIB, bundles,
# validates and launches detached. ds4-seq-01 is left untouched.
set -euo pipefail
cd /home/fariselhakim/Faris/projects/dataslayer-2026
PY=.venv/bin/python
while [ ! -f vjepa_data/VJEPA_DONE ]; do sleep 60; done
D=campaign_data2
if [ ! -d "$D" ]; then
  cp -r campaign_data "$D.tmp"
  cp vjepa_data/emb_vjg_sq384.npy vjepa_data/emb_vjg_rect.npy "$D.tmp/"
  $PY - "$D.tmp" <<'EOF'
import json, sys, numpy as np
from pathlib import Path
d = Path(sys.argv[1]); prov = json.loads((d / "provenance.json").read_text())
for m in ("sq384", "rect"):
    x = np.load(d / f"emb_vjg_{m}.npy")
    assert x.shape == (6456, 1408), x.shape
    prov[f"emb_vjg_{m}"] = {"source": f"vjepa_data/train_{m}_mean.npy (scripts/14_vjepa_extract.py, facebook/vjepa2-vitg-fpc64-384, "
                            f"16 frames/s, frozen, last-layer token mean)", "shape": list(x.shape)}
(d / "provenance.json").write_text(json.dumps(prov, indent=1))
print("campaign_data2 provenance updated")
EOF
  mv "$D.tmp" "$D"
fi
BUDGET=$(( $(date -d '2026-11-17 22:00:00 UTC' +%s) - $(date +%s) - 120 ))
echo "budget_seconds=$BUDGET"
$PY campaign_prep/make_config.py main2 campaign_prep/campaign-input.v2.json "$BUDGET"
C=campaigns/ds4-seq-02
$PY campaign_prep/runtime_stage/campaign.py bundle --config campaign_prep/campaign-input.v2.json --source campaign_prep/source --output $C
HF_HUB_OFFLINE=1 $PY $C/runtime/campaign.py validate $C
HF_HUB_OFFLINE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 $PY $C/runtime/campaign.py run $C --detach
echo CAMPAIGN2_LAUNCHED
