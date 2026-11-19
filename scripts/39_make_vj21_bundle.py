"""Build colab/colab_vj21_job.py: template + embedded payload (training/extraction scripts + small metadata, no images)."""
import base64, io, tarfile
from pathlib import Path
P = Path(__file__).resolve().parent.parent
files = {"scripts/24_seq2.py": P / "scripts/24_seq2.py", "scripts/37_vjepa21_extract.py": P / "scripts/37_vjepa21_extract.py",
         "scripts/38_mp_sample16.py": P / "scripts/38_mp_sample16.py", "artifacts/folds.csv": P / "artifacts/folds.csv",
         "seqdata/windows.csv": P / "campaign_data/windows.csv", "seqdata/test_ids.csv": P / "stage_l40/test_ids.csv",
         "seqdata/test_chains.csv": P / "stage_l40/test_chains.csv",
         "seqdata/exp1_dinov3_lora_test_probs.npy": P / "stage_l40/exp1_dinov3_lora_test_probs.npy",
         "seqdata/exp2b_dinov3_lora_temporal_test_probs.npy": P / "stage_l40/exp2b_dinov3_lora_temporal_test_probs.npy"}
buf = io.BytesIO()
with tarfile.open(fileobj=buf, mode="w:gz") as tar:
    for arc, src in files.items():
        tar.add(src, arcname=arc)
out = P / "colab/colab_vj21_job.py"
out.write_text((P / "colab/colab_vj21_template.py").read_text().replace("__PAYLOAD__", base64.b64encode(buf.getvalue()).decode()))
print(out, f"{out.stat().st_size / 1e6:.2f} MB")
