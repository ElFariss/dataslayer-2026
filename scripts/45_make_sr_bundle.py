"""Build colab/colab_sr_job.py: template + payload (scripts 41/43, apex shim, metadata, window-id lists; no images).
The template itself is also shipped as sr_inner.py (run by the uv venv's python for the inner phase)."""
import base64, io, tarfile
from pathlib import Path
P = Path(__file__).resolve().parent.parent
files = {"scripts/41_wilor_extract.py": P / "scripts/41_wilor_extract.py", "scripts/43_seedvr2_sr.py": P / "scripts/43_seedvr2_sr.py",
         "scripts/seedvr_shim/apex/__init__.py": P / "scripts/seedvr_shim/apex/__init__.py",
         "scripts/seedvr_shim/apex/normalization.py": P / "scripts/seedvr_shim/apex/normalization.py",
         "artifacts/folds.csv": P / "artifacts/folds.csv", "seqdata/windows.csv": P / "campaign_data/windows.csv",
         "seqdata/folds3.csv": P / "artifacts/folds3.csv", "sr_inner.py": P / "colab/colab_sr_template.py"}
for f in sorted((P / "colab/sr_ids").glob("*.csv")):
    files[f"ids/{f.name}"] = f
buf = io.BytesIO()
with tarfile.open(fileobj=buf, mode="w:gz") as tar:
    for arc, src in files.items():
        tar.add(src, arcname=arc)
out = P / "colab/colab_sr_job.py"
out.write_text((P / "colab/colab_sr_template.py").read_text().replace("__PAYLOAD__", base64.b64encode(buf.getvalue()).decode()))
print(out, f"{out.stat().st_size / 1e6:.2f} MB", sorted(files))
