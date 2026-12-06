import os, sys, tempfile
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
os.environ["ANISUB_DATA"] = tempfile.mkdtemp(prefix="anisub-test-")
for k in ("ANISUB_API_KEY", "ANISUB_BASE_URL", "ANISUB_AI_MODEL", "ANISUB_ASR_MODEL", "ANISUB_DEVICE"):
    os.environ.pop(k, None)
