import os
import tempfile

# Must run before the app is imported: settings are read at import time.
os.environ["DATA_DIR"] = tempfile.mkdtemp(prefix="ragqa-test-")
os.environ["ANTHROPIC_API_KEY"] = ""
for var in ("DATABASE_URL", "CHROMA_PERSIST_DIR", "UPLOAD_DIR"):
    os.environ.pop(var, None)
