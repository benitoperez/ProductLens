"""Manual UI smoke test: python tests/ui/smoke_app.py  (renders every tab headlessly, reports exceptions)."""
from pathlib import Path

from streamlit.testing.v1 import AppTest

at = AppTest.from_file(str(Path(__file__).resolve().parents[2] / "app.py"), default_timeout=300).run()
print("exceptions:", [e.value for e in at.exception][:5])
print("tabs:", len(at.tabs), "errors:", [e.value for e in at.error][:5])
print("warnings:", [w.value[:160] for w in at.warning][:5])
