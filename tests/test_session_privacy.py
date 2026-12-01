import json
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import unittest
import uuid
from unittest.mock import patch

import the_server as server


class SessionPrivacyTests(unittest.TestCase):
    def test_save_restart_expire_and_legacy_cleanup(self):
        with tempfile.TemporaryDirectory() as folder, patch.object(server._context, "sessions", {}):
            path = Path(folder) / "sessions.pkl"
            with patch.object(server, "SESSION_STORAGE_PATH", str(path)):
                sid = str(uuid.uuid4())
                state = server.ChatState()
                state.current_query = "private test question"
                server._context.sessions.update({sid: state, state.current_query: state})
                server.save_sessions_to_disk()
                self.assertEqual(json.loads(path.read_text()), {sid: state.last_used})
                server._context.sessions.clear()
                server.load_sessions_from_disk()
                self.assertFalse(path.exists())
                self.assertEqual(server._context.sessions[sid].current_query, "")
                server._context.sessions[sid].last_used = time.time() - 3601
                server.expire_sessions()
                self.assertEqual(server._context.sessions, {})
                self.assertEqual(json.loads(path.read_text()), {})
                path.write_bytes(b"\x80legacy-private-content")
                server.load_sessions_from_disk()
                self.assertFalse(path.exists())

    def test_benchmark_requires_purpose_and_only_reads_curated_samples(self):
        script = Path("benchmarks/extract_real_queries.py").resolve()
        with tempfile.TemporaryDirectory() as folder:
            Path(folder, "sessions.pkl").write_bytes(b"private test question")
            missing = subprocess.run([sys.executable, str(script)], cwd=folder, capture_output=True)
            self.assertNotEqual(missing.returncode, 0)
            data = subprocess.check_output([sys.executable, str(script), "--purpose", "model-routing-benchmark"], cwd=folder)
            rows = json.loads(data)
            self.assertTrue(rows)
            self.assertTrue(all(row["persona"] and row["source"].startswith("handwritten:") for row in rows))
            self.assertNotIn(b"private test question", data)
