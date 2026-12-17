"""Offline tests for tools/validate/qualify.py argument & env propagation (#27)."""
import importlib.util
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
VALIDATE = ROOT / "tools/validate"


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class TestQualifyHarness(unittest.TestCase):
    def test_release_profile_propagates_url_and_model(self):
        qualify = load_module("qualify", VALIDATE / "qualify.py")
        calls = []

        def fake_run_cmd(name, cmd, env=None):
            calls.append((name, cmd, env))
            return {"name": name, "ok": True, "seconds": 0.1, "rc": 0}

        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            fixture = tdp / "v4_baseline.json"
            fixture.write_text(json.dumps({"cases": {}}))
            with patch.object(qualify, "ROOT", tdp), \
                    patch.object(qualify, "FIXTURE_PATH", fixture), \
                    patch.object(qualify, "BASELINE_CASES", []), \
                    patch.object(qualify, "run_cmd", side_effect=fake_run_cmd), \
                    patch.dict(os.environ, {"API_URL": "http://stale:9999", "PORT": "9999", "MODEL": "stale-model"}), \
                    patch.object(sys, "argv", ["qualify.py", "--url", "http://127.0.0.1:8123/", "--model", "my-alias", "--profile", "release"]):
                with self.assertRaises(SystemExit) as cm:
                    qualify.main()
            self.assertEqual(cm.exception.code, 0)

        by_name = {name: (cmd, env) for name, cmd, env in calls}
        for gate in ("toolcheck", "anthropiccheck", "logprobs", "validate", "prompt_reuse", "prefix_fanout", "needle"):
            self.assertIn(gate, by_name)
            cmd, env = by_name[gate]
            self.assertIsNotNone(env, f"{gate} missing env")
            self.assertEqual(env["API_URL"], "http://127.0.0.1:8123")
            self.assertEqual(env["MODEL"], "my-alias")
            self.assertNotIn("PORT", env)
        self.assertIn("--model", by_name["prefix_fanout"][0])
        self.assertIn("my-alias", by_name["prefix_fanout"][0])
        self.assertIn("--url", by_name["needle"][0])
        self.assertIn("http://127.0.0.1:8123", by_name["needle"][0])
        self.assertIn("--model", by_name["needle"][0])
        self.assertIn("my-alias", by_name["needle"][0])

    def test_needle_parse_args_supports_flags_and_positionals(self):
        needle = load_module("needle", VALIDATE / "needle.py")
        with patch.dict(os.environ, {}, clear=False):
            label, size = needle._parse_args(["--url", "http://127.0.0.1:8123", "--model", "alias", "custom", "1234"])
            self.assertEqual((label, size), ("custom", 1234))
            self.assertEqual(os.environ["API_URL"], "http://127.0.0.1:8123")
            self.assertEqual(os.environ["MODEL"], "alias")

            label2, size2 = needle._parse_args(["--url=http://127.0.0.1:8124", "--model=m2"])
            self.assertEqual((label2, size2), ("needle", 248_000))
            self.assertEqual(os.environ["API_URL"], "http://127.0.0.1:8124")
            self.assertEqual(os.environ["MODEL"], "m2")

    def test_toolcheck_anthropiccheck_logprobs_respect_env_and_argv(self):
        for script in ("toolcheck.py", "anthropiccheck.py", "logprobs.py"):
            code = (
                f"import importlib.util, os, sys; "
                f"sys.argv = [{script!r}, 'http://127.0.0.1:8123']; "
                f"sys.path.insert(0, {str(VALIDATE)!r}); "
                f"spec = importlib.util.spec_from_file_location('m', {str(VALIDATE / script)!r}); "
                f"m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m); "
                f"print(getattr(m, 'API_URL', getattr(m, 'URL', '')), os.environ.get('MODEL'), getattr(m, 'MODEL', os.environ.get('MODEL')))"
            )
            r = subprocess.run(
                [sys.executable, "-c", code],
                env={**os.environ, "MODEL": "alias-x", "API_URL": "http://stale:9999"},
                capture_output=True, text=True, check=True,
            )
            self.assertIn("http://127.0.0.1:8123", r.stdout, script)
            self.assertIn("alias-x", r.stdout, script)


if __name__ == "__main__":
    unittest.main()
