import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from kvkk_shield.ner_process import _worker_environment, _worker_package_root


class WorkerImportPathTests(unittest.TestCase):
    def test_package_root_is_first_in_child_pythonpath(self):
        root = _worker_package_root()
        env = _worker_environment()
        self.assertEqual(env["PYTHONPATH"].split(os.pathsep)[0], root)
        self.assertTrue((Path(root) / "kvkk_shield" / "ner_worker.py").is_file())

    def test_worker_module_imports_from_unrelated_working_directory(self):
        env = _worker_environment()
        result = subprocess.run(
            [
                sys.executable,
                "-X",
                "utf8",
                "-c",
                "import kvkk_shield.ner_worker; print('WORKER_IMPORT_OK')",
            ],
            cwd=tempfile.gettempdir(),
            env=env,
            text=True,
            encoding="utf-8",
            capture_output=True,
            timeout=30,
            check=False,
        )
        self.assertEqual(result.returncode, 0, msg=result.stderr)
        self.assertIn("WORKER_IMPORT_OK", result.stdout)


if __name__ == "__main__":
    unittest.main()
