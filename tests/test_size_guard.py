import tempfile
import unittest
from pathlib import Path

from src.size_guard import check_sizes


class SizeGuardTests(unittest.TestCase):
    def test_classifies_by_threshold_and_ignores_missing_files(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for name, size in (("ok", 49), ("warn", 50), ("limit", 100)):
                (root / name).write_bytes(b"x" * size)
            paths = [root / name for name in ("ok", "warn", "limit", "missing")]
            warnings, errors = check_sizes(paths, warn_bytes=50, limit_bytes=100)
        self.assertEqual([path.name for path, _ in warnings], ["warn"])
        self.assertEqual([path.name for path, _ in errors], ["limit"])


if __name__ == "__main__":
    unittest.main()
