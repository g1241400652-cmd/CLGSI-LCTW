"""Test the output helpers using only synthetic values and empty local files."""
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from tempfile import TemporaryDirectory
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from run_records import check_output, local_record, sample_sd


class Records(unittest.TestCase):
    def test_config(self):
        opt = SimpleNamespace(data=Path("actual.pkl"), bert=Path("synthetic"),
                              method="lctw", seeds=[1, 2])
        cfg = {"dataPath": "default.pkl"}
        rec = local_record(cfg, opt, {"train": range(21), "valid": range(4)}, 1)
        self.assertEqual(rec["dataPath"], str(opt.data.resolve()))
        self.assertEqual(rec["bert_snapshot"], str(opt.bert.resolve()))
        self.assertEqual(rec["split_sizes"], {"train":21,"valid":4})
        self.assertEqual(cfg["dataPath"], "default.pkl")

    def test_summary(self):
        self.assertEqual(sample_sd([{"test":{"x": n}} for n in (1,2,3)]), {"x":1})
        self.assertIsNone(sample_sd([{"test":{"x":1}}])["x"])

    def test_guard(self):
        with TemporaryDirectory() as root:
            opt = SimpleNamespace(output=Path(root), dataset="mock", method="clgsi", seeds=[1])
            target = check_output(opt)
            target.parent.mkdir(parents=True)
            target.touch()
            with self.assertRaises(FileExistsError):
                check_output(opt)
            target.unlink()
            (target.parent / "1").mkdir()
            with self.assertRaises(FileExistsError):
                check_output(opt)
            opt.seeds = [2, 2]
            with self.assertRaises(ValueError):
                check_output(opt)


if __name__ == "__main__":
    unittest.main()
