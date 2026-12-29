"""Run from the project root with python src/test_source.py -v."""
import csv
import subprocess
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

SRC = Path(__file__).resolve().parent / "modules"
TOL = 1e-12


class SourceTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.work = Path(tmp.name)
        self.source = self.work / "src_bits.bin"
        self.dist = self.work / "src_dist.csv"
        self.metrics = self.work / "src_metrics.csv"

    def cli(self, program, *args, status=0):
        command = [sys.executable, str(SRC / program), *map(str, args)]
        result = subprocess.run(command, capture_output=True, timeout=30)
        self.assertEqual(result.returncode, status, result.stderr)
        return result

    def read_outputs(self, option="--in"):
        self.cli("source_metrics.py", option, self.source, "--dist", self.dist,
                 "--metrics", self.metrics)
        for path, lines in ((self.dist, 257), (self.metrics, 2)):
            raw = path.read_bytes()
            self.assertFalse(raw.startswith(b"\xef\xbb\xbf"))
            self.assertNotIn(b"\r", raw)
            self.assertEqual(raw.count(b"\n"), lines)
        with self.dist.open(encoding="utf-8", newline="") as stream:
            rows = list(csv.reader(stream))
        self.assertEqual(rows[0], ["symbol", "P"])
        self.assertEqual(len(rows), 257)
        probs = []
        for i, (key, value) in enumerate(rows[1:]):
            self.assertEqual(key, str(i))
            probs.append(float(value))
        with self.metrics.open(encoding="utf-8", newline="") as stream:
            header, stats = csv.reader(stream)
        self.assertEqual(header, ["data_bit_P0", "H_binary_DMS", "redundancy"])
        self.assertEqual(len(stats), 3)
        return probs, list(map(float, stats))

    def check_sample(self, payload, nonzero, expected):
        self.source.write_bytes(payload)
        probs, stats = self.read_outputs()
        self.assertEqual(len(probs), 256)
        self.assertAlmostEqual(sum(probs), 1, delta=TOL)
        for b in range(256):
            self.assertAlmostEqual(probs[b], nonzero.get(b, 0), delta=TOL)
        self.assertEqual(len(stats), len(expected))
        for observed, target in zip(stats, expected):
            self.assertAlmostEqual(observed, target, delta=TOL)

    def test_all_zero(self):
        self.check_sample(bytes([0]), {0: 1}, (1, 0, 1))

    def test_all_one(self):
        self.check_sample(bytes([255]), {255: 1}, (0, 0, 1))

    def test_alternating(self):
        self.check_sample(bytes([170]), {170: 1}, (0.5, 1, 0))

    def test_two_bytes(self):
        self.check_sample(bytes([0, 255]), {0: 0.5, 255: 0.5}, (0.5, 1, 0))

    def test_biased(self):
        # Eight zero bits among forty. H = log2(5) - 8/5.
        self.check_sample(bytes([0, 255, 255, 255, 255]), {0: 0.2, 255: 0.8},
                          (0.2, 0.7219280948873623, 0.2780719051126377))

    def test_all_bytes(self):
        self.check_sample(bytes(range(256)), dict.fromkeys(range(256), 1 / 256),
                          (0.5, 1, 0))

    def test_empty(self):
        self.source.touch()
        self.cli("source_metrics.py", "--in", self.source, "--dist", self.dist,
                 "--metrics", self.metrics, status=2)
        self.assertFalse(self.dist.exists() or self.metrics.exists())

    def test_csv(self):
        # Mixed bytes: 0F and F0 each have four zeros, FF has none.
        self.check_sample(bytes([15, 240, 255, 255]), {15: 0.25, 240: 0.25, 255: 0.5},
                          (0.25, 0.8112781244591328, 0.1887218755408672))

    def test_io_errors(self):
        self.cli("source_metrics.py", "--in", self.source, "--dist", self.dist,
                 "--metrics", self.metrics, status=1)
        self.cli("dms_source.py", "--p0", 0.5, "--size", 1, "--out", self.work, status=1)
        self.source.write_bytes(b"valid")
        self.cli("source_metrics.py", "--in", self.source, "--dist", self.work,
                 "--metrics", self.metrics, status=1)

    def test_full_precision(self):
        self.check_sample(bytes([0, 255, 255]), {0: 1/3, 255: 2/3},
                          (1/3, 0.9182958340544896, 0.0817041659455104))

    def test_legacy_options(self):
        self.cli("dms_source.py", "--p_0", 1, "--size", 1, "--output", self.source)
        self.assertEqual(self.read_outputs("--input")[1], [1, 0, 1])

    def test_ambiguous_shortcuts_disabled(self):
        self.cli("dms_source.py", "--p0", 1, "--size", 1, "--ou", self.source, status=2)
        self.source.write_bytes(b"test")
        self.cli("source_metrics.py", "--i", self.source, "--dist", self.dist,
                 "--metrics", self.metrics, status=2)

    def test_path_conflict(self):
        self.source.write_bytes(b"test")
        for dist, metrics in [(self.source, self.metrics), (self.dist, self.dist)]:
            self.cli("source_metrics.py", "--in", self.source, "--dist", dist,
                     "--metrics", metrics, status=2)
        self.assertEqual(self.source.read_bytes(), b"test")

    def generate(self, p0, size, status=0):
        self.cli("dms_source.py", "--p0", p0, "--size", size, "--seed", 42,
                 "--out", self.source, status=status)

    def test_packing_and_seed(self):
        # First 8 draws for seed 42: .639, .025, .275, .223, .736, .677, .892, .087.
        self.generate(0.5, 65537)
        data = self.source.read_bytes()
        self.assertEqual(len(data), 65537)
        self.assertEqual(data[0], 0b10001110)
        zeros = sum(f"{b:08b}".count("0") for b in data)
        self.assertEqual(self.read_outputs()[1][0], zeros / (8 * len(data)))
        self.generate(0.5, 65537)
        self.assertEqual(data, self.source.read_bytes())

    def test_endpoints(self):
        for p0, byte in [(0, 255), (1, 0)]:
            self.generate(p0, 12)
            self.assertEqual(self.source.read_bytes(), bytes([byte]) * 12)

    def test_invalid_args(self):
        for p0, size in [(-0.1, 1), (1.1, 1), ("nan", 1), (0.5, 0), (0.5, -2)]:
            self.generate(p0, size, status=2)
        self.assertFalse(self.source.exists())

    def test_help(self):
        for script in ("dms_source.py", "source_metrics.py"):
            self.assertIn(b"--help", self.cli(script, "--help").stdout)


if __name__ == "__main__":
    unittest.main()
