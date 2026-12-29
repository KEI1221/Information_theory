"""Black-box tests for 2.3. Run from the project root: python src/test_source_codec.py -v."""
import csv
import hashlib
import io
import math
import os
import random
import shutil
import struct
import subprocess
import sys
import unittest
from collections import Counter
from pathlib import Path


SRC = Path(__file__).resolve().parent / "modules"
ROOT = SRC.parents[1]
DATA = ROOT / "data"
TOL = 1e-12
METRIC_HEADER = ["compression_ratio", "avg_code_length", "coding_efficiency",
                 "H_before", "H_after"]


def huff_header(size, valid_bits, count, magic=b"HUFF"):
    return struct.pack("<4sIII", magic, size, valid_bits, count)


class SourceCodecTests(unittest.TestCase):
    def setUp(self):
        # A plain directory inside the project keeps the tests self-contained
        # even when the system temporary directory is redirected or restricted.
        self.work = ROOT / ".test_tmp" / f"{self._testMethodName}_{os.getpid()}"
        self.work.mkdir(parents=True, exist_ok=False)
        self.addCleanup(shutil.rmtree, self.work, ignore_errors=True)

    def cli(self, program, *args, status=0):
        command = [sys.executable, str(SRC / program), *map(str, args)]
        result = subprocess.run(command, capture_output=True, timeout=60)
        self.assertEqual(result.returncode, status,
                         f"{program} {args}: {result.stderr!r}")
        return result

    def write_dist(self, path, data, header=("symbol", "P"), encoding="utf-8",
                   line_end="\n", formatter=str):
        counts = Counter(data)
        total = len(data)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding=encoding, newline="") as stream:
            writer = csv.writer(stream, lineterminator=line_end)
            writer.writerow(header)
            for symbol in range(256):
                writer.writerow([symbol, formatter(counts[symbol] / total)])

    def make_pair(self, data, stem):
        raw = self.work / f"{stem}.bin"
        dist = self.work / f"{stem}.csv"
        raw.write_bytes(data)
        self.write_dist(dist, data)
        return raw, dist

    def encode_bytes(self, data, stem="case"):
        raw, dist = self.make_pair(data, stem)
        encoded = self.work / f"{stem}.huff"
        self.cli("huffman_encode.py", "--in", raw, "--dist", dist, "--out", encoded)
        return encoded.read_bytes()

    @staticmethod
    def csv_text(header, rows, line_end="\n"):
        stream = io.StringIO(newline="")
        writer = csv.writer(stream, lineterminator=line_end)
        writer.writerow(header)
        writer.writerows(rows)
        return stream.getvalue()

    def test_help_and_required_options(self):
        expectations = {
            "huffman_encode.py": ["--in", "--dist", "--out"],
            "huffman_decode.py": ["--in", "--out", "--estimate"],
            "source_code_metrics.py": ["--raw", "--code", "--metrics"],
        }
        for script, options in expectations.items():
            with self.subTest(script=script):
                result = self.cli(script, "--help")
                self.assertTrue(result.stdout.strip())
                for option in options:
                    self.assertIn(option.encode(), result.stdout)

    def test_abbreviations_disabled(self):
        raw, dist = self.make_pair(b"\x00\xff", "short")
        self.cli("huffman_encode.py", "--in", raw, "--dist", dist,
                 "--ou", self.work / "x.huff", status=2)
        self.cli("huffman_decode.py", "--in", raw, "--ou",
                 self.work / "x.bin", status=2)
        self.cli("source_code_metrics.py", "--raw", raw, "--code", raw,
                 "--met", self.work / "x.csv", status=2)

    def test_empty_raw_rejected(self):
        raw = self.work / "empty.bin"
        raw.touch()
        dist = self.work / "dist.csv"
        self.write_dist(dist, b"\x00")
        out = self.work / "empty.huff"
        self.cli("huffman_encode.py", "--in", raw, "--dist", dist, "--out", out, status=2)
        self.assertFalse(out.exists())

    def test_single_symbol_container_layout(self):
        encoded = self.encode_bytes(b"\x00")
        expected = ("48554646 01000000 01000000 01000000 "
                    "00 01 00 00")
        self.assertEqual(encoded.hex().upper(), expected.replace(" ", ""))
        self.assertEqual(struct.unpack_from("<4sIII", encoded),
                         (b"HUFF", 1, 1, 1))
        self.assertEqual(len(encoded), 20)
        raw_out = self.work / "single.dec"
        self.cli("huffman_decode.py", "--in", self.work / "case.huff", "--out", raw_out)
        self.assertEqual(raw_out.read_bytes(), b"\x00")

    def test_two_equal_symbols_layout(self):
        encoded = self.encode_bytes(b"\x00\xff", "equal")
        expected = ("48554646 02000000 02000000 02000000 "
                    "000100 FF0101 40")
        self.assertEqual(encoded.hex().upper(), expected.replace(" ", ""))
        self.assertEqual(len(encoded), 23)

    def test_probability_order_and_padding_layout(self):
        # Counts are 2:1, so byte 0x00 is the second leaf out and receives bit 1.
        encoded = self.encode_bytes(b"\x00\xff\x00", "skew")
        expected = ("48554646 03000000 03000000 02000000 "
                    "000101 FF0100 A0")
        self.assertEqual(encoded.hex().upper(), expected.replace(" ", ""))
        self.assertEqual(encoded[-1], 0b10100000)
        out = self.work / "skew.dec"
        self.cli("huffman_decode.py", "--in", self.work / "skew.huff", "--out", out)
        self.assertEqual(out.read_bytes(), b"\x00\xff\x00")

    def test_uniform_four_ties_layout(self):
        encoded = self.encode_bytes(bytes(range(4)), "four")
        expected = ("48554646 04000000 08000000 04000000 "
                    "000200 010201 020202 030203 1B")
        self.assertEqual(encoded.hex().upper(), expected.replace(" ", ""))

    def test_nonuniform_layout_and_padding(self):
        data = bytes([0, 1, 2, 3, 0, 1, 2, 0, 0, 0])  # counts 5,2,2,1
        encoded = self.encode_bytes(data, "nonuniform")
        expected = ("48554646 0A000000 12000000 04000000 "
                    "000100 010307 020202 030306 7B3C00")
        self.assertEqual(encoded.hex().upper(), expected.replace(" ", ""))
        # Codes: 00->0, 01->111, 02->10, 03->110. Valid bits end in 6 zero pads.
        out = self.work / "nonuniform.dec"
        self.cli("huffman_decode.py", "--in", self.work / "nonuniform.huff", "--out", out)
        self.assertEqual(out.read_bytes(), data)

    def test_roundtrip_deterministic_corpus(self):
        corpus = [
            b"\xff", b"\xaa" * 5, b"\x00" * 7, b"\x00\xff" * 4,
            b"A" * 9, bytes(range(256)), bytes(range(255, -1, -1)), b"abracadabra" * 37,
        ]
        for index, data in enumerate(corpus):
            with self.subTest(index=index, length=len(data)):
                encoded = self.encode_bytes(data, f"corpus{index}")
                path = self.work / f"corpus{index}.huff"
                out = self.work / f"corpus{index}.dec"
                self.cli("huffman_decode.py", "--in", path, "--out", out)
                self.assertEqual(out.read_bytes(), data)
                header = struct.unpack_from("<4sIII", encoded)
                self.assertEqual(header[:2], (b"HUFF", len(data)))
                self.assertEqual(header[3], len(set(data)))

    def test_roundtrip_skewed_random(self):
        rng = random.Random(20261225)
        symbols = [0, 127, 255, 1, 254, 7, 128, 42]
        weights = [100, 50, 20, 10, 5, 3, 2, 1]
        data = bytes(rng.choices(symbols, weights=weights, k=4097))
        encoded = self.encode_bytes(data, "random")
        self.assertEqual(struct.unpack_from("<4sIII", encoded),
                         (b"HUFF", len(data), struct.unpack_from("<I", encoded, 8)[0], 8))
        out = self.work / "random.dec"
        self.cli("huffman_decode.py", "--in", self.work / "random.huff", "--out", out)
        self.assertEqual(out.read_bytes(), data)

    def test_supplied_sample_integration(self):
        raw = DATA / "src_bits.bin"
        dist = DATA / "src_dist.csv"
        raw_bytes = raw.read_bytes()
        self.assertEqual(hashlib.sha256(raw_bytes).hexdigest(),
                         "03657408022d128cd80fb16aab1715363d30f7fe1dce6b2125bf9756ee9648d8")
        encoded = self.work / "sample.huff"
        result = self.cli("huffman_encode.py", "--in", raw, "--dist", dist, "--out", encoded)
        self.assertEqual(result.stdout, b"")
        container = encoded.read_bytes()
        self.assertEqual(len(container), 48734)
        self.assertEqual(hashlib.sha256(container).hexdigest(),
                         "1e3f5cd3214388d163a4f2fbb60c2f60773e58aec3b61bc755b374d71fb9e45d")
        self.assertEqual(struct.unpack_from("<4sIII", container),
                         (b"HUFF", 65536, 382189, 250))
        self.assertEqual(len(container) - (382189 + 7) // 8, 960)
        decoded = self.work / "sample.dec"
        self.cli("huffman_decode.py", "--in", encoded, "--out", decoded)
        self.assertEqual(decoded.read_bytes(), raw_bytes)
        metrics = self.work / "sample_metrics.csv"
        self.cli("source_code_metrics.py", "--raw", raw, "--code", encoded,
                 "--metrics", metrics)
        with metrics.open(encoding="utf-8", newline="") as stream:
            rows = list(csv.reader(stream))
        self.assertEqual(rows[0], METRIC_HEADER)
        expected = [65536 / 48734, 382189 / 65536, 0.9882308157117766,
                    5.763106494538394, 7.967910588030885]
        for observed, target in zip(map(float, rows[1]), expected):
            self.assertAlmostEqual(observed, target, delta=TOL)

    def test_csv_bom_crlf_alias_and_scientific_notation(self):
        data = b"\x00\xff" * 3
        raw, canonical = self.make_pair(data, "modern")
        modern = self.work / "modern.huff"
        self.cli("huffman_encode.py", "--in", raw, "--dist", canonical, "--out", modern)
        legacy = self.work / "legacy.csv"
        self.write_dist(legacy, data, header=("byte", "probability"),
                        encoding="utf-8-sig", line_end="\r\n",
                        formatter=lambda value: format(value, ".16e"))
        legacy_bytes = legacy.read_bytes()
        self.assertTrue(legacy_bytes.startswith(b"\xef\xbb\xbf"))
        self.assertIn(b"\r\n", legacy_bytes)
        output = self.work / "legacy.huff"
        self.cli("huffman_encode.py", "--in", raw, "--dist", legacy, "--out", output)
        self.assertEqual(output.read_bytes(), modern.read_bytes())

    def test_probability_tolerance_accepts_small_deviation(self):
        data = b"\x00\xff" * 4
        raw = self.work / "tol.bin"
        raw.write_bytes(data)
        rows = [[str(i), str(0.0)] for i in range(256)]
        rows[0][1] = format(0.5 + 5e-13, ".17g")
        rows[255][1] = format(0.5 - 5e-13, ".17g")
        dist = self.work / "tol.csv"
        dist.write_text(self.csv_text(["symbol", "P"], rows), encoding="utf-8", newline="")
        out = self.work / "tol.huff"
        self.cli("huffman_encode.py", "--in", raw, "--dist", dist, "--out", out)
        decoded = self.work / "tol.dec"
        self.cli("huffman_decode.py", "--in", out, "--out", decoded)
        self.assertEqual(decoded.read_bytes(), data)

    def test_encoder_rejects_bad_distributions(self):
        data = b"\x00\xff" * 4
        raw, good = self.make_pair(data, "bad")
        counts = Counter(data)
        base = [[str(i), str(counts[i] / len(data))] for i in range(256)]
        out = self.work / "bad.huff"
        cases = {}
        cases["empty"] = b""
        cases["invalid_utf8"] = b"\xff\xfe\x00"
        cases["wrong_header"] = self.csv_text(["sym", "p"], base).encode()
        cases["short_table"] = self.csv_text(["symbol", "P"], base[:-1]).encode()
        cases["long_table"] = self.csv_text(["symbol", "P"], base + [["256", "0"]]).encode()
        cases["blank_trailing_row"] = (self.csv_text(["symbol", "P"], base) + "\n").encode()
        swapped = [base[1], base[0]] + base[2:]
        cases["unsorted_symbols"] = self.csv_text(["symbol", "P"], swapped).encode()
        cases["duplicate_symbol"] = self.csv_text(["symbol", "P"],
                                                  [base[0], base[0]] + base[1:]).encode()
        ragged = [row[:] for row in base]
        ragged[0].append("extra")
        cases["ragged_row"] = self.csv_text(["symbol", "P"], ragged).encode()
        bad_text = {}
        bad_text["nonnumeric_symbol"] = (1, 0, "x")
        bad_text["nonnumeric_probability"] = (1, 1, "abc")
        bad_text["nan"] = (1, 1, "nan")
        bad_text["infinity"] = (1, 1, "inf")
        bad_text["negative"] = (1, 1, "-0.1")
        bad_text["above_one"] = (1, 1, "1.0001")
        for name, (row, column, value) in bad_text.items():
            changed = [item[:] for item in base]
            changed[row][column] = value
            cases[name] = self.csv_text(["symbol", "P"], changed).encode()
        changed = [item[:] for item in base]
        changed[0][1] = format(0.5 + 2e-12, ".17g")
        changed[255][1] = format(0.5 - 2e-12, ".17g")
        cases["frequency_mismatch"] = self.csv_text(["symbol", "P"], changed).encode()
        for name, content in cases.items():
            with self.subTest(name=name):
                bad_dist = self.work / "invalid.csv"
                bad_dist.write_bytes(content)
                out.unlink(missing_ok=True)
                self.cli("huffman_encode.py", "--in", raw, "--dist", bad_dist,
                         "--out", out, status=2)
                self.assertFalse(out.exists())

    def test_encoder_rejects_nonunit_total_within_per_row_tolerance(self):
        data = bytes(range(250))
        raw = self.work / "sum.bin"
        raw.write_bytes(data)
        rows = []
        for symbol in range(256):
            value = 1 / 250 + 9e-13 if symbol < 250 else 0.0
            rows.append([str(symbol), format(value, ".17g")])
        dist = self.work / "sum.csv"
        dist.write_text(self.csv_text(["symbol", "P"], rows), encoding="utf-8", newline="")
        out = self.work / "sum.huff"
        self.cli("huffman_encode.py", "--in", raw, "--dist", dist, "--out", out, status=2)
        self.assertFalse(out.exists())

    def test_encoder_io_errors(self):
        raw, dist = self.make_pair(b"\x00\xff", "io")
        missing = self.work / "missing"
        out = self.work / "io.huff"
        self.cli("huffman_encode.py", "--in", missing, "--dist", dist, "--out", out, status=1)
        self.cli("huffman_encode.py", "--in", raw, "--dist", missing, "--out", out, status=1)
        self.cli("huffman_encode.py", "--in", raw, "--dist", self.work,
                 "--out", out, status=1)
        self.cli("huffman_encode.py", "--in", raw, "--dist", dist,
                 "--out", self.work, status=1)
        blocker = self.work / "blocker"
        blocker.write_bytes(b"file")
        self.cli("huffman_encode.py", "--in", raw, "--dist", dist,
                 "--out", blocker / "nested.huff", status=1)

    def test_encoder_path_conflicts(self):
        raw, dist = self.make_pair(b"\x00\xff" * 3, "conflict")
        raw_bytes, dist_bytes = raw.read_bytes(), dist.read_bytes()
        self.cli("huffman_encode.py", "--in", raw, "--dist", dist, "--out", raw, status=2)
        self.cli("huffman_encode.py", "--in", raw, "--dist", dist, "--out", dist, status=2)
        self.assertEqual(raw.read_bytes(), raw_bytes)
        self.assertEqual(dist.read_bytes(), dist_bytes)
        alias = self.work / "hardlink.huff"
        os.link(raw, alias)
        self.cli("huffman_encode.py", "--in", raw, "--dist", dist, "--out", alias, status=2)
        self.assertEqual(raw.read_bytes(), raw_bytes)

    def test_encoder_creates_parent_and_overwrites(self):
        raw, dist = self.make_pair(b"\x00\xff\x00", "nested")
        out = self.work / "new" / "deep" / "out.huff"
        result = self.cli("huffman_encode.py", "--in", raw, "--dist", dist, "--out", out)
        self.assertEqual(result.stdout, b"")
        first = out.read_bytes()
        out.write_bytes(b"old contents")
        self.cli("huffman_encode.py", "--in", raw, "--dist", dist, "--out", out)
        self.assertEqual(out.read_bytes(), first)

    def test_decoder_invalid_branch_exit3(self):
        # One legal codeword 0, but the single valid payload bit is 1.
        bad = self.work / "branch.huff"
        bad.write_bytes(huff_header(1, 1, 1) + b"\x00\x01\x00" + b"\x80")
        out = self.work / "branch.out"
        estimate = self.work / "branch.estimate"
        result = self.cli("huffman_decode.py", "--in", bad, "--out", out,
                          "--estimate", estimate, status=3)
        self.assertEqual(result.stderr.strip(), b"INVALID_CODE")
        self.assertFalse(out.exists())
        self.assertEqual(estimate.read_bytes(), b"\x00")

    def test_decoder_residual_code_exit3_with_estimate(self):
        data = bytes([0, 1, 2, 3, 0, 1, 3, 2])
        encoded = bytearray(self.encode_bytes(data, "residual"))
        self.assertEqual(encoded[-2:], bytes([0x1B, 0x1E]))
        struct.pack_into("<I", encoded, 8, 15)  # drop the final zero bit of code 10
        truncated_stream = self.work / "residual.huff"
        truncated_stream.write_bytes(encoded)
        out = self.work / "residual.out"
        estimate = self.work / "residual.estimate"
        result = self.cli("huffman_decode.py", "--in", truncated_stream, "--out", out,
                          "--estimate", estimate, status=3)
        self.assertEqual(result.stderr.strip(),
                         b"DECODE_FAIL bytes=7 expected=8 residual=1")
        self.assertFalse(out.exists())
        self.assertEqual(estimate.read_bytes(), bytes([0, 1, 2, 3, 0, 1, 3, 0]))

    def test_decoder_length_mismatch_exit3_and_estimates(self):
        entry = b"\x00\x01\x00"
        cases = [
            ("short", huff_header(3, 1, 1) + entry + b"\x00",
             b"DECODE_FAIL bytes=1 expected=3 residual=0", b"\x00\x00\x00"),
            ("long", huff_header(1, 9, 1) + entry + b"\x00\x00",
             b"DECODE_FAIL bytes=9 expected=1 residual=0", b"\x00"),
        ]
        for name, content, message, expected_estimate in cases:
            with self.subTest(name=name):
                source = self.work / f"{name}.huff"
                source.write_bytes(content)
                out = self.work / f"{name}.out"
                estimate = self.work / f"{name}.estimate"
                result = self.cli("huffman_decode.py", "--in", source, "--out", out,
                                  "--estimate", estimate, status=3)
                self.assertEqual(result.stderr.strip(), message)
                self.assertFalse(out.exists())
                self.assertEqual(estimate.read_bytes(), expected_estimate)

    def test_estimate_only_written_on_failure(self):
        data = b"\x00\xff" * 4
        self.encode_bytes(data, "estimate")
        source = self.work / "estimate.huff"
        out = self.work / "estimate.out"
        estimate = self.work / "failure_estimate.bin"
        self.cli("huffman_decode.py", "--in", source, "--out", out, "--estimate", estimate)
        self.assertEqual(out.read_bytes(), data)
        self.assertFalse(estimate.exists())
        estimate.write_bytes(b"keep")
        self.cli("huffman_decode.py", "--in", source, "--out", out, "--estimate", estimate)
        self.assertEqual(estimate.read_bytes(), b"keep")
        bad = self.work / "bad_structure.huff"
        bad.write_bytes(b"not a HUFF file")
        self.cli("huffman_decode.py", "--in", bad, "--out", self.work / "none.out",
                 "--estimate", self.work / "none.estimate", status=2)
        self.assertFalse((self.work / "none.estimate").exists())

    def test_decoder_structural_rejections_exit2(self):
        entry = b"\x00\x01\x00"
        payload = b"\x00"
        cases = {
            "empty": b"",
            "short_header": b"HUFF" + b"\x00" * 8,
            "bad_magic": huff_header(1, 1, 1, b"HUFS") + entry + payload,
            "zero_orig_bytes": huff_header(0, 1, 1) + entry + payload,
            "zero_valid_bits": huff_header(1, 0, 1) + entry,
            "zero_entries": huff_header(1, 1, 0) + payload,
            "too_many_entries": huff_header(1, 1, 257) + entry + payload,
            "entry_missing_width": huff_header(1, 1, 1) + b"\x00",
            "truncated_codeword": huff_header(1, 1, 1) + b"\x00\x01",
            "zero_width": huff_header(1, 1, 1) + b"\x00\x00" + payload,
            "duplicate_symbol": huff_header(1, 2, 2) + entry + b"\x00\x01\x01" + payload,
            "nonzero_high_pad": huff_header(1, 1, 1) + b"\x00\x01\x80" + payload,
            "prefix_conflict": huff_header(1, 2, 2) + b"\x00\x01\x00" + b"\x01\x02\x00" + payload,
            "identical_codewords": huff_header(1, 2, 2) + entry + b"\x01\x01\x00" + payload,
            "missing_payload": huff_header(1, 1, 1) + entry,
            "short_payload": huff_header(1, 9, 1) + entry + b"\x00",
            "trailing_payload": huff_header(1, 1, 1) + entry + b"\x00\x00",
            "nonzero_low_pad": huff_header(1, 1, 1) + entry + b"\x01",
        }
        for name, content in cases.items():
            with self.subTest(name=name):
                source = self.work / "malformed.huff"
                source.write_bytes(content)
                out = self.work / "malformed.out"
                estimate = self.work / "malformed.estimate"
                self.cli("huffman_decode.py", "--in", source, "--out", out,
                         "--estimate", estimate, status=2)
                self.assertFalse(out.exists() or estimate.exists())

    def test_decoder_io_errors(self):
        missing = self.work / "missing.huff"
        out = self.work / "io.out"
        self.cli("huffman_decode.py", "--in", missing, "--out", out, status=1)
        valid = self.work / "valid.huff"
        valid.write_bytes(self.encode_bytes(b"\x00\xff", "io_valid"))
        self.cli("huffman_decode.py", "--in", valid, "--out", self.work, status=1)
        bad = self.work / "branch.huff"
        bad.write_bytes(huff_header(1, 1, 1) + entry_zero() + b"\x80")
        self.cli("huffman_decode.py", "--in", bad, "--out", out,
                 "--estimate", self.work, status=1)
        self.assertFalse(out.exists())

    def test_decoder_path_conflicts(self):
        self.encode_bytes(b"\x00\xff" * 3, "dec_conflict")
        source = self.work / "dec_conflict.huff"
        original = source.read_bytes()
        self.cli("huffman_decode.py", "--in", source, "--out", source, status=2)
        self.assertEqual(source.read_bytes(), original)
        out = self.work / "dec_conflict.out"
        self.cli("huffman_decode.py", "--in", source, "--out", out,
                 "--estimate", source, status=2)
        self.cli("huffman_decode.py", "--in", source, "--out", out,
                 "--estimate", out, status=2)
        self.assertFalse(out.exists())
        alias = self.work / "dec_alias.out"
        os.link(source, alias)
        self.cli("huffman_decode.py", "--in", source, "--out", alias, status=2)
        self.assertEqual(source.read_bytes(), original)

    def read_metrics(self, path):
        raw = path.read_bytes()
        self.assertFalse(raw.startswith(b"\xef\xbb\xbf"))
        self.assertNotIn(b"\r", raw)
        self.assertEqual(raw.count(b"\n"), 2)
        rows = list(csv.reader(io.StringIO(raw.decode("utf-8"))))
        self.assertEqual(rows[0], METRIC_HEADER)
        self.assertEqual(len(rows), 2)
        self.assertEqual(len(rows[1]), 5)
        return list(map(float, rows[1]))

    def test_metrics_two_symbols(self):
        raw, _ = self.make_pair(b"\x00\xff" * 4, "metric_two")
        encoded = self.work / "metric_two.huff"
        self.cli("huffman_encode.py", "--in", raw, "--dist", self.work / "metric_two.csv",
                 "--out", encoded)
        metrics = self.work / "metric_two.csv.out"
        self.cli("source_code_metrics.py", "--raw", raw, "--code", encoded,
                 "--metrics", metrics)
        values = self.read_metrics(metrics)
        expected = [8 / 23, 1.0, 1.0, 1.0, 0.0]
        for observed, target in zip(values, expected):
            self.assertAlmostEqual(observed, target, delta=TOL)

    def test_metrics_single_symbol(self):
        raw, _ = self.make_pair(b"A" * 9, "metric_one")
        encoded = self.work / "metric_one.huff"
        self.cli("huffman_encode.py", "--in", raw, "--dist", self.work / "metric_one.csv",
                 "--out", encoded)
        metrics = self.work / "new" / "metrics.csv"
        self.cli("source_code_metrics.py", "--raw", raw, "--code", encoded,
                 "--metrics", metrics)
        values = self.read_metrics(metrics)
        expected = [9 / 21, 1.0, 0.0, 0.0, 0.0]
        for observed, target in zip(values, expected):
            self.assertAlmostEqual(observed, target, delta=TOL)

    def test_metrics_uniform_256_bytes(self):
        data = bytes(range(256))
        raw, _ = self.make_pair(data, "metric_all")
        encoded = self.work / "metric_all.huff"
        self.cli("huffman_encode.py", "--in", raw, "--dist", self.work / "metric_all.csv",
                 "--out", encoded)
        metrics = self.work / "metric_all.metrics"
        self.cli("source_code_metrics.py", "--raw", raw, "--code", encoded,
                 "--metrics", metrics)
        values = self.read_metrics(metrics)
        expected = [256 / 1040, 8.0, 1.0, 8.0, 8.0]
        for observed, target in zip(values, expected):
            self.assertAlmostEqual(observed, target, delta=TOL)

    def test_metrics_nonuniform_against_independent_formula(self):
        data = bytes([0, 1, 2, 3, 0, 1, 2, 0, 0, 0])
        raw, _ = self.make_pair(data, "metric_nonuniform")
        encoded = self.work / "metric_nonuniform.huff"
        self.cli("huffman_encode.py", "--in", raw, "--dist", self.work / "metric_nonuniform.csv",
                 "--out", encoded)
        container = encoded.read_bytes()
        self.assertEqual(len(container), 31)
        self.assertEqual(struct.unpack_from("<I", container, 8)[0], 18)
        metrics = self.work / "metric_nonuniform.csv.out"
        self.cli("source_code_metrics.py", "--raw", raw, "--code", encoded,
                 "--metrics", metrics)
        values = self.read_metrics(metrics)
        probabilities = [0.5, 0.2, 0.2, 0.1]
        entropy_before = -sum(p * math.log2(p) for p in probabilities)
        # Stored payload is 7B 3C 00: three distinct bytes, each once.
        expected = [10 / 31, 18 / 10, entropy_before / 1.8, entropy_before, math.log2(3)]
        for observed, target in zip(values, expected):
            self.assertAlmostEqual(observed, target, delta=TOL)

    def test_metrics_rejects_inconsistent_or_dirty_inputs(self):
        data = b"\x00\xff" * 4
        good = self.encode_bytes(data, "pairs")
        raw = self.work / "pairs.bin"
        code = self.work / "pairs.huff"
        metrics = self.work / "pairs_metrics.csv"
        dirty_data = b"\x00\xff\x00"
        dirty = bytearray(self.encode_bytes(dirty_data, "dirty"))
        self.assertEqual((-struct.unpack_from("<I", dirty, 8)[0]) % 8, 5)
        dirty[-1] |= 1
        raw_dirty = self.work / "dirty.bin"
        dirty_path = self.work / "dirty_pad.huff"
        dirty_path.write_bytes(dirty)
        cases = [
            ("empty_raw", self.work / "empty_metrics.bin", code),
            ("empty_code", raw, self.work / "empty_metrics.huff"),
            ("same_length_other_raw", self.work / "other_pairs.bin", code),
            ("short_raw", self.work / "short_pairs.bin", code),
            ("long_raw", self.work / "long_pairs.bin", code),
            ("dirty_padding", raw_dirty, dirty_path),
            ("truncated_code", raw, self.work / "truncated_pairs.huff"),
        ]
        (self.work / "empty_metrics.bin").write_bytes(b"")
        (self.work / "empty_metrics.huff").write_bytes(b"")
        (self.work / "other_pairs.bin").write_bytes(b"\xff\x00" * 4)
        (self.work / "short_pairs.bin").write_bytes(data[:-1])
        (self.work / "long_pairs.bin").write_bytes(data + b"\x00")
        raw_dirty.write_bytes(dirty_data)
        (self.work / "truncated_pairs.huff").write_bytes(good[:-1])
        for name, raw_path, code_path in cases:
            with self.subTest(name=name):
                metrics.unlink(missing_ok=True)
                self.cli("source_code_metrics.py", "--raw", raw_path,
                         "--code", code_path, "--metrics", metrics, status=2)
                self.assertFalse(metrics.exists())

    def test_metrics_io_errors_and_path_conflicts(self):
        data = b"\x00\xff" * 4
        good = self.encode_bytes(data, "mio")
        raw = self.work / "mio.bin"
        code = self.work / "mio.huff"
        metrics = self.work / "mio_metrics.csv"
        missing = self.work / "missing"
        self.cli("source_code_metrics.py", "--raw", missing, "--code", code,
                 "--metrics", metrics, status=1)
        self.cli("source_code_metrics.py", "--raw", raw, "--code", missing,
                 "--metrics", metrics, status=1)
        self.cli("source_code_metrics.py", "--raw", raw, "--code", code,
                 "--metrics", self.work, status=1)
        original_raw, original_code = raw.read_bytes(), code.read_bytes()
        self.cli("source_code_metrics.py", "--raw", raw, "--code", code,
                 "--metrics", raw, status=2)
        self.cli("source_code_metrics.py", "--raw", raw, "--code", code,
                 "--metrics", code, status=2)
        self.cli("source_code_metrics.py", "--raw", raw, "--code", raw,
                 "--metrics", metrics, status=2)
        self.assertEqual(raw.read_bytes(), original_raw)
        self.assertEqual(code.read_bytes(), original_code)
        self.assertFalse(metrics.exists())
        self.assertEqual(len(good), 23)


def entry_zero():
    return b"\x00\x01\x00"


if __name__ == "__main__":
    unittest.main()
