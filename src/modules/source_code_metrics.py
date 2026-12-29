"""2.3.3 Source-coding metrics for one original file and its clean HUFF container."""
import argparse
import csv
import math
import struct
import sys
from collections import Counter
from pathlib import Path


MAX_UINT32 = 0xFFFFFFFF
FIELDS = ["compression_ratio", "avg_code_length", "coding_efficiency",
          "H_before", "H_after"]


def check(condition, message):
    """Raise a validation error (CLI exit status 2) when condition is false."""
    if not condition:
        raise ValueError(message)


def check_distinct(paths):
    """Reject aliases of the same file, including hard links and symlinks."""
    for index, path in enumerate(paths):
        for other in paths[:index]:
            same = path.resolve() == other.resolve()
            if not same and path.exists() and other.exists():
                same = path.samefile(other)
            check(not same, "inputs and outputs must use different files")


def parse_huff(buf):
    """Validate HUFF and return orig_bytes, valid_bits, book, payload."""
    check(len(buf) >= 16, "truncated HUFF header")
    magic, original_size, valid_bits, entry_count = struct.unpack_from(
        "<4sIII", buf, 0)
    check(magic == b"HUFF", "bad HUFF magic")
    check(0 < original_size <= MAX_UINT32, "orig_bytes must be positive")
    check(0 < valid_bits <= MAX_UINT32, "valid_bits must be positive")
    check(1 <= entry_count <= 256, "codebook_n must be in [1, 256]")
    position = 16
    book = {}
    symbols = set()
    for _ in range(entry_count):
        check(position + 2 <= len(buf), "truncated codebook entry")
        symbol, width = buf[position], buf[position + 1]
        check(symbol not in symbols, "duplicate symbol in codebook")
        check(width >= 1, "code length must be positive")
        end = position + 2 + (width + 7) // 8
        check(end <= len(buf), "truncated codeword")
        value = int.from_bytes(buf[position + 2:end], "big")
        check(value < (1 << width),
              "unused high bits of a codeword must be zero")
        code = format(value, f"0{width}b")
        conflict = any(code.startswith(old) or old.startswith(code)
                       for old in book)
        check(not conflict, "codebook contains a prefix conflict")
        book[code] = symbol
        symbols.add(symbol)
        position = end

    payload = buf[position:]
    required = (valid_bits + 7) // 8
    check(len(payload) == required,
          "packed payload length does not match valid_bits")
    padding = (-valid_bits) % 8
    if padding:
        check(payload[-1] & ((1 << padding) - 1) == 0,
              "low padding bits of the final payload byte must be zero")
    return original_size, valid_bits, book, payload


def decode_stream(valid_bits, book, payload):
    """Decode the clean code stream; return None if it is not strictly decodable."""
    prefixes = {code[:length] for code in book
                for length in range(1, len(code))}
    decoded = bytearray()
    current = ""
    for index in range(valid_bits):
        byte = payload[index >> 3]
        bit = (byte >> (7 - (index & 7))) & 1
        current += "1" if bit else "0"
        symbol = book.get(current)
        if symbol is not None:
            decoded.append(symbol)
            current = ""
        elif current not in prefixes:
            return None
    return None if current else bytes(decoded)


def entropy(data):
    """Empirical zero-order entropy in bits per byte/symbol; 0 log 0 is 0."""
    total = len(data)
    counts = Counter(data)
    return math.fsum(-(count / total) * math.log2(count / total)
                     for count in counts.values()) + 0.0


def measure(raw, container):
    """Validate the pair and return the five metrics in CSV column order."""
    original_size, valid_bits, book, payload = parse_huff(container)
    check(original_size == len(raw),
          "raw file length differs from orig_bytes in the HUFF header")
    check(decode_stream(valid_bits, book, payload) == raw,
          "raw bytes and HUFF code stream are not from the same encoding")
    average_length = valid_bits / original_size
    entropy_before = entropy(raw)
    efficiency = entropy_before / average_length
    compression_ratio = original_size / len(container)
    entropy_after = entropy(payload)
    return (compression_ratio, average_length, efficiency,
            entropy_before, entropy_after)


def run(args):
    check_distinct([args.raw, args.code, args.metrics])
    raw = args.raw.read_bytes()
    check(raw, "raw input file is empty")
    check(len(raw) <= MAX_UINT32,
          "raw input is too large for a HUFF container")
    container = args.code.read_bytes()
    check(container, "encoded input file is empty")
    values = measure(raw, container)
    args.metrics.parent.mkdir(parents=True, exist_ok=True)
    with args.metrics.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(FIELDS)
        writer.writerow(values)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--raw", type=Path, required=True,
                        help="original nonempty file encoded by huffman_encode.py")
    parser.add_argument("--code", type=Path, required=True,
                        help="clean HUFF container from the same encoding")
    parser.add_argument("--metrics", type=Path, required=True,
                        help="output CSV: compression_ratio,avg_code_length,coding_efficiency,H_before,H_after")
    args = parser.parse_args(argv)
    try:
        run(args)
    except (ValueError, csv.Error, struct.error, OverflowError) as exc:
        parser.error(str(exc))
    except OSError as exc:
        parser.exit(1, f"{parser.prog}: {exc}\n")


if __name__ == "__main__":
    main()
