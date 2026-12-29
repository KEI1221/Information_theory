"""2.3.1 Byte-wise Huffman encoder. Python 3.10+, standard library only."""
import argparse
import csv
import heapq
import math
import struct
import sys
from pathlib import Path


MAX_UINT32 = 0xFFFFFFFF
DIST_HEADERS = (["symbol", "P"], ["byte", "probability"])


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


def read_data(path):
    """Return nonempty raw bytes that fit the 32-bit orig_bytes field."""
    buf = path.read_bytes()
    check(buf, "input file is empty")
    check(len(buf) <= MAX_UINT32, "input is too large for a HUFF container")
    return buf


def read_probabilities(path, counts, total):
    """Read the 256-row CSV and verify it against the actual byte counts."""
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.reader(stream))
    check(len(rows) == 257 and rows[0] in DIST_HEADERS,
          "distribution needs a symbol,P header and 256 data rows")
    probabilities = []
    for symbol, row in enumerate(rows[1:]):
        check(len(row) == 2, f"distribution row {symbol} needs two fields")
        try:
            key = int(row[0])
            probability = float(row[1])
        except ValueError as exc:
            raise ValueError(f"distribution row {symbol} is not numeric") from exc
        check(key == symbol, "distribution must be sorted by symbol 0 to 255")
        check(math.isfinite(probability) and 0.0 <= probability <= 1.0,
              f"probability at symbol {symbol} is outside [0, 1]")
        observed = counts[symbol] / total
        check(abs(probability - observed) <= 1e-12,
              f"distribution does not match input at symbol {symbol}; regenerate it")
        probabilities.append(probability)
    check(abs(math.fsum(probabilities) - 1.0) <= 1e-10,
          "probabilities do not sum to 1")
    return probabilities


def build_codebook(probabilities):
    """Return {symbol: bit string}; ties use the smallest subtree symbol."""
    heap = []
    for symbol, probability in enumerate(probabilities):
        if probability > 0.0:
            heapq.heappush(heap, (probability, symbol, {symbol: ""}))
    check(heap, "no positive-probability symbols")
    while len(heap) > 1:
        weight0, first0, codes0 = heapq.heappop(heap)
        weight1, first1, codes1 = heapq.heappop(heap)
        # First out receives 0, second out receives 1.
        merged = {symbol: "0" + code for symbol, code in codes0.items()}
        merged.update({symbol: "1" + code for symbol, code in codes1.items()})
        heapq.heappush(heap, (weight0 + weight1, min(first0, first1), merged))
    book = next(iter(heap))[2]
    if len(book) == 1:
        only = next(iter(book))
        book[only] = "0"
    return book


def pack_codes(data, book):
    """Pack codewords MSB-first and return (payload, number of valid bits)."""
    codes = {symbol: (int(bits, 2), len(bits)) for symbol, bits in book.items()}
    payload = bytearray()
    accumulator = 0
    held = 0
    valid_bits = 0
    for symbol in data:
        value, width = codes[symbol]
        accumulator = (accumulator << width) | value
        held += width
        valid_bits += width
        check(valid_bits <= MAX_UINT32, "valid_bits exceeds the 32-bit field")
        while held >= 8:
            held -= 8
            payload.append((accumulator >> held) & 0xFF)
            accumulator &= (1 << held) - 1
    if held:
        payload.append((accumulator << (8 - held)) & 0xFF)
    return payload, valid_bits


def encode(raw, probabilities):
    """Build the complete HUFF container: header, codebook and packed payload."""
    check(raw, "input file is empty")
    check(len(raw) <= MAX_UINT32, "input is too large for a HUFF container")
    book = build_codebook(probabilities)
    check(1 <= len(book) <= 256, "invalid codebook size")
    payload, valid_bits = pack_codes(raw, book)
    header = bytearray(
        struct.pack("<4sIII", b"HUFF", len(raw), valid_bits, len(book)))
    for symbol in sorted(book):
        bits = book[symbol]
        width = len(bits)
        check(1 <= width <= 255, "codeword length does not fit in one byte")
        header.append(symbol)
        header.append(width)
        header.extend(int(bits, 2).to_bytes((width + 7) // 8, "big"))
    return bytes(header + payload)


def run(args):
    check_distinct([args.input, args.dist, args.output])
    raw = read_data(args.input)
    counts = [0] * 256
    for value in raw:
        counts[value] += 1
    probabilities = read_probabilities(args.dist, counts, len(raw))
    encoded = encode(raw, probabilities)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_bytes(encoded)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--in", dest="input", type=Path, required=True,
                        help="nonempty raw byte file to encode")
    parser.add_argument("--dist", type=Path, required=True,
                        help="matching byte probabilities CSV (symbol,P; 256 rows)")
    parser.add_argument("--out", dest="output", type=Path, required=True,
                        help="output HUFF container (header, codebook, packed stream)")
    args = parser.parse_args(argv)
    try:
        run(args)
    except (ValueError, csv.Error, struct.error, OverflowError) as exc:
        parser.error(str(exc))
    except OSError as exc:
        parser.exit(1, f"{parser.prog}: {exc}\n")


if __name__ == "__main__":
    main()
