"""2.3.2 Strict Huffman decoder with an optional failure-only estimate."""
import argparse
import struct
import sys
from pathlib import Path


MAX_UINT32 = 0xFFFFFFFF


def check(condition, message):
    """Raise a format error (CLI exit status 2) when condition is false."""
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


def decode_strict(original_size, valid_bits, book, payload):
    """Decode only valid_bits; return (bytes_or_none, diagnostic_or_none)."""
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
            return bytes(decoded), "INVALID_CODE"
    if current or len(decoded) != original_size:
        message = (f"DECODE_FAIL bytes={len(decoded)} "
                   f"expected={original_size} residual={len(current)}")
        return bytes(decoded), message
    return bytes(decoded), None


def fixed_estimate(partial, original_size):
    """Keep complete decoded bytes, then truncate or zero-pad to orig_bytes."""
    return partial[:original_size].ljust(original_size, b"\x00")


def run(args):
    paths = [args.input, args.output]
    if args.estimate is not None:
        paths.append(args.estimate)
    check_distinct(paths)
    container = args.input.read_bytes()
    check(container, "input file is empty")
    original_size, valid_bits, book, payload = parse_huff(container)
    decoded, diagnostic = decode_strict(
        original_size, valid_bits, book, payload)
    if diagnostic is not None:
        if args.estimate is not None:
            args.estimate.parent.mkdir(parents=True, exist_ok=True)
            args.estimate.write_bytes(fixed_estimate(decoded, original_size))
        print(diagnostic, file=sys.stderr)
        raise SystemExit(3)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_bytes(decoded)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--in", dest="input", type=Path, required=True,
                        help="HUFF container produced by huffman_encode.py")
    parser.add_argument("--out", dest="output", type=Path, required=True,
                        help="decoded raw file; written only after strict success")
    parser.add_argument("--estimate", type=Path,
                        help="optional failure-only fixed-length estimate, never a normal output")
    args = parser.parse_args(argv)
    try:
        run(args)
    except (ValueError, struct.error, OverflowError) as exc:
        parser.error(str(exc))
    except OSError as exc:
        parser.exit(1, f"{parser.prog}: {exc}\n")


if __name__ == "__main__":
    main()
