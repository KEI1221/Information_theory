"""Generate an MSB-first, bit-packed binary memoryless source."""
import argparse
from pathlib import Path
from random import Random


def generate(p0, size, output, seed=None):
    """Write exactly size bytes, using one independent draw per bit."""
    if not 0 <= p0 <= 1:
        raise ValueError("p0 must be in [0, 1]")
    if size <= 0:
        raise ValueError("size must be a positive number of bytes")
    rng = Random(seed)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("wb") as stream:
        while size:
            block = bytearray(min(size, 65536))
            for i in range(len(block)):
                value = 0
                for _ in range(8):
                    bit = int(rng.random() >= p0)
                    value = (value << 1) | bit
                block[i] = value
            stream.write(block)
            size -= len(block)


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--p0", "--p_0", type=float, required=True,
                        help="probability of a zero bit, from 0 to 1")
    parser.add_argument("--size", type=int, required=True,
                        help="positive output length in bytes")
    parser.add_argument("--seed", type=int, help="optional integer for repeatable sampling")
    parser.add_argument("--out", "--output", dest="output", type=Path, required=True,
                        help="output file, 8 bits per byte, no header or padding")
    args = parser.parse_args()
    try:
        generate(args.p0, args.size, args.output, args.seed)
    except ValueError as exc:
        parser.error(str(exc))
    except OSError as exc:
        parser.exit(1, f"{parser.prog}: {exc}\n")


if __name__ == "__main__":
    main()
