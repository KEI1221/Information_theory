"""Measure empirical byte probabilities and binary DMS statistics."""
import argparse
import csv
from math import log2
from pathlib import Path


def measure(source):
    """Return the 256 probabilities, bit P(0), binary entropy and redundancy."""
    counts = [0] * 256
    with source.open("rb") as stream:
        while block := stream.read(65536):
            for b in block:
                counts[b] += 1
    size = sum(counts)
    if not size:
        raise ValueError("the input file is empty")
    probs = [n / size for n in counts]
    zeros = sum(n * (8 - b.bit_count()) for b, n in enumerate(counts))
    p0 = zeros / (8 * size)
    entropy = sum(-q * log2(q) for q in (p0, 1 - p0) if q > 0)
    return probs, p0, entropy, 1 - entropy


def write_csv(path, header, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(header)
        writer.writerows(rows)


def analyze(source, dist, metrics):
    paths = [source, dist, metrics]
    for i, path in enumerate(paths):
        for other in paths[:i]:
            if path.resolve() == other.resolve() or (
                    path.exists() and other.exists() and path.samefile(other)):
                raise ValueError("input and both outputs must be different files")
    probs, p0, entropy, redundancy = measure(source)
    write_csv(dist, ("symbol", "P"), enumerate(probs))
    write_csv(metrics, ("data_bit_P0", "H_binary_DMS", "redundancy"),
              [(p0, entropy, redundancy)])


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--in", "--input", dest="input", type=Path, required=True,
                        help="nonempty input file, 8 data bits per byte")
    parser.add_argument("--dist", type=Path, required=True,
                        help="output CSV: symbol,P (256 rows, 0 to 255)")
    parser.add_argument("--metrics", type=Path, required=True,
                        help="output CSV: data_bit_P0,H_binary_DMS,redundancy (bits/symbol for entropy)")
    args = parser.parse_args()
    try:
        analyze(args.input, args.dist, args.metrics)
    except (ValueError, csv.Error) as exc:
        parser.error(str(exc))
    except OSError as exc:
        parser.exit(1, f"{parser.prog}: {exc}\n")


if __name__ == "__main__":
    main()
