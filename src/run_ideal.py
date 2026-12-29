"""3.2.1 理想场景复测。通过命令行调用四个模块，数据全部通过文件交换。"""
import argparse
import csv
import math
import platform
import subprocess
import sys
from pathlib import Path

SRC = Path(__file__).resolve().parent
TOL = 1e-12


def save_csv(path, header, rows):
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(header.split(","))
        writer.writerows(rows)


def metrics(path, fields):
    with path.open(encoding="utf-8-sig", newline="") as f:
        row, = csv.DictReader(f)
    return [float(row[key]) for key in fields.split(",")]


def verify(label, actual, expected):
    if not math.isclose(actual, expected, rel_tol=0, abs_tol=TOL):
        raise ValueError(f"{label} 实测 {actual}，预期 {expected}")


def paired_info(x, y):
    # 按位统计 00、01、10、11，以联合分布独立核对信宿与信源的互信息。
    cells = [0] * 4
    for u, v in zip(x, y):
        for k in range(8):
            cells[2 * ((u >> k) & 1) + ((v >> k) & 1)] += 1
    total = 8 * len(x)
    info = 0.0
    for i, count in enumerate(cells):
        if count:
            nx = cells[i & 2] + cells[(i & 2) + 1]
            ny = cells[i & 1] + cells[(i & 1) + 2]
            info += count / total * math.log2(count * total / (nx * ny))
    return cells, info


def simulate(args, log):
    d = args.out.resolve()
    source = args.source_dir.resolve()
    channel = args.channel_dir.resolve()
    ns = args.size * 8
    rs = 1.0

    def record(message):
        print(message, file=log, flush=True)

    def call(folder, script, *params):
        program = folder / script
        if not program.is_file():
            raise FileNotFoundError(program)
        argv = list(map(str, params))
        location = folder.relative_to(SRC) if folder.is_relative_to(SRC) else Path(folder.name)
        record(f"python {location.as_posix()}/{script} " + " ".join(argv))
        subprocess.run([sys.executable, str(program), *argv], cwd=d, check=True)

    record(f"Python {platform.python_version()} | 3.2.1 | rs=1 | p0=0.5 | p=0 | uncoded")
    record("Channel: " + (channel.relative_to(SRC).as_posix() if channel.is_relative_to(SRC) else channel.name))
    call(source, "dms_source.py", "--p0", 0.5, "--size", args.size,
         "--seed", args.seed, "--out", "src_bits.bin")
    call(source, "source_metrics.py", "--in", "src_bits.bin", "--dist", "src_dist.csv",
         "--metrics", "src_metrics.csv")
    call(channel, "bsc_channel.py", "--in", "src_bits.bin", "--p", 0, "--seed", args.seed + 1,
         "--valid-bits", ns, "--out", "ch_bits.bin")
    call(channel, "channel_metrics.py", "--xin", "src_bits.bin", "--yin", "ch_bits.bin",
         "--valid-bits", ns, "--metrics", "ch_metrics.csv")

    x = (d / "src_bits.bin").read_bytes()
    y = (d / "ch_bits.bin").read_bytes()
    if len(x) != args.size or len(y) != len(x):
        raise ValueError(f"文件长度错误，预期 {args.size} 字节，收发分别为 {len(x)} 和 {len(y)} 字节")
    cells, ri_pair = paired_info(x, y)
    errors = sum((u ^ v).bit_count() for u, v in zip(x, y))
    zeros = cells[0] + cells[1]
    record(f"Ns={ns} | zeros={zeros} | ones={ns-zeros} | pairs(00,01,10,11)={cells}")
    record(f"errors={errors} | byte_equal={x == y}")
    if x != y or errors != cells[1] + cells[2]:
        raise ValueError(f"理想信道出现 {errors} 个误比特，请检查文件与模块")

    q, hs, redundancy = metrics(d / "src_metrics.csv", "data_bit_P0,H_binary_DMS,redundancy")
    hx, hy, ixy = metrics(d / "ch_metrics.csv", "H_input,H_output,I_xy")
    verify("P(0)", q, zeros / ns)
    verify("H(S)", hs, sum(-p * math.log2(p) for p in (q, 1 - q) if p))
    verify("冗余度", redundancy, 1 - hs)
    for label, value in [("H(X)", hx), ("H(Y)", hy), ("I(X,Y)", ixy)]:
        verify(label, value, hs)

    # 本场景无编码，信源字节流直接进入信道，信道输出直接交给信宿。
    nc = 8 * len(x)
    duration = ns / rs
    rc = nc / duration
    rates = [rs * hs, rc, rc * hx, rc * hy, rc * ixy, errors / ns]
    verify("R_I", rates[4], rs * ri_pair)
    expected = [1, 1, 1, 1, 1, 0]
    keys = ["R_S", "r_c", "R_ci", "R_co", "R_I", "e_r"]
    units = ["信息比特/秒", "数据比特/秒", "信息比特/秒", "信息比特/秒", "信息比特/秒", "无量纲"]
    save_csv(d / "comparison.csv", "metric,unit,theory,measured,absolute_error",
             [(k, u, t, m, abs(t - m)) for k, u, t, m in zip(keys, units, expected, rates)])
    save_csv(d / "summary.csv",
             "case,Ns,n,Nc,Rs,rc,Rci,Rco,R_BSC,BER_rep,RI_pair,er_fixed,RI_fixed,status,er",
             [[1, ns, ns, nc, *rates[:5], "NA", rs * ri_pair, "NA", "NA", "OK", rates[5]]])
    record(f"T={duration} s | Nc={nc} | RI_pair={rs * ri_pair} | status=OK")


def main():
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    p.add_argument("--out", type=Path, required=True, help="新建的结果目录，不能已存在")
    p.add_argument("--size", type=int, default=65536, help="信源字节数，默认 65536")
    p.add_argument("--seed", type=int, default=20261224, help="信源种子，信道种子为该值加 1")
    p.add_argument("--source-dir", type=Path, default=SRC / "modules", help="成员 A 两个脚本的目录")
    p.add_argument("--channel-dir", type=Path, default=SRC / "modules", help="成员 B 的两个信道脚本所在目录，默认 src/modules")
    args = p.parse_args()
    if args.size <= 0 or args.out.exists():
        p.error("字节数须为正，输出目录须为新路径")
    for directory, scripts in (
        (args.source_dir, ("dms_source.py", "source_metrics.py")),
        (args.channel_dir, ("bsc_channel.py", "channel_metrics.py")),
    ):
        for script in scripts:
            if not (directory / script).is_file():
                p.exit(1, f"缺少 {script}，请用 --source-dir 或 --channel-dir 指定模块所在目录。\n")
    try:
        args.out.mkdir(parents=True)
        with (args.out / "run.log").open("w", encoding="utf-8", newline="\n") as log:
            simulate(args, log)
    except subprocess.CalledProcessError as exc:
        p.exit(exc.returncode, f"模块失败：{exc.cmd[1]}\n")
    except OSError as exc:
        p.exit(1, f"{exc}\n")
    except (ValueError, KeyError, TypeError, csv.Error) as exc:
        p.error(str(exc))
    print(f"3.2.1 复测通过，六项对照见 {args.out / 'comparison.csv'}")


if __name__ == "__main__":
    main()
