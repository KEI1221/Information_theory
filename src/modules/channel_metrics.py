# 2.2.2 信道计算模块

import argparse
import csv
import math
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
INPUT_PATH = PROJECT_ROOT / "data" / "src_bits.bin"
OUTPUT_PATH = PROJECT_ROOT / "data" / "ch_bits.bin"
METRICS_PATH = PROJECT_ROOT / "data" / "ch_metrics.csv"


# 将输入转换为列表，并验证其仅包含二进制值。
def _validated_bits(bits):
    values = list(bits)
    if any(bit not in (0, 1) for bit in values):
        raise ValueError("比特序列只能包含 0 和 1")
    return values


# 读取原始 BIN 字节，并按 MSB-first 转换为比特列表。
def read_bin_bits(file_path):
    path = Path(file_path)
    if not path.is_file():
        raise FileNotFoundError(f"输入文件不存在或不是普通文件：{path}")

    data = path.read_bytes()
    return [
        (byte >> shift) & 1
        for byte in data
        for shift in range(7, -1, -1)
    ]


# 根据比特序列计算信息熵，单位为 bit/二元消息。
def calculate_entropy(bits):
    values = _validated_bits(bits)
    if not values:
        return 0.0

    total = len(values)
    entropy = 0.0
    for bit in (0, 1):
        probability = values.count(bit) / total
        if probability > 0.0:
            entropy -= probability * math.log2(probability)
    return entropy


# 根据逐位配对的序列计算平均互信息量。
def calculate_mutual_information(input_bits, output_bits):
    x_bits = _validated_bits(input_bits)
    y_bits = _validated_bits(output_bits)
    if len(x_bits) != len(y_bits):
        raise ValueError("输入与输出比特序列长度不一致")
    if not x_bits:
        return 0.0

    total = len(x_bits)
    p_x = {bit: x_bits.count(bit) / total for bit in (0, 1)}
    p_y = {bit: y_bits.count(bit) / total for bit in (0, 1)}
    joint_counts = {(x, y): 0 for x in (0, 1) for y in (0, 1)}
    for x, y in zip(x_bits, y_bits):
        joint_counts[(x, y)] += 1

    mutual_information = 0.0
    for (x, y), count in joint_counts.items():
        if count == 0:
            continue
        p_xy = count / total
        mutual_information += p_xy * math.log2(p_xy / (p_x[x] * p_y[y]))
    return mutual_information


# 计算并返回输入熵 H(X)、输出熵 H(Y) 和平均互信息 I(X;Y)。
def calculate_metrics(input_bits, output_bits):
    x_bits = _validated_bits(input_bits)
    y_bits = _validated_bits(output_bits)
    if len(x_bits) != len(y_bits):
        raise ValueError("输入与输出比特序列长度不一致")

    return (
        calculate_entropy(x_bits),
        calculate_entropy(y_bits),
        calculate_mutual_information(x_bits, y_bits),
    )


# 将三个信道指标写入 CSV，并在需要时创建输出目录。
def save_metrics(metrics, output_path):
    if len(metrics) != 3:
        raise ValueError("metrics 必须依次包含 H(X)、H(Y) 和 I(X;Y)")

    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as output_file:
        writer = csv.writer(output_file)
        writer.writerow(("metric", "value", "unit"))
        for name, value in zip(("H(X)", "H(Y)", "I(X;Y)"), metrics):
            writer.writerow((name, f"{value:.10f}", "bit/二元消息"))


# 解析命令行参数，读取两组 BIN 数据并输出指标 CSV。
def main():
    parser = argparse.ArgumentParser(
        description="计算信道输入/输出的信息熵及平均互信息量。"
    )
    parser.add_argument(
        "--input",
        default=INPUT_PATH,
        help="信道输入 BIN 文件路径（默认：data/src_bits.bin）",
    )
    parser.add_argument(
        "--output",
        default=OUTPUT_PATH,
        help="信道输出 BIN 文件路径（默认：data/ch_bits.bin）",
    )
    parser.add_argument(
        "--metrics",
        default=METRICS_PATH,
        help="指标 CSV 输出路径（默认：data/ch_metrics.csv）",
    )
    args = parser.parse_args()

    try:
        input_bits = read_bin_bits(args.input)
        output_bits = read_bin_bits(args.output)
        metrics = calculate_metrics(input_bits, output_bits)
        save_metrics(metrics, args.metrics)
    except (OSError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
