# 3.2.3 信道非理想场景仿真

import argparse
import csv
import random
from pathlib import Path

from bsc_channel import bsc_channel, bits_to_bytes, bytes_to_bits
from channel_metrics import calculate_entropy, calculate_mutual_information


SOURCE_RATE = 1.0
SOURCE_BIT_COUNT = 524288
SOURCE_DATA_PATH = Path(__file__).resolve().parents[2] / "data" / "src_bits_uniform.bin"
DEFAULT_OUTPUT_DIR = SOURCE_DATA_PATH.parent


# 读取原始 BIN 文件，并按 MSB-first 转换为比特列表。
def read_bin_bits(file_path):
    path = Path(file_path)
    if not path.is_file():
        raise FileNotFoundError(f"输入文件不存在或不是普通文件：{path}")
    return bytes_to_bits(path.read_bytes())


# 将比特序列打包为字节并保存为 BIN 文件。
def save_bin_bits(bits, file_path):
    path = Path(file_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(bits_to_bytes(bits))


# 生成 0、1 数量相等且顺序随机的均匀信源 BIN 文件。
def generate_uniform_source_file(file_path, bit_count, seed):
    if bit_count <= 0 or bit_count % 8 != 0:
        raise ValueError("信源比特数必须为正数且是 8 的倍数")

    source_bits = [0] * (bit_count // 2) + [1] * (bit_count // 2)
    random.Random(seed).shuffle(source_bits)
    save_bin_bits(source_bits, file_path)
    return source_bits


# 使用三重重复码编码输入比特。
def repetition_encode(bits):
    if any(bit not in (0, 1) for bit in bits):
        raise ValueError("输入序列只能包含 0 和 1")
    return [bit for bit in bits for _ in range(3)]


# 将每三个接收比特作为一组，通过多数表决译码。
def repetition_decode(bits):
    if len(bits) % 3 != 0:
        raise ValueError("译码输入比特数必须是 3 的倍数")
    if any(bit not in (0, 1) for bit in bits):
        raise ValueError("输入序列只能包含 0 和 1")

    decoded_bits = []
    for offset in range(0, len(bits), 3):
        group = bits[offset:offset + 3]
        decoded_bits.append(1 if sum(group) >= 2 else 0)
    return decoded_bits


# 根据源、编码和信道输出序列计算六项场景指标。
def calculate_scenario_metrics(source_bits, encoded_bits, channel_output_bits, decoded_bits):
    source_count = len(source_bits)
    encoded_count = len(encoded_bits)

    if source_count == 0:
        raise ValueError("输入信源序列为空，无法计算信道数据率")
    if encoded_count != 3 * source_count:
        raise ValueError("编码后比特数必须是信源比特数的 3 倍")
    if len(channel_output_bits) != encoded_count:
        raise ValueError("信道输出比特数必须与信道输入比特数相同")
    if len(decoded_bits) != source_count:
        raise ValueError("译码后比特数必须与原始信源比特数相同")

    # 信源为均匀二元信源，熵为 1 bit/信源符号。
    source_information_rate = SOURCE_RATE * 1.0
    transmission_time = source_count / SOURCE_RATE
    channel_rate = encoded_count / transmission_time

    encoded_entropy = calculate_entropy(encoded_bits)
    channel_output_entropy = calculate_entropy(channel_output_bits)
    mutual_information = calculate_mutual_information(encoded_bits, channel_output_bits)
    error_count = sum(source != decoded for source, decoded in zip(source_bits, decoded_bits))
    error_rate = error_count / source_count

    return [
        ("R_S", source_information_rate, "信息比特/秒"),
        ("r_c", channel_rate, "数据比特/秒"),
        ("R_ci", channel_rate * encoded_entropy, "信息比特/秒"),
        ("R_co", channel_rate * channel_output_entropy, "信息比特/秒"),
        ("R_I", channel_rate * mutual_information, "信息比特/秒"),
        ("e_r", error_rate, "无量纲"),
    ]


# 将六项指标写入 UTF-8 编码的 CSV 文件。
def save_metrics(metrics, output_path):
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as output_file:
        writer = csv.writer(output_file)
        writer.writerow(("metric", "value", "unit"))
        for name, value, unit in metrics:
            writer.writerow((name, f"{value:.10f}", unit))


# 解析参数并串联信源、重复码、BSC、译码和指标计算流程。
def main():
    parser = argparse.ArgumentParser(
        description="运行三重重复码与 BSC 信道非理想场景仿真。"
    )
    parser.add_argument(
        "--output-dir",
        default=DEFAULT_OUTPUT_DIR,
        help="仿真输出目录（默认：data/）",
    )
    parser.add_argument(
        "--p",
        type=float,
        required=True,
        help="BSC 错误传递概率，范围为 [0, 1]",
    )
    parser.add_argument(
        "--seed",
        type=int,
        required=True,
        help="随机数种子",
    )
    args = parser.parse_args()

    if not 0.0 <= args.p <= 1.0:
        parser.error("--p 必须在 [0, 1] 范围内")

    try:
        generate_uniform_source_file(
            SOURCE_DATA_PATH,
            SOURCE_BIT_COUNT,
            args.seed,
        )
        source_bits = read_bin_bits(SOURCE_DATA_PATH)
        encoded_bits = repetition_encode(source_bits)
        channel_output_bits = bsc_channel(encoded_bits, args.p, args.seed)
        decoded_bits = repetition_decode(channel_output_bits)

        if len(encoded_bits) != 3 * len(source_bits):
            raise ValueError("重复码编码长度检查失败")
        if len(channel_output_bits) != len(encoded_bits):
            raise ValueError("信道前后比特数不一致")
        if len(decoded_bits) != len(source_bits):
            raise ValueError("译码输出长度与原始信源长度不一致")

        output_dir = Path(args.output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        save_bin_bits(encoded_bits, output_dir / "channel_encoded_nonideal.bin")
        save_bin_bits(channel_output_bits, output_dir / "channel_output_nonideal.bin")
        save_bin_bits(decoded_bits, output_dir / "decoded_nonideal.bin")

        metrics = calculate_scenario_metrics(
            source_bits,
            encoded_bits,
            channel_output_bits,
            decoded_bits,
        )
        save_metrics(metrics, output_dir / "scenario_channel_nonideal.csv")
    except (OSError, ValueError) as error:
        parser.error(str(error))

    print(f"已生成均匀信源文件: {SOURCE_DATA_PATH}")
    print(f"信源比特数: {len(source_bits)}")
    print(f"编码后信道输入比特数: {len(encoded_bits)}")
    print(f"信道输出比特数: {len(channel_output_bits)}")
    print(f"译码后比特数: {len(decoded_bits)}")
    print("测试指标:")
    for name, value, unit in metrics:
        print(f"  {name} = {value:.10f} {unit}")


if __name__ == "__main__":
    main()
