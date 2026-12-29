# 2.2.1 二元对称信道（BSC）模块

import argparse
import random
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
INPUT_PATH = PROJECT_ROOT / "data" / "src_bits.bin"
OUTPUT_PATH = PROJECT_ROOT / "data" / "ch_bits.bin"
RANDOM_SEED = 42


# 对输入比特逐位独立地按概率 p 翻转，并返回输出比特列表。
def bsc_channel(input_bits, p, seed=None):
    if not 0.0 <= p <= 1.0:
        raise ValueError("错误传递概率 p 必须在 [0, 1] 范围内")

    rng = random.Random(seed)
    output_bits = []
    for bit in input_bits:
        if bit not in (0, 1):
            raise ValueError("输入序列只能包含 0 和 1")
        output_bits.append(1 - bit if rng.random() < p else bit)
    return output_bits


# 按高位优先（MSB-first）将字节序列拆分为比特列表。
def bytes_to_bits(data):
    return [
        (byte >> shift) & 1
        for byte in data
        for shift in range(7, -1, -1)
    ]


# 将比特列表按高位优先打包为原始字节序列。
def bits_to_bytes(bits):
    if len(bits) % 8 != 0:
        raise ValueError("比特数量必须是 8 的整数倍，才能打包为字节")

    packed = bytearray()
    for offset in range(0, len(bits), 8):
        byte = 0
        for bit in bits[offset:offset + 8]:
            if bit not in (0, 1):
                raise ValueError("输入序列只能包含 0 和 1")
            byte = (byte << 1) | bit
        packed.append(byte)
    return bytes(packed)


# 解析命令行参数，读取输入文件并写出信道输出文件。
def main():
    parser = argparse.ArgumentParser(
        description=(
            "使用二元对称信道（BSC）处理 BIN 比特序列；"
            "默认读取 data/src_bits.bin 并写入 data/ch_bits.bin，随机种子固定为 42。"
        )
    )
    parser.add_argument(
        "--input",
        default=INPUT_PATH,
        help="输入 BIN 文件路径（默认：data/src_bits.bin）",
    )
    parser.add_argument(
        "--output",
        default=OUTPUT_PATH,
        help="输出 BIN 文件路径（默认：data/ch_bits.bin）",
    )
    parser.add_argument("--p", required=True, type=float, help="错误传递概率，范围为 [0, 1]")
    args = parser.parse_args()

    if not 0.0 <= args.p <= 1.0:
        parser.error("--p 必须在 [0, 1] 范围内")

    input_path = Path(args.input)
    if not input_path.is_file():
        parser.error(f"输入文件不存在或不是普通文件：{input_path}")

    try:
        input_data = input_path.read_bytes()
    except OSError as error:
        parser.error(f"无法读取输入文件：{error}")

    input_bits = bytes_to_bits(input_data)
    output_bits = bsc_channel(input_bits, args.p, RANDOM_SEED)
    output_data = bits_to_bytes(output_bits)

    if len(output_bits) != len(input_bits) or len(output_data) != len(input_data):
        parser.error("处理前后比特数量或字节数不一致")

    output_path = Path(args.output)
    try:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_bytes(output_data)
    except OSError as error:
        parser.error(f"无法写入输出文件：{error}")


if __name__ == "__main__":
    main()
