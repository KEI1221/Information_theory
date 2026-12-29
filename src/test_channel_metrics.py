# 2.2.2单元测试 信道指标计算模块的单元测试。

import sys
import unittest
from pathlib import Path


MODULES_DIR = Path(__file__).resolve().parent / "modules"
sys.path.insert(0, str(MODULES_DIR))

from channel_metrics import calculate_metrics  # noqa: E402


# 测试熵和平均互信息量的计算结果。
class TestChannelMetrics(unittest.TestCase):

    # 输入输出完全相同时，三项指标均为 1。
    def test_completely_correlated(self):
        metrics = calculate_metrics([0, 0, 1, 1], [0, 0, 1, 1])
        self.assertAlmostEqual(metrics[0], 1.0)
        self.assertAlmostEqual(metrics[1], 1.0)
        self.assertAlmostEqual(metrics[2], 1.0)

    # 输入输出统计独立时，互信息量为 0。
    def test_statistically_independent(self):
        metrics = calculate_metrics([0, 0, 1, 1], [0, 1, 0, 1])
        self.assertAlmostEqual(metrics[0], 1.0)
        self.assertAlmostEqual(metrics[1], 1.0)
        self.assertAlmostEqual(metrics[2], 0.0)

    # 输入输出完全反向时，互信息量仍为 1。
    def test_completely_reversed(self):
        metrics = calculate_metrics([0, 0, 1, 1], [1, 1, 0, 0])
        self.assertAlmostEqual(metrics[0], 1.0)
        self.assertAlmostEqual(metrics[1], 1.0)
        self.assertAlmostEqual(metrics[2], 1.0)

    # 空序列的熵和互信息量均返回 0。
    def test_empty_sequences(self):
        self.assertEqual(calculate_metrics([], []), (0.0, 0.0, 0.0))

    # 输入输出长度不一致时应明确报错。
    def test_different_lengths_raise_error(self):
        with self.assertRaisesRegex(ValueError, "长度不一致"):
            calculate_metrics([0, 1], [0])


if __name__ == "__main__":
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(TestChannelMetrics)

    class ChineseTextTestResult(unittest.TextTestResult):
        # 将测试方法名转换为中文输出标签。
        TEST_LABELS = {
            "test_completely_correlated": "完全相关",
            "test_statistically_independent": "统计独立",
            "test_completely_reversed": "完全反向",
            "test_empty_sequences": "空序列",
            "test_different_lengths_raise_error": "长度不一致",
        }

        def getDescription(self, test):
            return self.TEST_LABELS.get(test._testMethodName, test._testMethodName)

    result = unittest.TextTestRunner(
        verbosity=2,
        resultclass=ChineseTextTestResult,
    ).run(suite)
    if result.wasSuccessful():
        print(f"\n测试全部通过，共 {result.testsRun} 项。")
    else:
        sys.exit(1)
