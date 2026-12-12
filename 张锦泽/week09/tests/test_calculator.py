import unittest

from calculator import CalculationError, calculate


class CalculatorTests(unittest.TestCase):
    def test_precedence_and_parentheses(self):
        self.assertEqual(calculate("18 + 25 * 3"), "93")
        self.assertEqual(calculate("(18 + 25) * 3"), "129")
        self.assertEqual(calculate("12 / (2 + 4)"), "2")

    def test_decimal_precision(self):
        self.assertEqual(calculate("0.1 + 0.2"), "0.3")
        self.assertEqual(calculate("1 / 3"), "0.3333333333333333333333333333")
        self.assertEqual(calculate("12345678901234567890 + 1"), "12345678901234567891")

    def test_signs_powers_and_scientific_notation(self):
        for expression, expected in {"-3 * (2 + 4)": "-18", "2 ** 10": "1024",
                                      "2 ** -3": "0.125", "-2 ** 2": "-4",
                                      "1.5e2 / 3": "50", "-0.0": "0"}.items():
            with self.subTest(expression=expression):
                self.assertEqual(calculate(expression), expected)

    def test_division_by_zero_and_undefined_power(self):
        for expression in ("1 / 0", "1 / (2 - 2)", "0 ** -1", "0 ** 0"):
            with self.subTest(expression=expression), self.assertRaises(CalculationError):
                calculate(expression)

    def test_rejects_python_code_and_unsupported_syntax(self):
        for expression in ("__import__('os').getcwd()", "(1).__class__", "[1, 2]", "True + 1",
                           "abs(-1)", "x + 1", "1 < 2", "2 ^ 3", "3 // 2", "'3' * 5"):
            with self.subTest(expression=expression), self.assertRaises(CalculationError):
                calculate(expression)

    def test_rejects_bad_input_and_syntax(self):
        for expression in (None, 1, "", "  ", "1 +", "(1 + 2", "1; 2"):
            with self.subTest(expression=expression), self.assertRaises(CalculationError):
                calculate(expression)

    def test_resource_limits(self):
        for expression in ("1" * 201, "+".join(["1"] * 40), "2 ** 101", "2 ** 0.5",
                           "1e101", "1e-101", "1e100 * 10"):
            with self.subTest(expression=expression), self.assertRaises(CalculationError):
                calculate(expression)
        self.assertEqual(calculate("1e100 / 1e100"), "1")


if __name__ == "__main__":
    unittest.main()
