import math
import unittest

from src.policy import gradient, probabilities


class TestPolicy(unittest.TestCase):
    def test_large_logits(self):
        for shift in (-1000, 1000):
            p = probabilities([shift, shift + math.log(2), shift])
            for actual, expected in zip(p, [0.25, 0.5, 0.25], strict=True):
                self.assertAlmostEqual(actual, expected)

    def test_ascent_sign(self):
        self.assertEqual(gradient([[0, 0]], [0], [1], [2]), [[-1, 1]])

    def test_repeated_states_finite_difference(self):
        table = [[0.3, -1, 2], [4, 3, 1], [1, 0, 1]]
        states, actions, weights = [1, 0, 1], [2, 0, 1], [0.3, -2, 1.5]

        def objective():
            value = 0
            for s, a, w in zip(states, actions, weights):
                value += w * (table[s][a] - math.log(sum(map(math.exp, table[s]))))
            return value

        original = [row[:] for row in table]
        grad = gradient(table, states, actions, weights)
        self.assertEqual(table, original)
        eps = 1e-5
        for i, row in enumerate(table):
            for j, x in enumerate(row):
                row[j] = x + eps
                plus = objective()
                row[j] = x - eps
                minus = objective()
                row[j] = x
                self.assertAlmostEqual(grad[i][j], (plus - minus) / (2 * eps), places=7)
