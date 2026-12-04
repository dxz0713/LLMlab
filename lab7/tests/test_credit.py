from itertools import product
from unittest import TestCase

from src.policy import probabilities, gradient
from src.toy import trajectory_weights, transition, state_id


class TestCredit(TestCase):
    def test_weights(self):
        self.assertEqual(trajectory_weights([0.5, 0], "full"), [0.5, 0.5])
        self.assertEqual(trajectory_weights([0.5, 0], "rtg"), [0.5, 0])
        self.assertEqual(trajectory_weights([-1, 2, 4], "rtg"), [5, 6, 4])

    def test_unknown_estimator(self):
        with self.assertRaises(ValueError):
            trajectory_weights([0], "other")

    def test_empty_weights(self):
        for mode in ("full", "rtg"):
            self.assertEqual(trajectory_weights([], mode), [])

    def test_expected_gradient(self):
        table = [[0.3, -0.4], [0, 1], [2, 0], [0, 0], [1, -1], [2, 1]]

        def objective():
            prob = list(map(probabilities, table))
            return sum(0.5 * prob[3*p][p] * (0.5 + prob[3*p+1+p][1-p])
                       for p in range(2))

        for mode in ("full", "rtg"):
            expected = [[0, 0] for _ in table]
            for p, a, b in product(range(2), repeat=3):
                prefix, r0, _ = transition(p, (), a)
                _, r1, _ = transition(p, prefix, b)
                states = [state_id(p, ()), state_id(p, prefix)]
                mass = 0.5
                for s, token in zip(states, (a, b)):
                    mass *= probabilities(table[s])[token]
                g = gradient(table, states, [a, b], trajectory_weights([r0, r1], mode))
                for i, row in enumerate(g):
                    for j, x in enumerate(row):
                        expected[i][j] += mass * x
            for i, row in enumerate(table):
                for j, old in enumerate(row):
                    row[j] = old + 1e-5
                    plus = objective()
                    row[j] = old - 1e-5
                    minus = objective()
                    row[j] = old
                    self.assertAlmostEqual(expected[i][j], (plus-minus)/2e-5, places=7)
