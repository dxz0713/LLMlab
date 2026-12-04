from unittest import TestCase

from src.value import evaluate


class TestValue(TestCase):
    def test_terminal(self):
        self.assertEqual(evaluate([[(-2, None), (2, None)]], [[0.75, 0.25]], 1),
                         ([-1], [[-2, 2]]))

    def test_shared_successor(self):
        model = [[(1, 1), (-1, 1)], [(2, None), (6, None)]]
        v, q = evaluate(model, [[0.25, 0.75], [0.5, 0.5]], 0.5)
        self.assertEqual(q, [[3, 1], [2, 6]])
        self.assertEqual(v, [1.5, 4])

    def test_mixed_branches(self):
        model = [[(1, None), (0, 2), (3, 1)], [(-2, 2)], [(4, None)]]
        pi = [[0.25, 0.25, 0.5], [1], [1]]
        self.assertEqual(evaluate(model, pi, 1)[0], [3.75, 2, 4])
        self.assertEqual(evaluate(model, pi, 0)[0], [1.75, -2, 4])
