import unittest

from src.policy import returns


class TestReturns(unittest.TestCase):
    def test_delayed_reward(self):
        self.assertEqual(returns([0, 0, 4], 0.5), [1, 2, 4])

    def test_signed_rewards(self):
        self.assertEqual(returns([2, -3, 4], 1), [3, 1, 4])

    def test_no_discounted_future(self):
        self.assertEqual(returns([2, -3], 0), [2, -3])

    def test_empty(self):
        self.assertEqual(returns([], 0.9), [])

    def test_input_is_not_modified(self):
        rewards = [1, 2]
        result = returns(rewards, 0.5)
        self.assertEqual(result, [2, 2])
        self.assertEqual(rewards, [1, 2])
        self.assertIsNot(result, rewards)
