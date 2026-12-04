from itertools import product
from random import Random
import unittest

from src.toy import rollout, state_id, success_probability, train, transition


class TestToy(unittest.TestCase):
    def test_reward_table(self):
        for prompt, first, second in product(range(2), repeat=3):
            self.assertEqual(transition(prompt, (), first), ((first,), 0.5 * (first == prompt), False))
            self.assertEqual(transition(prompt, (first,), second),
                             ((first, second), int((first, second) == (prompt, 1-prompt)), True))

    def test_invalid_step(self):
        for prefix, token in [((0, 1), 0), ((), 2)]:
            with self.assertRaises(ValueError):
                transition(1, prefix, token)

    def test_state_encoding(self):
        states = [state_id(p, h) for p in (0, 1) for h in ((), (0,), (1,))]
        self.assertEqual(states, list(range(6)))

    def test_sampling(self):
        rng = Random(31)
        table = [[0, 1.098612288668]] * 6
        counts = [0, 0]
        for _ in range(1500):
            states, actions, rewards = rollout(table, 1, rng)
            a, b = actions
            self.assertEqual(states, [3, 4 + a])
            self.assertEqual(rewards, [0.5 * (a == 1), int((a, b) == (1, 0))])
            counts[0] += a
            counts[1] += b
        for count in counts:
            self.assertLess(abs(count / 1500 - 0.75), 0.05)

    def test_success_probability(self):
        table = [[0.0, 0.0] for _ in range(6)]
        table[3] = [0.0, 0.6931471805599453]
        table[5] = [1.0986122886681098, 0.0]
        self.assertAlmostEqual(success_probability(table, 1), 0.5)
        self.assertEqual(success_probability(table, 0), 0.25)

    def test_initial_policy(self):
        table = train(0)
        self.assertEqual(table, [[0, 0]] * 6)
        self.assertEqual(len({id(row) for row in table}), 6)

    def test_one_episode_matches_hand_calculation(self):
        expected = [[0.0, 0.0] for _ in range(6)]
        expected[3] = [-0.15, 0.15]
        expected[5] = [0.1, -0.1]
        actual = train(1, rate=0.2, seed=0, estimator="rtg")
        for actual_row, expected_row in zip(actual, expected, strict=True):
            for value, target in zip(actual_row, expected_row, strict=True):
                self.assertAlmostEqual(value, target)

    def test_reproducible(self):
        self.assertEqual(train(40, seed=12), train(40, seed=12))

    def test_learns_both_prompts(self):
        for seed in (2, 7, 19):
            table = train(seed=seed)
            for prompt in (0, 1):
                self.assertGreater(success_probability(table, prompt), 0.90)

    def test_full_estimator_also_learns(self):
        for seed in (2, 7, 19):
            table = train(seed=seed, estimator="full")
            for prompt in (0, 1):
                self.assertGreater(success_probability(table, prompt), 0.90)
