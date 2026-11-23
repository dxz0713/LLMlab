"""A two-token response to a binary prompt."""
from random import Random

from .policy import gradient, probabilities, returns


def transition(prompt, prefix, action):
    """Append a token and return (new prefix, immediate reward, done)."""
    # TODO: see lab7.md
    raise NotImplementedError


def state_id(prompt, prefix):
    """Encode a live prefix and its prompt in a six-row policy table."""
    # TODO: see lab7.md
    raise NotImplementedError


def rollout(logits, prompt, rng):
    """Sample one on-policy response and record states, actions and rewards."""
    # TODO: see lab7.md
    raise NotImplementedError


def trajectory_weights(rewards, estimator):
    """Choose full-episode or reward-to-go weights (gamma = 1)."""
    # TODO: Task 4
    raise NotImplementedError


def train(episodes=1200, rate=0.2, seed=7, estimator="rtg"):
    """Perform one undiscounted REINFORCE ascent step per episode."""
    # TODO: see lab7.md
    raise NotImplementedError


def success_probability(logits, prompt):
    """Exact probability of generating both correct tokens."""
    first = probabilities(logits[state_id(prompt, ())])[prompt]
    second = probabilities(logits[state_id(prompt, (prompt,))])[1 - prompt]
    return first * second
