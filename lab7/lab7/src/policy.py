"""Tabular categorical policy. Each row contains unnormalized logits."""
from math import exp


def returns(rewards, gamma):
    """Return one discounted reward-to-go per time step."""
    # TODO: see lab7.md
    raise NotImplementedError


def probabilities(row):
    """Convert one nonempty row of finite logits into probabilities."""
    # TODO: see lab7.md
    raise NotImplementedError


def gradient(logits, states, actions, weights):
    """Gradient of the weighted sum of chosen log probabilities."""
    # TODO: see lab7.md
    raise NotImplementedError
