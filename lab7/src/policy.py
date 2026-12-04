"""Tabular categorical policy. Each row contains unnormalized logits."""
from math import exp


def returns(rewards, gamma):
    """Return one discounted reward-to-go per time step."""
    G = 0.0
    returns = [0.0] * len(rewards)
    for i in range(len(rewards) - 1, -1, -1):
        G = rewards[i] + gamma * G
        returns[i] = G
    return returns


def probabilities(row):
    """Convert one nonempty row of finite logits into probabilities."""
    m = max(row)
    exp_row = [exp(x - m) for x in row]
    total = sum(exp_row)
    return [x / total for x in exp_row]


def gradient(logits, states, actions, weights):
    """Gradient of the weighted sum of chosen log probabilities."""
    S = len(logits)
    grad = []
    for row in logits:
        grad.append([0.0] * len(row))

    for s, a, w in zip(states, actions, weights):
        p = probabilities(logits[s])
        for i in range(len(logits[s])):
            indicator = 1.0 if i == a else 0.0
            grad[s][i] += w * (indicator - p[i])
            
    return grad
