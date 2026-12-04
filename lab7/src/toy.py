"""A two-token response to a binary prompt."""
from random import Random

from .policy import gradient, probabilities, returns


def transition(prompt, prefix, action):
    """Append a token and return (new prefix, immediate reward, done)."""
    if prompt not in (0, 1):
        raise ValueError("prompt must be 0 or 1")
    if len(prefix) >= 2:
        raise ValueError("prefix must be length 0 or 1")
    if action not in (0, 1):
        raise ValueError("action must be 0 or 1")

    new_prefix = prefix + (action,)
    reward = 0.0

    if len(prefix) == 0:
        # first token
        if action == prompt:
            reward += 0.5
    elif len(prefix) == 1:
        # second token
        if prefix[0] == prompt and action == 1 - prompt:
            reward += 1.0

    done = len(new_prefix) == 2
    return new_prefix, reward, done



def state_id(prompt, prefix):
    """Encode a live prefix and its prompt in a six-row policy table."""
    return 3 * prompt + (0 if not prefix else prefix[0] + 1)


def rollout(logits, prompt, rng):
    """Sample one on-policy response and record states, actions and rewards."""
    states, actions, rewards = [], [], []
    prefix = ()
    done = False
    while not done:
        state = state_id(prompt, prefix)
        probs = probabilities(logits[state])
        action = rng.choices(range(len(probs)), weights=probs)[0]
        states.append(state)
        actions.append(action)
        prefix, reward, done = transition(prompt, prefix, action)
        rewards.append(reward)
    return states, actions, rewards


def trajectory_weights(rewards, estimator):
    """Choose full-episode or reward-to-go weights (gamma = 1)."""
    if estimator == "full":
        total = sum(rewards)
        return [total] * len(rewards)
    if estimator == "rtg":
        return returns(rewards, 1)
    raise ValueError(f"unknown estimator: {estimator}")


def train(episodes=1200, rate=0.2, seed=7, estimator="rtg"):
    """Perform one undiscounted REINFORCE ascent step per episode."""
    rng = Random(seed)
    logits = [[0.0, 0.0] for _ in range(6)]

    for _ in range(episodes):
        prompt = rng.randint(0, 1)
        states, actions, rewards = rollout(logits, prompt, rng)
        weights = trajectory_weights(rewards, estimator)
        grad = gradient(logits, states, actions, weights)
        for row, grad_row in zip(logits, grad):
            for k in range(len(row)):
                row[k] += rate * grad_row[k]

    return logits


def success_probability(logits, prompt):
    """Exact probability of generating both correct tokens."""
    first = probabilities(logits[state_id(prompt, ())])[prompt]
    second = probabilities(logits[state_id(prompt, (prompt,))])[1 - prompt]
    return first * second
