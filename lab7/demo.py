from argparse import ArgumentParser

from src.toy import success_probability, train


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("--episodes", type=int, default=1200)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--rate", type=float, default=0.2)
    parser.add_argument("--estimator", choices=["rtg", "full"], default="rtg")
    args = parser.parse_args()
    table = train(args.episodes, args.rate, args.seed, args.estimator)
    for prompt in range(2):
        print(f"prompt={prompt}  target={prompt}{1-prompt}  "
              f"P(success)={success_probability(table, prompt):.4f}")
