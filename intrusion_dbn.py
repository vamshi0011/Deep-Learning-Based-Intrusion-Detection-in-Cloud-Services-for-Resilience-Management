"""Single RBM feature extractor with a logistic regression classifier."""

from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import BernoulliRBM
from sklearn.pipeline import make_pipeline

from experiment import attack_scores, evaluate


def fit_model(x, labels):
    model = make_pipeline(
        BernoulliRBM(n_components=32, learning_rate=0.01, n_iter=20, random_state=42),
        LogisticRegression(max_iter=1000),
    )
    return model.fit(x, labels)


def predict(x, labels, holdout):
    return fit_model(x, labels).predict(holdout)


def score(x, labels, holdout):
    return attack_scores(fit_model(x, labels), holdout)


if __name__ == "__main__":
    evaluate("dbn", score, scores=True)
