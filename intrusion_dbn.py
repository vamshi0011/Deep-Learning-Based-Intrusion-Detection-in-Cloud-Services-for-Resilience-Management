"""Single RBM feature extractor with a logistic regression classifier."""

from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import BernoulliRBM
from sklearn.pipeline import make_pipeline

from experiment import evaluate


def predict(x, labels, holdout):
    model = make_pipeline(
        BernoulliRBM(n_components=32, learning_rate=0.01, n_iter=20, random_state=42),
        LogisticRegression(max_iter=1000),
    )
    return model.fit(x, labels).predict(holdout)


if __name__ == "__main__":
    evaluate("dbn", predict)
