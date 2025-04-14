import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score


def classifier(X, y):
    """
    Train two classifiers:
      - One on the full embeddings.
      - One on the subset of features selected as 'causal' (using a boolean mask).
    Returns accuracy scores for both.
    """
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, random_state=42
      )

    clf = LogisticRegression(max_iter=1000)
    clf.fit(X_train, y_train)
    acc = accuracy_score(y_test, clf.predict(X_test))

    return acc
