from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.naive_bayes import MultinomialNB

class ModelFactory:
    @staticmethod
    def get_model(name : str, config : dict):
        if name == "logistic":
            return LogisticRegression(
                max_iter=config["model"]["logistic"]["max_iter"]
            )

        elif name == "svm":
            return LinearSVC(
                C=config["model"]["svm"]["C"]
            )

        elif name == "nb":
            return MultinomialNB(
                alpha=config["model"]["nb"]["alpha"]
            )
        else:
            raise ValueError("Unsupported model type")