from sklearn.ensemble import AdaBoostClassifier, AdaBoostRegressor
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

SEED = 42


def adaboost(task):
    cls, tree = ((AdaBoostClassifier, DecisionTreeClassifier) if task == "classification"
                 else (AdaBoostRegressor, DecisionTreeRegressor))
    return cls(estimator=tree(max_depth=3, random_state=SEED), random_state=SEED)
