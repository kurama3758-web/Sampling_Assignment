from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC

def get_models():
    return {
        "M1_Logistic": LogisticRegression(max_iter=1000),
        "M2_DecisionTree": DecisionTreeClassifier(),
        "M3_RandomForest": RandomForestClassifier(),
        "M4_KNN": KNeighborsClassifier(),
        "M5_SVM": SVC()
    }
