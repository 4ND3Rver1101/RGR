
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

def evaluate_model(y_true, y_pred, class_names):

    print("Точність:", round(accuracy_score(y_true, y_pred) * 100, 2), "%")

    print("\nМатриця відповідностей:")
    print(confusion_matrix(y_true, y_pred, labels=class_names))

    print("\nЗвіт класифікації:")
    print(classification_report(
        y_true,
        y_pred,
        labels=class_names,
        target_names=class_names,
        zero_division=0
    ))
