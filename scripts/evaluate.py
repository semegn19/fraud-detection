from sklearn.metrics import (
    f1_score,
    confusion_matrix,
    classification_report,
    average_precision_score,
    ConfusionMatrixDisplay
)

import matplotlib.pyplot as plt

def evaluate_model(model, X_test, y_test, dataset_name, model_name):

    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]

    f1 = f1_score(y_test, y_pred)
    auc_pr = average_precision_score(y_test, y_prob)

    print(f"\n{'='*50}")
    print(f"{dataset_name} - {model_name}")
    print(f"{'='*50}")

    print(f"F1 Score : {f1:.4f}")
    print(f"AUC-PR   : {auc_pr:.4f}")

    print("\nClassification Report")
    print(classification_report(y_test, y_pred))

    cm = confusion_matrix(y_test, y_pred)

    disp = ConfusionMatrixDisplay(
        confusion_matrix=cm
    )

    disp.plot()
    plt.title(f"{dataset_name} - {model_name}")
    plt.show()

    return f1, auc_pr