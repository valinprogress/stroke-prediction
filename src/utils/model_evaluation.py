
from sklearn.metrics import confusion_matrix, roc_curve, roc_auc_score, auc
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pds

def model_evaluation(clf, xTrain, yTrain, xTest, yTest, threshold, y_scores):

    y_pred_thr = (y_scores >= threshold).astype(int)

    # Confusion Matrix
    cm = confusion_matrix(yTest, y_pred_thr)
    # to check also on the training est
    # cm = confusion_matrix(yTrain, yPred)
    cmDF = pds.DataFrame(cm)
    cmDF.index.name = 'Actual'
    cmDF.columns.name = 'Predicted'
    print("Confusion Matrix:")
    print(cmDF)
    print('-'*100)

    # ROC Curve
    yyPredProb = clf.predict_proba(xTest)[:,1]
    fpr, tpr, _ = roc_curve(yTest, yyPredProb)

    # AUC
    print("AUC of validation set : ", '{:.2%}'.format(roc_auc_score(yTest, yyPredProb)))
    tn, fp, fn, tp = cm.ravel()

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0
    print("Precision ", precision)

    recall = tp / (tp + fn)
    print("Actual positives that were classified as positive : ", recall)
    print('-'*100)

    import pandas as pd


# function to plot importances renamimg the entries on th Y-axis
def plot_importance(df, name_mapping):
    # Create a copy to avoid changing the original dataframe
    df_plot = df.copy()

    # Map the old names to new names. .fillna() keeps original if not in mapping.
    df_plot['feature'] = df_plot['feature'].map(name_mapping).fillna(df_plot['feature'])

    # Sort for a clean visualization
    df_plot = df_plot.sort_values(by='importance', ascending=False)

    plt.figure(figsize=(10, 6))
    sns.barplot(x='importance', y='feature', data=df_plot.head(), palette='magma')

    plt.title('Feature Importances', fontsize=14)
    plt.xlabel('Importance Score')
    plt.ylabel('Feature Name')
    plt.savefig("../images/feature_importances", dpi=300, bbox_inches="tight")
    plt.show()


def plot_roc_curve(model, X_test, y_test, figureName, label=None):
    y_prob = model.predict_proba(X_test)[:, 1]
    fpr, tpr, _ = roc_curve(y_test, y_prob)
    roc_auc = auc(fpr, tpr)

    plt.figure(figsize=(8, 6))
    sns.lineplot(x=fpr, y=tpr, label=f"{label} (AUC = {roc_auc:.3f})", linewidth=2.5)
    sns.lineplot(x=[0, 1], y=[0, 1], linestyle="--", color="gray", label="Random Guess")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Curve")
    plt.legend()
    plt.grid(alpha=0.3)
    # I save the figures
    plt.savefig(figureName, dpi=300, bbox_inches="tight")
    plt.show()
