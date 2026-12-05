from local_code.base_class.evaluate import evaluate
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score


class Evaluate_GCN(evaluate):
    def __init__(self, eName="GCN_Evaluate", eDescription="Node Classification Metrics"):
        self.evaluate_name = eName
        self.evaluate_description = eDescription
        self.data = None

    def evaluate(self, preds, labels):
        acc = accuracy_score(labels, preds)
        precision = precision_score(labels, preds, average='macro', zero_division=0)
        recall = recall_score(labels, preds, average='macro', zero_division=0)
        f1 = f1_score(labels, preds, average='macro', zero_division=0)

        return {
            'accuracy': float(acc),
            'precision': float(precision),
            'recall': float(recall),
            'f1': float(f1),
        }