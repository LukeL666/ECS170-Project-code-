from local_code.base_class.evaluate import evaluate
from sklearn.metrics import accuracy_score, f1_score

class Evaluate_GCN(evaluate):
    def __init__(self, eName="GCN_Evaluate", eDescription="Node Classification Metrics"):
        self.evaluate_name = eName
        self.evaluate_description = eDescription
        self.data = None

    def evaluate(self, preds, labels):
        # Calculate Accuracy and F1-score
        acc = accuracy_score(labels, preds)
        f1 = f1_score(labels, preds, average='macro')
        
        return {
            'accuracy': float(acc),
            'f1': float(f1)
        }