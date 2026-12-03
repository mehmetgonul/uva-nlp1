from pathlib import Path
import json
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score


def evaluate_predictions(output_path, model_name, instruction_type, print_results=True):
    """A function that processes the predictions given the path you have used to save 
    the predictions and the model name and instruction type you have used,
    and returns the classification scores for each assessed fold"""
    if instruction_type not in {"0-shot", "1-shot", "2-shot", "3-shot"}:
        raise ValueError("Expected 0-shot, 1-shot, 2-shot or 3-shot")
    files = sorted(Path(output_path).glob(f"{model_name}_{instruction_type}_[0-9].json"))
    if not files:
        raise FileNotFoundError(f"No {model_name} {instruction_type} predictions in {output_path}")

    dict_performance = {}
    for path in files:
        fold = path.stem.rsplit("_", 1)[1]
        with path.open(encoding="utf-8") as stream:
            predictions = json.load(stream)

        preds = []
        gold = []
        records = predictions.values() if isinstance(predictions, dict) else predictions
        for v in records:
            preds.append(v["predicted_label"])
            gold.append(v["label"])

        dict_performance[fold] = {
            "accuracy": accuracy_score(gold, preds),
            "precision": precision_score(gold, preds, average="macro", labels=[0, 1, 2], zero_division=0),
            "recall": recall_score(gold, preds, average="macro", labels=[0, 1, 2], zero_division=0),
            "f1": f1_score(gold, preds, average="macro", labels=[0, 1, 2], zero_division=0)
        }
    
    if print_results:
        for fold, result in dict_performance.items():
            print(f"Fold {fold}:")
            print(f"Accuracy: {result['accuracy']}")
            print(f"Precision: {result['precision']}")
            print(f"Recall: {result['recall']}")
            print(f"F1: {result['f1']}")
            print("--------------------------------")
        
    return dict_performance

