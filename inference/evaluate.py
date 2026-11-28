import os
import sys
import json
import torch
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader

from training.dataset import FERDataset, get_transforms, CLASS_NAMES
from training.model import get_model


def _compute_classification_metrics(all_targets: np.ndarray, all_preds: np.ndarray, class_names: list):
    """Compute confusion matrix, per-class P/R/F1/Support, macro/weighted averages, and text report in pure NumPy."""
    n_classes = len(class_names)
    cm = np.zeros((n_classes, n_classes), dtype=np.int64)
    for t, p in zip(all_targets, all_preds):
        if 0 <= int(t) < n_classes and 0 <= int(p) < n_classes:
            cm[int(t), int(p)] += 1

    total = max(1, len(all_targets))
    acc = (float(np.trace(cm)) / total) * 100.0
    support = cm.sum(axis=1)
    pred_count = cm.sum(axis=0)
    tp = np.diag(cm).astype(np.float64)

    prec_per_class = np.where(pred_count > 0, tp / pred_count, 0.0)
    rec_per_class = np.where(support > 0, tp / support, 0.0)
    f1_per_class = np.where(
        (prec_per_class + rec_per_class) > 0,
        2.0 * prec_per_class * rec_per_class / (prec_per_class + rec_per_class),
        0.0,
    )

    prec_macro = float(np.mean(prec_per_class))
    rec_macro = float(np.mean(rec_per_class))
    f1_macro = float(np.mean(f1_per_class))

    total_sup = max(1, int(np.sum(support)))
    prec_weight = float(np.sum(prec_per_class * support) / total_sup)
    rec_weight = float(np.sum(rec_per_class * support) / total_sup)
    f1_weight = float(np.sum(f1_per_class * support) / total_sup)

    lines = [f"{'':>12} {'precision':>10} {'recall':>10} {'f1-score':>10} {'support':>10}", ""]
    for i, cname in enumerate(class_names):
        lines.append(
            f"{cname:>12} {prec_per_class[i]:10.4f} {rec_per_class[i]:10.4f} {f1_per_class[i]:10.4f} {int(support[i]):10d}"
        )
    lines.append("")
    lines.append(f"{'accuracy':>12} {'':>10} {'':>10} {acc / 100.0:10.4f} {total_sup:10d}")
    lines.append(
        f"{'macro avg':>12} {prec_macro:10.4f} {rec_macro:10.4f} {f1_macro:10.4f} {total_sup:10d}"
    )
    lines.append(
        f"{'weighted avg':>12} {prec_weight:10.4f} {rec_weight:10.4f} {f1_weight:10.4f} {total_sup:10d}"
    )
    report_str = "\n".join(lines) + "\n"
    return (
        acc,
        prec_macro,
        rec_macro,
        f1_macro,
        prec_weight,
        rec_weight,
        f1_weight,
        prec_per_class,
        rec_per_class,
        f1_per_class,
        support,
        cm,
        report_str,
    )


def evaluate_best_model(sample_limit=None):
    print("=" * 65)
    print("STEP 18 & 19: RIGOROUS EVALUATION ON UNSEEN TEST DATA")
    print("=" * 65)

    device = torch.device("cpu")
    best_model_path = "models/best_model.pt"
    test_manifest = "dataset/splits/test.txt"

    if not os.path.exists(best_model_path):
        raise FileNotFoundError(f"Best model not found at {best_model_path}")
    if not os.path.exists(test_manifest):
        raise FileNotFoundError(f"Test manifest not found at {test_manifest}")

    # Load Best Model
    print(f"Loading best model from {best_model_path}...")
    ckpt = torch.load(best_model_path, map_location=device, weights_only=True)
    model = get_model(num_classes=len(CLASS_NAMES), in_channels=1).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    print(
        f"Loaded model from epoch {ckpt.get('epoch', 'N/A')} with recorded val acc {ckpt.get('val_acc', 0):.2f}%."
    )

    # Load unseen test dataset
    full_dataset = FERDataset(test_manifest, transform=get_transforms(48, augment=False))
    is_subset = False
    if sample_limit is not None and sample_limit > 0 and sample_limit < len(full_dataset):
        from torch.utils.data import Subset

        is_subset = True
        step = max(1, len(full_dataset) // sample_limit)
        indices = list(range(0, len(full_dataset), step))[:sample_limit]
        test_dataset = Subset(full_dataset, indices)
        print(f"Evaluating fast sample subset: {len(test_dataset):,} samples (official full-test files preserved)")
    else:
        test_dataset = full_dataset
        print(f"Total unseen test samples: {len(test_dataset):,}")

    test_loader = DataLoader(test_dataset, batch_size=64, shuffle=False, num_workers=0)

    all_preds = []
    all_targets = []
    all_confidences = []

    with torch.no_grad():
        for images, labels in test_loader:
            images = images.to(device)
            logits = model(images)
            probs = torch.softmax(logits, dim=1)
            confs, preds = torch.max(probs, dim=1)

            all_preds.extend(preds.cpu().numpy())
            all_targets.extend(labels.numpy())
            all_confidences.extend(confs.cpu().numpy())

    all_preds = np.array(all_preds)
    all_targets = np.array(all_targets)
    all_confidences = np.array(all_confidences)

    (
        acc,
        prec_macro,
        rec_macro,
        f1_macro,
        prec_weight,
        rec_weight,
        f1_weight,
        prec_per_class,
        rec_per_class,
        f1_per_class,
        support,
        cm,
        clf_report_str,
    ) = _compute_classification_metrics(all_targets, all_preds, CLASS_NAMES)

    print("\n" + "=" * 50)
    print("FINAL UNSEEN TEST PERFORMANCE (REAL METRICS)")
    print("=" * 50)
    print(f"Overall Accuracy:  {acc:.2f}%")
    print(f"Macro Precision:   {prec_macro*100:.2f}%")
    print(f"Macro Recall:      {rec_macro*100:.2f}%")
    print(f"Macro F1-Score:    {f1_macro*100:.2f}%")
    print(f"Weighted F1-Score: {f1_weight*100:.2f}%")

    print("\nPer-Class Breakdown:")
    print(f"{'Class':<12} | {'Accuracy %':<11} | {'Precision %':<12} | {'Recall %':<9} | {'F1 %':<7} | {'Support':<8}")
    print("-" * 72)
    per_class_acc = {}
    per_class_prec = {}
    per_class_rec = {}
    per_class_f1 = {}
    for i, cname in enumerate(CLASS_NAMES):
        c_acc = float(rec_per_class[i] * 100.0)
        per_class_acc[cname] = round(c_acc, 2)
        per_class_prec[cname] = round(float(prec_per_class[i] * 100.0), 2)
        per_class_rec[cname] = round(float(rec_per_class[i] * 100.0), 2)
        per_class_f1[cname] = round(float(f1_per_class[i] * 100.0), 2)
        print(
            f"{cname:<12} | {c_acc:<11.2f} | {prec_per_class[i]*100:<12.2f} | {rec_per_class[i]*100:<9.2f} | {f1_per_class[i]*100:<7.2f} | {int(support[i]):<8}"
        )
    print("-" * 72)

    metrics_summary = {
        "overall_accuracy": round(acc, 2),
        "macro_precision": round(prec_macro * 100.0, 2),
        "macro_recall": round(rec_macro * 100.0, 2),
        "macro_f1": round(f1_macro * 100.0, 2),
        "weighted_f1": round(f1_weight * 100.0, 2),
        "total_samples": int(len(all_targets)),
        "is_subset": is_subset,
        "per_class_accuracy": per_class_acc,
        "per_class_precision": per_class_prec,
        "per_class_recall": per_class_rec,
        "per_class_f1": per_class_f1,
        "support": {CLASS_NAMES[i]: int(support[i]) for i in range(len(CLASS_NAMES))},
        "confusion_matrix": cm.tolist(),
    }

    os.makedirs("results", exist_ok=True)
    if is_subset:
        # Never overwrite the official full 3,604-sample evaluation metrics when running a quick UI sample test!
        with open("results/quick_test_metrics.json", "w", encoding="utf-8") as f:
            json.dump(metrics_summary, f, indent=2)
        print("\n[SUBSET EVALUATION COMPLETE —Saved to results/quick_test_metrics.json; official metrics preserved]")
        return metrics_summary

    # Full test set evaluation — write official reports and confusion matrix
    with open("results/classification_report.txt", "w", encoding="utf-8") as f:
        f.write("=" * 60 + "\n")
        f.write("FACIAL EXPRESSION RECOGNITION - CLASSIFICATION REPORT\n")
        f.write("Evaluated on 100% Unseen Test Set (Zero Leakage)\n")
        f.write("=" * 60 + "\n\n")
        f.write(clf_report_str)
        f.write("\n\nSummary Metrics:\n")
        f.write(f"Accuracy:          {acc:.2f}%\n")
        f.write(f"Macro Precision:   {prec_macro*100:.2f}%\n")
        f.write(f"Macro Recall:      {rec_macro*100:.2f}%\n")
        f.write(f"Macro F1-Score:    {f1_macro*100:.2f}%\n")
        f.write(f"Weighted F1-Score: {f1_weight*100:.2f}%\n")

    with open("classification_report.txt", "w", encoding="utf-8") as f:
        f.write(clf_report_str)

    with open("results/evaluation_metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics_summary, f, indent=2)

    # Plot Confusion Matrix
    plt.figure(figsize=(8, 7))
    plt.imshow(cm, interpolation="nearest", cmap=plt.cm.Blues)
    plt.title(f"Facial Expression Confusion Matrix (Test Set, N={len(all_targets):,})", fontsize=13)
    plt.colorbar()
    tick_marks = np.arange(len(CLASS_NAMES))
    plt.xticks(tick_marks, CLASS_NAMES, rotation=45, ha="right", fontsize=11)
    plt.yticks(tick_marks, CLASS_NAMES, fontsize=11)

    thresh = cm.max() / 2.0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            plt.text(
                j,
                i,
                format(cm[i, j], "d"),
                horizontalalignment="center",
                color="white" if cm[i, j] > thresh else "black",
                fontsize=10,
            )

    plt.ylabel("True Expression", fontsize=12)
    plt.xlabel("Predicted Expression", fontsize=12)
    plt.tight_layout()
    plt.savefig("results/confusion_matrix.png", dpi=300)
    plt.savefig("confusion_matrix.png", dpi=300)
    plt.close()

    print("\n[EVALUATION ASSETS GENERATED]")
    print("  - Saved results/classification_report.txt")
    print("  - Saved results/confusion_matrix.png")
    print("  - Saved results/evaluation_metrics.json")
    return metrics_summary

if __name__ == "__main__":
    evaluate_best_model()
