import argparse
import os
import csv
import torch
import numpy as np
from tqdm import tqdm

from torchvision import datasets
from torch.utils.data import DataLoader
from sklearn.metrics import confusion_matrix, classification_report
import matplotlib.pyplot as plt
import seaborn as sns

from src.data import build_transforms
from src.models import build_model


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate model and generate confusion matrix.")
    parser.add_argument("--model", type=str, required=True,
                        help="convnext|densenet|efficientnet|alexnet|cnn_fastkan")
    parser.add_argument("--ckpt", type=str, required=True, help="Path to trained checkpoint (.pt)")
    parser.add_argument("--data-dir", type=str, default="data")
    parser.add_argument("--split", type=str, default="test", choices=["val", "test"])
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--img-size", type=int, default=224)
    parser.add_argument("--num-workers", type=int, default=8)
    parser.add_argument("--out", type=str, required=True, help="Output directory for reports")
    return parser.parse_args()


@torch.no_grad()
def main():
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    os.makedirs(args.out, exist_ok=True)

    # -----------------------
    # Load dataset
    # -----------------------
    dataset = datasets.ImageFolder(
        os.path.join(args.data_dir, args.split),
        transform=build_transforms(train=False, img_size=args.img_size),
    )
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True,
    )

    class_names = dataset.classes
    num_classes = len(class_names)

    # -----------------------
    # Build & load model
    # -----------------------
    model = build_model(args.model, num_classes, freeze_backbone=False)
    state = torch.load(args.ckpt, map_location="cpu")
    model.load_state_dict(state)
    model.to(device)
    model.eval()

    # -----------------------
    # Inference
    # -----------------------
    all_preds = []
    all_labels = []
    all_probs = []

    for x, y in tqdm(loader, desc="Evaluating"):
        x = x.to(device)
        logits = model(x)
        probs = torch.softmax(logits, dim=1)

        preds = torch.argmax(probs, dim=1)

        all_preds.append(preds.cpu().numpy())
        all_labels.append(y.numpy())
        all_probs.append(probs.cpu().numpy())

    y_true = np.concatenate(all_labels)
    y_pred = np.concatenate(all_preds)
    y_prob = np.concatenate(all_probs)

    # -----------------------
    # Confusion matrix
    # -----------------------
    cm = confusion_matrix(y_true, y_pred)

    # Save confusion matrix CSV
    cm_csv = os.path.join(args.out, "confusion_matrix.csv")
    with open(cm_csv, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([""] + class_names)
        for i, row in enumerate(cm):
            writer.writerow([class_names[i]] + row.tolist())

    # Plot confusion matrix
    plt.figure(figsize=(10, 8))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=class_names,
        yticklabels=class_names,
    )
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.title(f"Confusion Matrix - {args.model}")
    plt.tight_layout()

    cm_png = os.path.join(args.out, "confusion_matrix.png")
    plt.savefig(cm_png, dpi=200)
    plt.close()

    # -----------------------
    # Classification report
    # -----------------------
    report = classification_report(
        y_true, y_pred, target_names=class_names, digits=4
    )
    with open(os.path.join(args.out, "classification_report.txt"), "w") as f:
        f.write(report)

    # -----------------------
    # Save predictions
    # -----------------------
    pred_csv = os.path.join(args.out, "predictions.csv")
    with open(pred_csv, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["index", "true_label", "pred_label", "true_name", "pred_name"])
        for i, (t, p) in enumerate(zip(y_true, y_pred)):
            writer.writerow([i, t, p, class_names[t], class_names[p]])

    print("\n=== Evaluation completed ===")
    print(f"Model          : {args.model}")
    print(f"Checkpoint     : {args.ckpt}")
    print(f"Split          : {args.split}")
    print(f"Output folder  : {args.out}")
    print("============================\n")


if __name__ == "__main__":
    main()
