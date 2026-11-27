from __future__ import print_function

import argparse
import hashlib
import json
import os
import pickle
import random
import sys

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset

PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))
SMOOTH_TOPK_DIR = os.path.join(PROJECT_DIR, "smooth-topk")
if os.path.isdir(SMOOTH_TOPK_DIR) and SMOOTH_TOPK_DIR not in sys.path:
    sys.path.append(SMOOTH_TOPK_DIR)

from datasets.dataset_mrms import (
    DEFAULT_CLINICAL_COLUMNS,
    DEFAULT_FEATURE_SUBDIRS,
    DEFAULT_PATHOLOGY_COLUMNS,
    MRMSFeatureDataset,
    collate_mrms_feature,
    read_mrms_csv,
    split_existing_feature_rows,
)
from models.model_mrms import MRMSMIL, MRMSTabularFusion


def seed_torch(seed):
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def parse_columns(value):
    if value is None or value == "":
        return []
    return [item.strip() for item in value.split(",") if item.strip()]


def binary_metrics(labels, probs):
    preds = (probs >= 0.5).astype(int)
    acc = accuracy_score(labels, preds)
    auc = float("nan") if len(np.unique(labels)) < 2 else roc_auc_score(labels, probs)
    return acc, auc, preds


def build_instance_loss(loss_name, device):
    if loss_name == "svm":
        try:
            from topk.svm import SmoothTop1SVM

            loss_fn = SmoothTop1SVM(n_classes=2)
            return loss_fn.to(device) if hasattr(loss_fn, "to") else loss_fn
        except Exception as exc:
            raise RuntimeError(
                "SmoothTop1SVM was requested but could not be loaded. Install the "
                "bundled smooth-topk dependencies, or explicitly select --inst_loss ce. "
                "The instance loss will not be changed silently."
            ) from exc
    return nn.CrossEntropyLoss()


def train_tabular(args):
    os.makedirs(args.results_dir, exist_ok=True)
    seed_torch(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")

    clinical_cols = parse_columns(args.clinical_cols) or DEFAULT_CLINICAL_COLUMNS
    pathology_cols = parse_columns(args.pathology_cols) or DEFAULT_PATHOLOGY_COLUMNS
    train_df = read_mrms_csv(args.train_csv)
    test_df = read_mrms_csv(args.test_csv)

    clinical_scaler = StandardScaler()
    x_clinical_train = clinical_scaler.fit_transform(train_df[clinical_cols].astype(float).values)
    x_clinical_test = clinical_scaler.transform(test_df[clinical_cols].astype(float).values)
    y_train = train_df[args.label_col].astype(int).values
    y_test = test_df[args.label_col].astype(int).values

    clinical_lr = LogisticRegression(max_iter=1000, class_weight="balanced", random_state=args.seed)
    clinical_lr.fit(x_clinical_train, y_train)
    clinical_score_train = clinical_lr.predict_proba(x_clinical_train)[:, 1]
    clinical_score_test = clinical_lr.predict_proba(x_clinical_test)[:, 1]

    pathology_scaler = StandardScaler()
    x_pathology_train = pathology_scaler.fit_transform(train_df[pathology_cols].astype(float).values)
    x_pathology_test = pathology_scaler.transform(test_df[pathology_cols].astype(float).values)

    train_idx, val_idx = train_test_split(
        np.arange(len(train_df)),
        test_size=args.val_frac,
        stratify=y_train,
        random_state=args.seed,
    )

    train_ds = TensorDataset(
        torch.tensor(x_pathology_train[train_idx], dtype=torch.float32),
        torch.tensor(clinical_score_train[train_idx], dtype=torch.float32),
        torch.tensor(y_train[train_idx], dtype=torch.long),
    )
    val_ds = TensorDataset(
        torch.tensor(x_pathology_train[val_idx], dtype=torch.float32),
        torch.tensor(clinical_score_train[val_idx], dtype=torch.float32),
        torch.tensor(y_train[val_idx], dtype=torch.long),
    )

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False)

    model = MRMSTabularFusion(
        pathology_dim=len(pathology_cols),
        hidden_dim=args.hidden_dim,
        n_classes=2,
        dropout=args.dropout,
    ).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    loss_fn = nn.CrossEntropyLoss()

    best_val_auc = -1.0
    best_state = None
    for epoch in range(args.max_epochs):
        model.train()
        epoch_loss = 0.0
        for pathology, clinical_score, labels in train_loader:
            pathology = pathology.to(device)
            clinical_score = clinical_score.to(device)
            labels = labels.to(device)

            logits, _, _ = model(pathology, clinical_score)
            loss = loss_fn(logits, labels)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item() * labels.size(0)

        val_labels, val_probs = predict_tabular(model, val_loader, device)
        val_acc, val_auc, _ = binary_metrics(val_labels, val_probs)
        if np.isnan(val_auc):
            score = val_acc
        else:
            score = val_auc
        if score > best_val_auc:
            best_val_auc = score
            best_state = {key: value.detach().cpu() for key, value in model.state_dict().items()}

        if (epoch + 1) % args.print_every == 0 or epoch == 0:
            train_loss = epoch_loss / len(train_ds)
            print(
                "epoch {:03d}: train_loss {:.4f}, val_acc {:.4f}, val_auc {:.4f}".format(
                    epoch + 1, train_loss, val_acc, val_auc
                )
            )

    if best_state is not None:
        model.load_state_dict(best_state)

    test_ds = TensorDataset(
        torch.tensor(x_pathology_test, dtype=torch.float32),
        torch.tensor(clinical_score_test, dtype=torch.float32),
        torch.tensor(y_test, dtype=torch.long),
    )
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False)
    test_labels, test_probs = predict_tabular(model, test_loader, device)
    test_acc, test_auc, test_preds = binary_metrics(test_labels, test_probs)

    output = test_df[["slide_id", args.label_col]].copy()
    output["clinical_score"] = clinical_score_test
    output["prob_pcr"] = test_probs
    output["pred"] = test_preds
    output.to_csv(os.path.join(args.results_dir, "test_predictions.csv"), index=False)

    summary = pd.DataFrame(
        [
            {
                "test_acc": test_acc,
                "test_auc": test_auc,
                "clinical_cols": ",".join(clinical_cols),
                "pathology_cols": ",".join(pathology_cols),
            }
        ]
    )
    summary.to_csv(os.path.join(args.results_dir, "summary.csv"), index=False)

    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "pathology_cols": pathology_cols,
            "clinical_cols": clinical_cols,
            "hidden_dim": args.hidden_dim,
            "dropout": args.dropout,
            "n_classes": 2,
            "label_col": args.label_col,
            "pathology_scaler_mean": pathology_scaler.mean_,
            "pathology_scaler_scale": pathology_scaler.scale_,
        },
        os.path.join(args.results_dir, "mrms_tabular_checkpoint.pt"),
    )
    with open(os.path.join(args.results_dir, "clinical_lr.pkl"), "wb") as handle:
        pickle.dump({"model": clinical_lr, "scaler": clinical_scaler, "columns": clinical_cols}, handle)

    print("Tabular MRMS test_acc {:.4f}, test_auc {:.4f}".format(test_acc, test_auc))
    print("Saved results to {}".format(args.results_dir))


def predict_tabular(model, loader, device):
    model.eval()
    labels_out = []
    probs_out = []
    with torch.no_grad():
        for pathology, clinical_score, labels in loader:
            pathology = pathology.to(device)
            clinical_score = clinical_score.to(device)
            _, y_prob, _ = model(pathology, clinical_score)
            labels_out.append(labels.numpy())
            probs_out.append(y_prob[:, 1].detach().cpu().numpy())
    return np.concatenate(labels_out), np.concatenate(probs_out)


def train_feature(args):
    if not 0.0 <= args.bag_weight <= 1.0:
        raise ValueError("--bag_weight must be between 0 and 1.")
    if args.B < 1:
        raise ValueError("--B must be positive.")
    instance_supervision = not args.no_instance_supervision and args.bag_weight < 1.0
    effective_bag_weight = args.bag_weight if instance_supervision else 1.0
    os.makedirs(args.results_dir, exist_ok=True)
    seed_torch(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")

    clinical_cols = parse_columns(args.clinical_cols)
    feature_subdirs = parse_columns(args.feature_subdirs) or DEFAULT_FEATURE_SUBDIRS
    source = args.csv_path

    if args.existing_features_only:
        filtered_df, missing = split_existing_feature_rows(args.csv_path, args.tumor_dir, args.aln_dir, feature_subdirs)
        print("Found {} rows with both tumor and ALN features; {} rows missing features.".format(len(filtered_df), len(missing)))
        source = filtered_df

    dataset = MRMSFeatureDataset(
        csv_path=source,
        tumor_dir=args.tumor_dir,
        aln_dir=args.aln_dir,
        clinical_columns=clinical_cols,
        clinical_score_col=args.clinical_score_col,
        feature_subdirs=feature_subdirs,
        allow_multiscale=args.allow_multiscale,
    )
    if len(dataset) == 0:
        raise RuntimeError("No samples available for MRMS feature training.")

    loader = DataLoader(dataset, batch_size=1, shuffle=len(dataset) > 1, collate_fn=collate_mrms_feature)
    tumor, aln, clinical, clinical_score, label, slide_id = next(iter(loader))
    input_dim = tumor.size(1)
    print(
        "Example {}: tumor {}, ALN {}, clinical_dim {}".format(
            slide_id[0], tuple(tumor.shape), tuple(aln.shape), clinical.numel()
        )
    )

    model = MRMSMIL(
        input_dim=input_dim,
        embed_dim=args.embed_dim,
        attention_dim=args.attention_dim,
        fusion_hidden_dim=args.hidden_dim,
        clinical_dim=clinical.numel(),
        dropout=args.dropout,
        k_sample=args.B,
        instance_loss_fn=build_instance_loss(args.inst_loss, device) if instance_supervision else None,
        use_clinical=not args.no_clinical,
    ).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    loss_fn = nn.CrossEntropyLoss()

    # This records a new run; it does not establish the provenance of older figures.
    run_config = dict(vars(args))
    run_config.pop("func", None)
    run_config.update({
        "instance_supervision": instance_supervision,
        "effective_bag_weight": effective_bag_weight,
        "effective_instance_loss": args.inst_loss if instance_supervision else None,
        "training_n": len(dataset),
        "training_patient_ids": dataset.slide_data["slide_id"].astype(str).tolist(),
        "input_dim": input_dim,
        "torch_version": torch.__version__,
        "selection_note": "Fixed epoch count supplied by caller; this command does not perform cross-validation or model selection.",
    })
    with open(__file__, "rb") as source_handle:
        run_config["training_script_sha256"] = hashlib.sha256(source_handle.read()).hexdigest()
    with open(os.path.join(args.results_dir, "run_config.json"), "w") as config_handle:
        json.dump(run_config, config_handle, indent=2)

    if args.dry_run or len(dataset) < 2:
        model.eval()
        with torch.no_grad():
            logits, y_prob, y_hat, _, results = model(
                tumor.to(device),
                aln.to(device),
                clinical_features=None if clinical.numel() == 0 else clinical.to(device),
                clinical_score=None if clinical_score.numel() == 0 else clinical_score.to(device),
                label=label.to(device),
                instance_eval=instance_supervision,
                return_features=True,
            )
        print("Forward ok: logits {}, prob {}, pred {}, instance_loss {:.4f}".format(
            tuple(logits.shape), y_prob.detach().cpu().numpy().round(4).tolist(), int(y_hat.item()),
            results["instance_loss"].item() if instance_supervision else 0.0
        ))
        return

    for epoch in range(args.max_epochs):
        model.train()
        epoch_loss = 0.0
        for tumor, aln, clinical, clinical_score, label, _ in loader:
            tumor = tumor.to(device)
            aln = aln.to(device)
            label = label.to(device)
            clinical_input = None if clinical.numel() == 0 else clinical.to(device)
            clinical_score_input = None if clinical_score.numel() == 0 else clinical_score.to(device)

            logits, _, _, _, results = model(
                tumor,
                aln,
                clinical_features=clinical_input,
                clinical_score=clinical_score_input,
                label=label,
                instance_eval=instance_supervision,
            )
            bag_loss = loss_fn(logits, label)
            loss = bag_loss
            if instance_supervision:
                loss = effective_bag_weight * bag_loss + (1.0 - effective_bag_weight) * results["instance_loss"]

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()

        if (epoch + 1) % args.print_every == 0 or epoch == 0:
            print("epoch {:03d}: loss {:.4f}".format(epoch + 1, epoch_loss / len(loader)))

    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "input_dim": input_dim,
            "embed_dim": args.embed_dim,
            "attention_dim": args.attention_dim,
            "hidden_dim": args.hidden_dim,
            "clinical_dim": clinical.numel(),
            "dropout": args.dropout,
            "B": args.B,
            "n_classes": 2,
            "use_clinical": not args.no_clinical,
            "clinical_cols": clinical_cols,
            "clinical_score_col": args.clinical_score_col,
            "feature_subdirs": feature_subdirs,
            "instance_supervision": instance_supervision,
            "bag_weight": effective_bag_weight,
            "instance_loss": args.inst_loss if instance_supervision else None,
            "run_config": run_config,
        },
        os.path.join(args.results_dir, "mrms_feature_checkpoint.pt"),
    )
    print("Saved feature MRMS checkpoint to {}".format(args.results_dir))


def build_parser():
    parser = argparse.ArgumentParser(description="MRMS model training and checks")
    subparsers = parser.add_subparsers(dest="mode", required=True)

    tabular = subparsers.add_parser("tabular", help="train fusion model on Data/train.csv and Data/test.csv")
    tabular.add_argument("--train_csv", default="Data/train.csv")
    tabular.add_argument("--test_csv", default="Data/test.csv")
    tabular.add_argument("--results_dir", default="results/mrms_tabular")
    tabular.add_argument("--clinical_cols", default=",".join(DEFAULT_CLINICAL_COLUMNS))
    tabular.add_argument("--pathology_cols", default=",".join(DEFAULT_PATHOLOGY_COLUMNS))
    tabular.add_argument("--label_col", default="label")
    tabular.add_argument("--val_frac", type=float, default=0.2)
    tabular.add_argument("--max_epochs", type=int, default=100)
    tabular.add_argument("--batch_size", type=int, default=32)
    tabular.add_argument("--hidden_dim", type=int, default=32)
    tabular.add_argument("--dropout", type=float, default=0.25)
    tabular.add_argument("--lr", type=float, default=1e-3)
    tabular.add_argument("--weight_decay", type=float, default=1e-4)
    tabular.add_argument("--seed", type=int, default=6)
    tabular.add_argument("--print_every", type=int, default=10)
    tabular.add_argument("--cpu", action="store_true")
    tabular.set_defaults(func=train_tabular)

    feature = subparsers.add_parser("feature", help="train/check full dual-branch MWGA model on feature bags")
    feature.add_argument("--csv_path", default="")
    feature.add_argument("--tumor_dir", default="./tumor")
    feature.add_argument("--aln_dir", default="./yewo")
    feature.add_argument("--results_dir", default="results/mrms_feature")
    feature.add_argument("--clinical_cols", default="")
    feature.add_argument("--clinical_score_col", default=None)
    feature.add_argument("--feature_subdirs", default=",".join(DEFAULT_FEATURE_SUBDIRS))
    feature.add_argument("--allow_multiscale", action="store_true")
    feature.add_argument("--existing_features_only", action="store_true", default=True)
    feature.add_argument("--all_rows", action="store_false", dest="existing_features_only")
    feature.add_argument("--dry_run", action="store_true")
    feature.add_argument("--no_clinical", action="store_true")
    feature.add_argument("--no_instance_supervision", action="store_true",
                         help="Top-k ablation: optimize bag-level cross entropy alone; keep the network architecture unchanged.")
    feature.add_argument("--embed_dim", type=int, default=512)
    feature.add_argument("--attention_dim", type=int, default=256)
    feature.add_argument("--hidden_dim", type=int, default=256)
    feature.add_argument("--dropout", type=float, default=0.2)
    feature.add_argument("--B", type=int, default=10)
    feature.add_argument("--bag_weight", type=float, default=0.8)
    feature.add_argument("--inst_loss", choices=["svm", "ce"], default="svm")
    feature.add_argument("--max_epochs", type=int, default=120)
    feature.add_argument("--lr", type=float, default=1e-4)
    feature.add_argument("--weight_decay", type=float, default=1e-5)
    feature.add_argument("--seed", type=int, default=6)
    feature.add_argument("--print_every", type=int, default=1)
    feature.add_argument("--cpu", action="store_true")
    feature.set_defaults(func=train_feature)

    return parser


if __name__ == "__main__":
    cli_parser = build_parser()
    cli_args = cli_parser.parse_args()
    cli_args.func(cli_args)
