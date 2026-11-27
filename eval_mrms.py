from __future__ import print_function

import argparse
import os
import pickle

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, confusion_matrix, roc_auc_score
from torch.utils.data import DataLoader, TensorDataset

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


def parse_columns(value):
    if value is None or value == "":
        return []
    return [item.strip() for item in value.split(",") if item.strip()]


def safe_auc(labels, probs):
    return float("nan") if len(np.unique(labels)) < 2 else roc_auc_score(labels, probs)


def binary_summary(labels, probs, threshold=0.5):
    labels = np.asarray(labels).astype(int)
    probs = np.asarray(probs).astype(float)
    preds = (probs >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(labels, preds, labels=[0, 1]).ravel()

    sensitivity = tp / (tp + fn) if (tp + fn) > 0 else float("nan")
    specificity = tn / (tn + fp) if (tn + fp) > 0 else float("nan")
    ppv = tp / (tp + fp) if (tp + fp) > 0 else float("nan")
    npv = tn / (tn + fn) if (tn + fn) > 0 else float("nan")

    return {
        "n": len(labels),
        "auc": safe_auc(labels, probs),
        "acc": accuracy_score(labels, preds),
        "sensitivity": sensitivity,
        "specificity": specificity,
        "ppv": ppv,
        "npv": npv,
        "threshold": threshold,
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
    }, preds


def load_checkpoint(path, device):
    ckpt = torch.load(path, map_location=device)
    if isinstance(ckpt, dict) and "model_state_dict" in ckpt:
        return ckpt, ckpt["model_state_dict"]
    return {}, ckpt


def scale_with_saved_stats(values, mean, scale):
    mean = np.asarray(mean, dtype=np.float32)
    scale = np.asarray(scale, dtype=np.float32)
    scale = np.where(scale == 0, 1.0, scale)
    return (values.astype(np.float32) - mean) / scale


def clinical_score_from_file(df, clinical_lr_path, clinical_cols):
    with open(clinical_lr_path, "rb") as handle:
        clinical_bundle = pickle.load(handle)

    scaler = clinical_bundle["scaler"]
    model = clinical_bundle["model"]
    cols = clinical_bundle.get("columns", clinical_cols)
    x_clinical = scaler.transform(df[cols].astype(float).values)
    return model.predict_proba(x_clinical)[:, 1], cols


def eval_tabular(args):
    os.makedirs(args.save_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")

    meta, state_dict = load_checkpoint(args.checkpoint, device)
    df = read_mrms_csv(args.csv_path)
    pathology_cols = parse_columns(args.pathology_cols) or meta.get("pathology_cols", DEFAULT_PATHOLOGY_COLUMNS)
    clinical_cols = parse_columns(args.clinical_cols) or meta.get("clinical_cols", DEFAULT_CLINICAL_COLUMNS)
    label_col = args.label_col or meta.get("label_col", "label")

    x_pathology = df[pathology_cols].astype(float).values
    if "pathology_scaler_mean" in meta and "pathology_scaler_scale" in meta:
        x_pathology = scale_with_saved_stats(x_pathology, meta["pathology_scaler_mean"], meta["pathology_scaler_scale"])

    if args.clinical_score_col and args.clinical_score_col in df.columns:
        clinical_score = df[args.clinical_score_col].astype(float).values
    else:
        clinical_lr_path = args.clinical_lr
        if clinical_lr_path is None:
            clinical_lr_path = os.path.join(os.path.dirname(args.checkpoint), "clinical_lr.pkl")
        if os.path.isfile(clinical_lr_path):
            clinical_score, clinical_cols = clinical_score_from_file(df, clinical_lr_path, clinical_cols)
        elif "cli" in df.columns:
            clinical_score = df["cli"].astype(float).values
        else:
            raise FileNotFoundError(
                "No clinical LR file found and no clinical score column was provided. "
                "Use --clinical_lr or --clinical_score_col."
            )

    hidden_dim = int(meta.get("hidden_dim", args.hidden_dim))
    dropout = float(meta.get("dropout", args.dropout))
    model = MRMSTabularFusion(
        pathology_dim=len(pathology_cols),
        hidden_dim=hidden_dim,
        n_classes=int(meta.get("n_classes", 2)),
        dropout=dropout,
    ).to(device)
    model.load_state_dict(state_dict, strict=True)
    model.eval()

    labels = df[label_col].astype(int).values
    ds = TensorDataset(
        torch.tensor(x_pathology, dtype=torch.float32),
        torch.tensor(clinical_score, dtype=torch.float32),
        torch.tensor(labels, dtype=torch.long),
    )
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False)

    probs = []
    with torch.no_grad():
        for pathology, clinical, _ in loader:
            _, y_prob, _ = model(pathology.to(device), clinical.to(device))
            probs.append(y_prob.detach().cpu().numpy())

    probs = np.concatenate(probs, axis=0)
    summary, preds = binary_summary(labels, probs[:, 1], args.threshold)

    out = df[["slide_id", label_col]].copy()
    out["clinical_score"] = clinical_score
    out["prob_non_pcr"] = probs[:, 0]
    out["prob_pcr"] = probs[:, 1]
    out["pred"] = preds
    out.to_csv(os.path.join(args.save_dir, "eval_predictions.csv"), index=False)

    summary.update(
        {
            "checkpoint": args.checkpoint,
            "csv_path": args.csv_path,
            "clinical_cols": ",".join(clinical_cols),
            "pathology_cols": ",".join(pathology_cols),
        }
    )
    pd.DataFrame([summary]).to_csv(os.path.join(args.save_dir, "eval_summary.csv"), index=False)
    print("Tabular eval acc {:.4f}, auc {:.4f}".format(summary["acc"], summary["auc"]))
    print("Saved eval results to {}".format(args.save_dir))


def infer_feature_model_args(meta, state_dict, sample, args):
    tumor, _, clinical, _, _, _ = sample
    input_dim = int(meta.get("input_dim", tumor.size(1)))
    embed_dim = int(meta.get("embed_dim", args.embed_dim))
    attention_dim = int(meta.get("attention_dim", args.attention_dim))
    hidden_dim = int(meta.get("hidden_dim", args.hidden_dim))
    clinical_dim = int(meta.get("clinical_dim", clinical.numel()))
    use_clinical = bool(meta.get("use_clinical", not args.no_clinical))

    projector_weight = state_dict.get("tumor_branch.projector.0.weight")
    attention_weight = state_dict.get("tumor_branch.attention.attention_a.0.weight")
    fusion_weight = state_dict.get("fusion.0.weight")
    if projector_weight is not None:
        embed_dim = projector_weight.shape[0]
        input_dim = projector_weight.shape[1]
    if attention_weight is not None:
        attention_dim = attention_weight.shape[0]
    if fusion_weight is not None:
        hidden_dim = fusion_weight.shape[0]
        use_clinical = fusion_weight.shape[1] == embed_dim * 2 + 1

    return input_dim, embed_dim, attention_dim, hidden_dim, clinical_dim, use_clinical


def eval_feature(args):
    os.makedirs(args.save_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    feature_subdirs = parse_columns(args.feature_subdirs) or DEFAULT_FEATURE_SUBDIRS
    clinical_cols = parse_columns(args.clinical_cols)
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
        raise RuntimeError("No samples available for feature evaluation.")

    meta, state_dict = load_checkpoint(args.checkpoint, device)
    sample = dataset[0]
    input_dim, embed_dim, attention_dim, hidden_dim, clinical_dim, use_clinical = infer_feature_model_args(
        meta, state_dict, sample, args
    )
    model = MRMSMIL(
        input_dim=input_dim,
        embed_dim=embed_dim,
        attention_dim=attention_dim,
        fusion_hidden_dim=hidden_dim,
        clinical_dim=clinical_dim,
        dropout=float(meta.get("dropout", args.dropout)),
        k_sample=int(meta.get("B", args.B)),
        instance_loss_fn=nn.CrossEntropyLoss(),
        use_clinical=use_clinical,
    ).to(device)
    model.load_state_dict(state_dict, strict=True)
    model.eval()

    loader = DataLoader(dataset, batch_size=1, shuffle=False, collate_fn=collate_mrms_feature)
    rows = []
    labels = []
    probs = []
    with torch.no_grad():
        for tumor, aln, clinical, clinical_score, label, slide_id in loader:
            clinical_input = None if clinical.numel() == 0 else clinical.to(device)
            clinical_score_input = None if clinical_score.numel() == 0 else clinical_score.to(device)
            _, y_prob, y_hat, attention, _ = model(
                tumor.to(device),
                aln.to(device),
                clinical_features=clinical_input,
                clinical_score=clinical_score_input,
            )
            prob = y_prob.detach().cpu().numpy()[0]
            labels.append(int(label.item()))
            probs.append(prob[1])
            rows.append(
                {
                    "slide_id": slide_id[0],
                    "label": int(label.item()),
                    "prob_non_pcr": prob[0],
                    "prob_pcr": prob[1],
                    "pred": int(y_hat.item()),
                    "tumor_attention_max": float(attention["tumor"].max().detach().cpu()),
                    "aln_attention_max": float(attention["aln"].max().detach().cpu()),
                }
            )

    labels = np.asarray(labels)
    probs = np.asarray(probs)
    summary, threshold_preds = binary_summary(labels, probs, args.threshold)
    for row, pred in zip(rows, threshold_preds):
        row["pred"] = int(pred)

    pd.DataFrame(rows).to_csv(os.path.join(args.save_dir, "eval_predictions.csv"), index=False)
    summary.update(
        {
            "checkpoint": args.checkpoint,
            "csv_path": args.csv_path,
            "tumor_dir": args.tumor_dir,
            "aln_dir": args.aln_dir,
        }
    )
    pd.DataFrame([summary]).to_csv(os.path.join(args.save_dir, "eval_summary.csv"), index=False)
    print("Feature eval acc {:.4f}, auc {:.4f}".format(summary["acc"], summary["auc"]))
    print("Saved eval results to {}".format(args.save_dir))


def build_parser():
    parser = argparse.ArgumentParser(description="MRMS evaluation")
    subparsers = parser.add_subparsers(dest="mode", required=True)

    tabular = subparsers.add_parser("tabular", help="evaluate tabular MRMS fusion checkpoint")
    tabular.add_argument("--csv_path", default="Data/test.csv")
    tabular.add_argument("--checkpoint", default="results/mrms_tabular/mrms_tabular_checkpoint.pt")
    tabular.add_argument("--clinical_lr", default=None)
    tabular.add_argument("--clinical_score_col", default=None)
    tabular.add_argument("--save_dir", default="eval_results/mrms_tabular")
    tabular.add_argument("--clinical_cols", default="")
    tabular.add_argument("--pathology_cols", default="")
    tabular.add_argument("--label_col", default=None)
    tabular.add_argument("--hidden_dim", type=int, default=32)
    tabular.add_argument("--dropout", type=float, default=0.25)
    tabular.add_argument("--batch_size", type=int, default=64)
    tabular.add_argument("--threshold", type=float, default=0.5)
    tabular.add_argument("--cpu", action="store_true")
    tabular.set_defaults(func=eval_tabular)

    feature = subparsers.add_parser("feature", help="evaluate full dual-branch MRMS checkpoint")
    feature.add_argument("--csv_path", default="dataset_csv/qingyi.csv")
    feature.add_argument("--tumor_dir", default="features/qingyi/512/res_34/tumor")
    feature.add_argument("--aln_dir", default="features/qingyi/512/res_34/yewo")
    feature.add_argument("--checkpoint", default="results/mrms_feature/mrms_feature_checkpoint.pt")
    feature.add_argument("--save_dir", default="eval_results/mrms_feature")
    feature.add_argument("--clinical_cols", default="")
    feature.add_argument("--clinical_score_col", default=None)
    feature.add_argument("--feature_subdirs", default=",".join(DEFAULT_FEATURE_SUBDIRS))
    feature.add_argument("--allow_multiscale", action="store_true")
    feature.add_argument("--existing_features_only", action="store_true", default=True)
    feature.add_argument("--all_rows", action="store_false", dest="existing_features_only")
    feature.add_argument("--no_clinical", action="store_true")
    feature.add_argument("--embed_dim", type=int, default=512)
    feature.add_argument("--attention_dim", type=int, default=256)
    feature.add_argument("--hidden_dim", type=int, default=256)
    feature.add_argument("--dropout", type=float, default=0.2)
    feature.add_argument("--B", type=int, default=10)
    feature.add_argument("--threshold", type=float, default=0.5)
    feature.add_argument("--cpu", action="store_true")
    feature.set_defaults(func=eval_feature)

    return parser


if __name__ == "__main__":
    cli_parser = build_parser()
    cli_args = cli_parser.parse_args()
    cli_args.func(cli_args)
