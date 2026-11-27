import os

import h5py
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset


DEFAULT_CLINICAL_COLUMNS = ["age", "ER", "PR", "HER2", "Ki67", "fenzifenxing"]
DEFAULT_PATHOLOGY_COLUMNS = ["wsi_T", "wsi_A", "wsi_T+A"]
DEFAULT_FEATURE_SUBDIRS = ["pt_files_ms1", "pt_files_ms", "pt_files_x40", "h5_files_ms", "h5_files_x40", ""]


def read_mrms_csv(csv_path):
    if isinstance(csv_path, pd.DataFrame):
        data = csv_path.copy()
    else:
        data = pd.read_csv(csv_path)
    data.columns = [str(col).lstrip("\ufeff") for col in data.columns]
    if "case_id" not in data.columns and "slide_id" in data.columns:
        data["case_id"] = data["slide_id"].astype(str)
    return data


def _to_2d_float_tensor(features):
    features = torch.as_tensor(features).float()
    if features.dim() == 1:
        features = features.unsqueeze(0)
    if features.dim() != 2:
        raise ValueError("Feature tensors must have shape [n_tiles, feature_dim].")
    return features


def _load_feature_file(path):
    if path.endswith(".pt"):
        return _to_2d_float_tensor(torch.load(path, map_location="cpu"))

    if path.endswith(".h5"):
        with h5py.File(path, "r") as hdf5_file:
            if "features" in hdf5_file:
                return _to_2d_float_tensor(hdf5_file["features"][:])
            # Multiscale extractor saves 40x, 20x, 10x separately. They are
            # concatenated along the instance dimension, not feature channels.
            keys = ["features1", "features2", "features3"]
            if not all(key in hdf5_file for key in keys):
                raise ValueError("HDF5 needs 'features' or all of features1/2/3.")
            return torch.cat([_to_2d_float_tensor(hdf5_file[key][:])
                              for key in keys], dim=0)

    raise ValueError("Unsupported feature file: {}".format(path))


def _feature_candidates(region_dir, slide_id, feature_subdirs):
    slide_id = str(slide_id)
    for subdir in feature_subdirs:
        base_dir = os.path.join(region_dir, subdir) if subdir else region_dir
        yield os.path.join(base_dir, "{}.pt".format(slide_id))
        yield os.path.join(base_dir, "{}.h5".format(slide_id))


def load_region_features(region_dir, slide_id, feature_subdirs=None, allow_multiscale=False):
    feature_subdirs = feature_subdirs or DEFAULT_FEATURE_SUBDIRS
    found = []
    found_paths = []

    for path in _feature_candidates(region_dir, slide_id, feature_subdirs):
        if os.path.isfile(path):
            # .pt and .h5 in the same subdirectory are alternative encodings of
            # one bag, not additional magnifications to count twice.
            if any(os.path.dirname(previous) == os.path.dirname(path)
                   for previous in found_paths):
                continue
            try:
                found.append(_load_feature_file(path))
                found_paths.append(path)
            except Exception as exc:
                raise RuntimeError("Could not load feature file {}: {}".format(path, exc))
            if not allow_multiscale:
                break

    if not found:
        raise FileNotFoundError(
            "No feature file found for slide {} under {}. Checked subdirs: {}".format(
                slide_id, region_dir, ",".join(feature_subdirs)
            )
        )

    return torch.cat(found, dim=0)


class MRMSFeatureDataset(Dataset):
    """Dataset for full MRMS MIL training with tumor and ALN feature bags."""

    def __init__(
        self,
        csv_path,
        tumor_dir,
        aln_dir,
        clinical_columns=None,
        clinical_score_col=None,
        label_col="label",
        feature_subdirs=None,
        allow_multiscale=False,
        label_dict=None,
    ):
        self.slide_data = read_mrms_csv(csv_path)
        self.tumor_dir = tumor_dir
        self.aln_dir = aln_dir
        self.clinical_columns = clinical_columns or []
        self.clinical_score_col = clinical_score_col
        self.label_col = label_col
        self.feature_subdirs = feature_subdirs or DEFAULT_FEATURE_SUBDIRS
        self.allow_multiscale = allow_multiscale
        self.label_dict = label_dict or {0: 0, 1: 1}

        missing = [col for col in ["slide_id", label_col] if col not in self.slide_data.columns]
        if missing:
            raise ValueError("Missing required CSV columns: {}".format(",".join(missing)))

        clinical_missing = [col for col in self.clinical_columns if col not in self.slide_data.columns]
        if clinical_missing:
            raise ValueError("Missing clinical columns: {}".format(",".join(clinical_missing)))

    def __len__(self):
        return len(self.slide_data)

    def __getitem__(self, idx):
        row = self.slide_data.iloc[idx]
        slide_id = str(row["slide_id"])
        label = self.label_dict.get(row[self.label_col], row[self.label_col])

        tumor_features = load_region_features(
            self.tumor_dir, slide_id, self.feature_subdirs, self.allow_multiscale
        )
        aln_features = load_region_features(
            self.aln_dir, slide_id, self.feature_subdirs, self.allow_multiscale
        )

        if self.clinical_columns:
            clinical_features = torch.tensor(row[self.clinical_columns].astype(float).values, dtype=torch.float32)
        else:
            clinical_features = torch.empty(0, dtype=torch.float32)

        if self.clinical_score_col and self.clinical_score_col in row.index:
            clinical_score = torch.tensor([float(row[self.clinical_score_col])], dtype=torch.float32)
        else:
            clinical_score = torch.empty(0, dtype=torch.float32)

        return tumor_features, aln_features, clinical_features, clinical_score, int(label), slide_id


class MRMSTabularDataset(Dataset):
    """Dataset for the provided CSVs with precomputed WSI scores."""

    def __init__(
        self,
        csv_path,
        pathology_columns=None,
        clinical_columns=None,
        clinical_score=None,
        label_col="label",
    ):
        self.slide_data = read_mrms_csv(csv_path)
        self.pathology_columns = pathology_columns or DEFAULT_PATHOLOGY_COLUMNS
        self.clinical_columns = clinical_columns or DEFAULT_CLINICAL_COLUMNS
        self.clinical_score = clinical_score
        self.label_col = label_col

        required = ["slide_id", label_col] + self.pathology_columns + self.clinical_columns
        missing = [col for col in required if col not in self.slide_data.columns]
        if missing:
            raise ValueError("Missing required CSV columns: {}".format(",".join(missing)))

    def __len__(self):
        return len(self.slide_data)

    def __getitem__(self, idx):
        row = self.slide_data.iloc[idx]
        pathology = torch.tensor(row[self.pathology_columns].astype(float).values, dtype=torch.float32)
        clinical = torch.tensor(row[self.clinical_columns].astype(float).values, dtype=torch.float32)
        label = int(row[self.label_col])
        slide_id = str(row["slide_id"])

        if self.clinical_score is None:
            clinical_score = torch.empty(0, dtype=torch.float32)
        else:
            clinical_score = torch.tensor([float(self.clinical_score[idx])], dtype=torch.float32)

        return pathology, clinical, clinical_score, label, slide_id


def collate_mrms_feature(batch):
    if len(batch) != 1:
        raise ValueError("MRMS feature bags are variable length; use batch_size=1.")
    tumor, aln, clinical, clinical_score, label, slide_id = batch[0]
    return tumor, aln, clinical, clinical_score, torch.LongTensor([label]), [slide_id]


def split_existing_feature_rows(csv_path, tumor_dir, aln_dir, feature_subdirs=None):
    """Keep rows that have both tumor and ALN features; useful for example data."""
    data = read_mrms_csv(csv_path)
    keep_rows = []
    missing_rows = []

    for _, row in data.iterrows():
        slide_id = str(row["slide_id"])
        has_tumor = any(os.path.isfile(path) for path in _feature_candidates(tumor_dir, slide_id, feature_subdirs or DEFAULT_FEATURE_SUBDIRS))
        has_aln = any(os.path.isfile(path) for path in _feature_candidates(aln_dir, slide_id, feature_subdirs or DEFAULT_FEATURE_SUBDIRS))
        if has_tumor and has_aln:
            keep_rows.append(row)
        else:
            missing_rows.append(slide_id)

    return pd.DataFrame(keep_rows), missing_rows
