"""ImageNet ResNet-34: 512D per tile; stack magnifications along instances."""
import argparse
import glob
import hashlib
import json
import os

import h5py
import numpy as np
import pandas as pd
import torch
import openslide
from torch.utils.data import DataLoader
from datasets.dataset_h5 import Whole_Slide_Bag_FP
from models.resnet_custom import resnet34_baseline
from utils.utils import collate_features
from utils.file_utils import save_hdf5


def compute_w_loader(file_paths, output_path, wsi, model, batch_size=256,
                     verbose=0, print_every=20, pretrained=True,
                     custom_downsample=1, target_patch_size=-1, num_workers=0):
    if len(file_paths) != 3:
        raise ValueError('Expected coordinate files in 40x, 20x, 10x order.')
    model.eval()
    device = next(model.parameters()).device
    mode = 'w'  # truncate once per extraction, never append to a previous run
    for i, file_path in enumerate(file_paths, 1):
        dataset = Whole_Slide_Bag_FP(file_path=file_path, wsi=wsi,
            pretrained=pretrained, custom_downsample=custom_downsample,
            target_patch_size=target_patch_size)
        if len(dataset) == 0:
            raise ValueError('Empty patch bag: ' + file_path)
        loader = DataLoader(dataset, batch_size=batch_size, shuffle=False,
            num_workers=num_workers, collate_fn=collate_features)
        for batch, coords in loader:
            with torch.no_grad():
                features = model(batch.to(device)).cpu().numpy()
            if features.ndim != 2 or features.shape[1] != 512 or not np.isfinite(features).all():
                raise ValueError('Expected finite N x 512 ResNet-34 features.')
            save_hdf5(output_path, {'features'+str(i): features,
                'coords'+str(i): coords}, attr_dict=None, mode=mode)
            mode = 'a'
    return output_path


def resolve_slide(value, root, extension):
    raw = str(value).strip()
    stem = os.path.splitext(os.path.basename(raw))[0]
    # Historical MRXS CSVs may name a scan under its numeric case folder.
    parent = os.path.basename(os.path.dirname(raw))
    slide_id = parent if parent.isdigit() and not stem.isdigit() else stem
    candidates = [raw, os.path.join(root, raw), os.path.join(root, slide_id+extension)]
    candidates += glob.glob(os.path.join(root, slide_id, '*'+extension))
    matches = sorted(set(os.path.abspath(p) for p in candidates if os.path.isfile(p)))
    if len(matches) != 1:
        raise ValueError('Expected one slide for {}: {}'.format(raw, matches))
    return slide_id, matches[0]


def extract_case(paths, slide_path, slide_id, model, args, config):
    outputs = [os.path.join(args.feat_dir, folder, slide_id+ext)
        for folder, ext in [('h5_files_ms', '.h5'), ('pt_files_ms', '.pt'), ('metadata', '.json')]]
    for path in outputs:
        os.makedirs(os.path.dirname(path), exist_ok=True)
    case_config = dict(config, slide_path=os.path.abspath(slide_path),
                       coordinate_paths=[os.path.abspath(p) for p in paths])
    if any(os.path.exists(p) for p in outputs) and not args.no_auto_skip:
        if all(os.path.isfile(p) for p in outputs):
            with open(outputs[2]) as handle:
                previous = json.load(handle)
            if previous.get('config') == case_config:
                print('Skipped verified extraction: ' + slide_id)
                return
        raise FileExistsError('Existing/unverified features: use a NEW --feat_dir. '
                              '--no_auto_skip explicitly permits replacement.')
    temporary = [p+'.partial' for p in outputs]
    try:
        with openslide.open_slide(slide_path) as wsi:
            compute_w_loader(paths, temporary[0], wsi, model, args.batch_size,
                custom_downsample=args.custom_downsample,
                target_patch_size=args.target_patch_size, num_workers=args.num_workers)
        with h5py.File(temporary[0], 'r') as handle:
            arrays = [handle['features'+str(i)][:] for i in (1, 2, 3)]
        features = torch.from_numpy(np.concatenate(arrays, axis=0))
        torch.save(features, temporary[1])
        with open(temporary[2], 'w') as handle:
            json.dump({'config': case_config, 'shape': list(features.shape),
                       'scale_shapes': [list(a.shape) for a in arrays]}, handle, indent=2)
        for src, dst in zip(temporary, outputs):
            os.replace(src, dst)
        print('{}: {}'.format(slide_id, tuple(features.shape)))
    finally:
        for path in temporary:
            if os.path.isfile(path):
                os.remove(path)


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('data_h5_dir', 'data_slide_dir', 'csv_path', 'feat_dir'):
        parser.add_argument('--'+name, required=True)
    parser.add_argument('--slide_ext', default='.mrxs')
    parser.add_argument('--batch_size', type=int, default=256)
    parser.add_argument('--no_auto_skip', action='store_true')
    parser.add_argument('--custom_downsample', type=int, default=1)
    parser.add_argument('--target_patch_size', type=int, default=-1)
    parser.add_argument('--num_workers', type=int, default=0)
    parser.add_argument('--cpu', action='store_true')
    return parser


def main():
    args = build_parser().parse_args()
    rows = pd.read_csv(args.csv_path, dtype={'slide_id': str})
    if 'slide_id' not in rows or rows['slide_id'].isnull().any():
        raise ValueError('CSV requires nonempty slide_id values.')
    cases = [resolve_slide(value, args.data_slide_dir, args.slide_ext) for value in rows.slide_id]
    if len(set(case[0] for case in cases)) != len(cases):
        raise ValueError('Duplicate resolved slide IDs.')
    model = resnet34_baseline(pretrained=True).eval()
    digest = hashlib.sha256()
    for name, tensor in model.state_dict().items():
        digest.update(name.encode('utf-8'))
        digest.update(tensor.cpu().numpy().tobytes())
    config = {'encoder': 'resnet34', 'blocks': [3, 4, 6, 3], 'feature_dim': 512,
              'weights_sha256': digest.hexdigest(), 'pretrained': 'ImageNet',
              'pca': False, 'scales': [40, 20, 10], 'concatenation_axis': 0,
              'custom_downsample': args.custom_downsample,
              'target_patch_size': args.target_patch_size,
              'normalization': 'ImageNet mean/std'}
    device = torch.device('cuda' if torch.cuda.is_available() and not args.cpu else 'cpu')
    model.to(device)
    for slide_id, slide_path in cases:
        paths = [os.path.join(args.data_h5_dir, 'patch_'+str(scale), slide_id+'.h5')
                 for scale in (40, 20, 10)]
        if not all(os.path.isfile(path) for path in paths):
            raise FileNotFoundError('Missing scale coordinates: ' + str(paths))
        extract_case(paths, slide_path, slide_id, model, args, config)


if __name__ == '__main__':
    main()
