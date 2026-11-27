import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import pdb
import os
import pandas as pd
from utils.utils import *
from PIL import Image
from math import floor
import matplotlib.pyplot as plt
from datasets.wsi_dataset1 import Wsi_Region
import h5py
from wsi_core.WholeSlideImage import WholeSlideImage
from scipy.stats import percentileofscore
import math
from utils.file_utils import save_hdf5
from scipy.stats import percentileofscore

device=torch.device("cuda" if torch.cuda.is_available() else "cpu")

def score2percentile(score, ref):
    percentile = percentileofscore(ref, score)
    return percentile

def drawHeatmap(scores, coords, slide_path=None, wsi_object=None, vis_level = -1, **kwargs):
    if wsi_object is None:
        wsi_object = WholeSlideImage(slide_path)
        print(wsi_object.name)
    
    wsi = wsi_object.getOpenSlide()
    if vis_level < 0:
        vis_level = wsi.get_best_level_for_downsample(32)
    
    heatmap = wsi_object.visHeatmap(scores=scores, coords=coords, vis_level=vis_level, **kwargs)
    return heatmap

def initialize_wsi(wsi_path, seg_mask_path=None, seg_params=None, filter_params=None):
    wsi_object = WholeSlideImage(wsi_path)
    if seg_params['seg_level'] < 0:
        best_level = wsi_object.wsi.get_best_level_for_downsample(32)
        seg_params['seg_level'] = best_level

    wsi_object.segmentTissue(**seg_params, filter_params=filter_params)
    wsi_object.saveSegmentation(seg_mask_path)
    return wsi_object

def compute_from_patches(wsi_object_tumor, wsi_object_yewo, clam_pred=None, model=None, feature_extractor=None, batch_size=512,
    tumor_attn_save_path=None, yewo_attn_save_path=None, tumor_ref_scores=None, yewo_ref_scores=None, tumor_feat_save_path=None, yewo_feat_save_path=None, **wsi_kwargs):
    top_left = wsi_kwargs['top_left']
    bot_right = wsi_kwargs['bot_right']
    patch_size = wsi_kwargs['patch_size']
    
    roi_dataset = Wsi_Region(wsi_object_tumor, wsi_object_yewo, **wsi_kwargs)

    roi_loader = get_simple_loader2(roi_dataset, batch_size=batch_size, num_workers=8)
    # print('total number of patches to process: ', len(roi_dataset))

    num_batches = len(roi_loader)
    # print('number of batches: ', len(roi_loader))
    mode = "w"
    for idx, (tumor_roi, yewo_roi, tumor_coords, yewo_coords) in enumerate(roi_loader):
        tumor_roi = tumor_roi.to(device)
        yewo_roi = yewo_roi.to(device)
        tumor_coords = tumor_coords.numpy()
        yewo_coords = yewo_coords.numpy()

        with torch.no_grad():
            tumor_features = feature_extractor(tumor_roi)
            yewo_features = feature_extractor(yewo_roi)
            if tumor_attn_save_path is not None:
                A1, A2 = model(tumor_features, yewo_features, attention_only=True)
           
                if A1.size(0) > 1: #CLAM multi-branch attention
                    A1 = A1[clam_pred]

                if A2.size(0) > 1: #CLAM multi-branch attention
                    A2 = A2[clam_pred]

                A1 = A1.view(-1, 1).cpu().numpy()
                A2 = A2.view(-1, 1).cpu().numpy()

                if ref_scores is not None:
                    for score_idx in range(len(A1)):
                        A1[score_idx] = score2percentile(A1[score_idx], tumor_ref_scores)
                        A2[score_idx] = score2percentile(A2[score_idx], yewo_ref_scores)

                tumor_asset_dict = {'tumor_attention_scores': A1, 'tumor_coords': tumor_coords}
                yewo_asset_dict = {'yewo_attention_scores': A2, 'yewo_coords': yewo_coords}
                tumor_save_path = save_hdf5(tumor_attn_save_path, tumor_asset_dict, mode=mode)
                yewo_save_path = save_hdf5(yewo_attn_save_path, yewo_asset_dict, mode=mode)

    
        if idx % math.ceil(num_batches * 0.05) == 0:
            print('processed {} / {}'.format(idx, num_batches))

        if tumor_feat_save_path is not None:
            tumor_asset_dict = {'tumor_features': tumor_features.cpu().numpy(), 'tumor_coords': tumor_coords}
            save_hdf5(tumor_feat_save_path, tumor_asset_dict, mode=mode)

        if yewo_feat_save_path is not None:
            yewo_asset_dict = {'yewo_features': yewo_features.cpu().numpy(), 'yewo_coords': yewo_coords}
            save_hdf5(yewo_feat_save_path, yewo_asset_dict, mode=mode)

        mode = "a"
    return tumor_attn_save_path, yewo_attn_save_path, tumor_feat_save_path, yewo_feat_save_path, wsi_object_tumor, wsi_object_yewo
