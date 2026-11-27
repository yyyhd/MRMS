import os.path
import h5py
import openslide
from glob import glob
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

h5_file = glob('/media/data/cyq/WSI/patch/tumor/benyuan/patch_40/720258.h5')[0]
mrxs = glob('/media/data/cyq/WSI/wsi/benyuan/tumor/720258/*.mrxs')[0]
save_path = '/media/data/cyq/WSI/seg_cell/test'
idx = 0
with h5py.File(h5_file, 'r') as hdf5_file:
    coords = hdf5_file['coords'][:]
    wsi = openslide.open_slide(mrxs)
    for coord in coords:
        img = wsi.read_region(coord, 0, (256, 256)).convert('RGB')
        image_array = np.array(img)
        # 计算像素均值
        mean_pixel = np.mean(image_array)
        print("111111111111111111", mean_pixel)
        # plt.imshow(img)
        # plt.show()
        idx = idx+1
        img.save(save_path + '/' + str(mean_pixel) + "-"+"idx"+'.png')

