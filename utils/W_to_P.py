# W_to_P.py  ->  run_tile.sh
import os.path
import h5py
import openslide
from glob import glob
import pandas as pd

file_path = glob('/media/data/wq/CLAM-master/patch/patches_x20/*.h5')
slides = pd.read_csv('/media/data/wq/CLAM-master/dataset_csv/response_vs_no1.csv')
slides = slides['case_id'].tolist()
for file in file_path:
    slide_id = os.path.splitext(os.path.basename(file))[0]
    save_path = os.path.join('/media/data/wq/nuclear_segandcls-main/dataset/patches1', str(slide_id))
    if int(slide_id) not in slides:
        continue
    if os.path.isdir(save_path):
        print(str(slide_id)+' has exits!')
        continue
    print(slide_id+' is processing!')
    if not os.path.exists(save_path):
        os.mkdir(save_path)
    mrxs = glob('/media/data/wq/wsi/' + str(slide_id) + '/*.mrxs')[0]
    with h5py.File(file, 'r') as hdf5_file:
        coords = hdf5_file['coords'][:]
        print(str(len(coords))+' patches')
        wsi = openslide.open_slide(mrxs)
        idx = 0
        for coord in coords:
            img = wsi.read_region(coord, 0, (256, 256)).convert('RGB')
            img.save(save_path + '/' + str(slide_id) + '-' + str(idx) + '.png')
            idx += 1
# print(img)
