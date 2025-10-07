# 3D w/o seg

import SimpleITK as sitk
import pandas as pd
import numpy as np
import pickle
import os


def read_nii(path):
    read = sitk.ReadImage(path)
    arr = sitk.GetArrayFromImage(read)
    return arr

excel_data = './ .xlsx'
excel_file = pd.read_excel(excel_data,sheet_name='').astype('str')

sub = excel_file.iloc[:, 0]
LABEL = excel_file.iloc[:, 6]

dir_root = ''
pkl_root = ''

for i in range(sub.shape[0]):
    name = sub[i]
    label = LABEL[i]
    if label != '2':
        file_path = pkl_root + name + '.pkl'
        if os.path.exists(file_path):
            print(f"File {file_path} already exists. Skipping...")
            continue
        dir_path = dir_root + name + '/' + 'lowres' + '/'
        t1_path = dir_path + 't1.nii.gz'
        t1c_path = dir_path + 't1ce.nii.gz'
        t2_path = dir_path + 't2.nii.gz'
        fl_path = dir_path + 't2flair.nii.gz'
        adc_path = dir_path + 'adc.nii.gz'
        t1 = read_nii(t1_path)
        t1c = read_nii(t1c_path)
        t2 = read_nii(t2_path)
        fl = read_nii(fl_path)
        adc = read_nii(adc_path)
        image = np.array([t1,t1c,t2,fl,adc])
        sample = [name, image, label]
        sample_pkl = pkl_root + name + '.pkl'
        with open(sample_pkl, 'wb') as f:
            pickle.dump(sample, f)
            f.close()
        print(name)