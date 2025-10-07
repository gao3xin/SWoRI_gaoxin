#  2D w/ seg

import pandas as pd
import SimpleITK as sitk
import numpy as np
import pickle
import os


def read_nii(path):
    read = sitk.ReadImage(path)
    arr = sitk.GetArrayFromImage(read)
    return arr


def count_zeros(matrix):
    count = np.count_nonzero(matrix == 0)
    return count


def convert_to_binary(matrix):
    binary_matrix = np.where(matrix != 0, 1, 0)
    return binary_matrix

excel_file = pd.read_excel('./.xlsx',sheet_name='v2').astype('str')


sub = excel_file.iloc[:,0]
LABEL = excel_file.iloc[:,6]

dir_root = ''
pkl = ''
image_2D = []

for i in range(sub.shape[0]):
    name = sub[i]
    label = LABEL[i]
    if label != '2':
        dir_path = dir_root + name + '/' + 'origres' + '/'
        t1_path = dir_path + 't1.nii.gz'
        t1c_path = dir_path + 't1ce.nii.gz'
        t2_path = dir_path + 't2.nii.gz'
        fl_path = dir_path + 't2flair.nii.gz'
        adc_path = dir_path + 'adc.nii.gz'
        mask_path = dir_path + 'segmentation_native_t1ce.nii.gz'
        t1 = read_nii(t1_path)
        t1c = read_nii(t1c_path)
        t2 = read_nii(t2_path)
        fl = read_nii(fl_path)
        adc = read_nii(adc_path)
        mask = read_nii(mask_path)
        count_temp = 65536
        slice_num = 0
        for j in range(mask.shape[0]):
            slice = mask[j,:,:]
            count_0 = count_zeros(slice)
            if count_0 < count_temp:
                count_temp = count_0
                mask_max = slice
                slice_num = j
        if slice_num == 0:
            slice_num = 128
        masked_t1 = t1[slice_num,:,:]
        masked_t1c = t1c[slice_num,:,:]
        masked_t2 = t2[slice_num, :, :]
        masked_fl = fl[slice_num, :, :]
        masked_adc = adc[slice_num, :, :]
        image = np.array([masked_t1,masked_t1c,masked_t2,masked_fl,masked_adc])
        data = [name, label, image]
        image_2D.append(data)
        print(i)


with open(pkl,'wb') as f:
    pickle.dump(image_2D,f)
    f.close()



