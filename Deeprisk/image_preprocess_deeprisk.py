import pandas as pd
import SimpleITK as sitk
import numpy as np
import pickle
import os


def read_nii(path):
    read = sitk.ReadImage(path)
    arr = sitk.GetArrayFromImage(read)
    return arr

excel_file = pd.read_excel('',sheet_name='').astype('str')
sub = excel_file.iloc[:,0]
LABEL = excel_file.iloc[:,6]
dir_root = ''
save_path = ""

print(len(sub))
print("start processing")

for i in range(len(sub)):
    print(i)
    name = sub[i]
    label = LABEL[i]
    file_path = save_path + name + ".pkl"
    if os.path.exists(file_path):
        print(f"File {file_path} already exists. Skipping...")
        continue
    dir_path = dir_root + name + '/' + 'origres' + '/'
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

    new_t1 = np.zeros([8,256,256])
    for j in range(8):
        slice = j * 24 + 32
        new_t1[j,:,:] = t1[slice,:,:]
    new_t1c = np.zeros([8, 256, 256])
    for j in range(8):
        slice = j * 24 + 32
        new_t1c[j, :, :] = t1c[slice, :, :]
    new_t2 = np.zeros([8, 256, 256])
    for j in range(8):
        slice = j * 24 + 32
        new_t2[j, :, :] = t2[slice, :, :]
    new_fl = np.zeros([8, 256, 256])
    for j in range(8):
        slice = j * 24 + 32
        new_fl[j, :, :] = fl[slice, :, :]
    new_adc = np.zeros([8, 256, 256])
    for j in range(8):
        slice = j * 24 + 32
        new_adc[j, :, :] = adc[slice, :, :]

    image = np.array([new_t1,new_t1c,new_t2,new_fl,new_adc])
    data = [name, label, image]
    single_list = data

    print(save_path + single_list[0])
    with open(save_path + single_list[0] + ".pkl", 'wb') as f:
        pickle.dump(data, f)


