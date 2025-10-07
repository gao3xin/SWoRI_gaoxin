import pandas as pd
# import Util
import torch.utils.data as data
import numpy as np
import torch
# from Util import *
import pickle
import SimpleITK as sitk
import ast
import pickle
import config_train
import config_test


def read_nii(path):
    read = sitk.ReadImage(path)
    arr = sitk.GetArrayFromImage(read)
    return arr


class Outerdataset(data.Dataset):
    def __init__(self, xlsx_path):
        df = pd.read_excel(xlsx_path,sheet_name='v4').astype('str')
        columns_to_keep = ['ID','label']
        self.df = df[columns_to_keep]
        self.len = len(self.df)

    def __getitem__(self, index):
        label = self.df.loc[index, 'label']
        label = int(label)
        label = torch.tensor(label)

        name = self.df.loc[index, 'ID']
        dir_root = ''
        dir_path = dir_root + name + ''
        dir_root_lack = ''
        t1_path = dir_path + 't1.nii.gz'
        t1c_path = dir_path + 't1ce.nii.gz'
        t2_path = dir_path + 't2.nii.gz'
        fl_path = dir_root_lack + name + '.nii.gz'
        adc_path = dir_path + 'adc.nii.gz'

        t1 = read_nii(t1_path)
        t1c = read_nii(t1c_path)
        t2 = read_nii(t2_path)
        fl = read_nii(fl_path)
        adc = read_nii(adc_path)
        new_t1 = np.zeros([8, 256, 256])
        for j in range(8):
            slice = j * 24 + 32
            new_t1[j, :, :] = t1[slice, :, :]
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

        image = np.array([new_t1, new_t1c, new_t2, new_fl, new_adc])

        # C,H,W
        img_r = image.reshape((40, 256, 256))
        img_t = torch.as_tensor(img_r.copy()).float()

        return img_t, label

    def __len__(self):
        return self.len


class Outerdataset_final(data.Dataset):
    def __init__(self, xlsx_path):
        df = pd.read_excel(xlsx_path).astype('str')
        columns_to_keep = ['name','label']
        self.df = df[columns_to_keep]
        self.len = len(self.df)

    def __getitem__(self, index):
        label = self.df.loc[index, 'label']
        label = int(label)
        label = torch.tensor(label)
        name = self.df.loc[index, 'name']
        pkl_name = config_train.data_root + config_train.pkl_file + name + '.pkl'
        with open(pkl_name, 'rb') as file:
            data = pickle.load(file)
        _, image = data[0], data[2]
        # C,H,W
        img_r = image.reshape((40, 256, 256))
        img_t = torch.as_tensor(img_r.copy()).float()

        return img_t, label

    def __len__(self):
        return self.len


class Outerdataset_test(data.Dataset):
    def __init__(self, xlsx_path):
        df = pd.read_excel(config_test.data_path,sheet_name='').astype('str')
        columns_to_keep = ['name','label']
        self.df = df[columns_to_keep]
        self.len = len(self.df)

    def __getitem__(self, index):
        label = self.df.loc[index, 'label']
        label = int(label)
        label = torch.tensor(label)

        name = self.df.loc[index, 'name']
        pkl_name = config_test.pkl_dir + name + '.pkl'
        with open(pkl_name, 'rb') as file:
            data = pickle.load(file)
        _, image = data[0], data[2]
        # C,H,W
        img_r = image.reshape((40, 256, 256))
        img_t = torch.as_tensor(img_r.copy()).float()
        return img_t, label

    def __len__(self):
        return self.len


if __name__ == '__main__':
    xlsx_path=" "
    test_data=Outerdataset(xlsx_path)
    print(test_data[0])






