import numpy as np
import torch
from torch.utils.data import Dataset
import SimpleITK as sitk
import pickle
import os


def read_nii(path):
    read = sitk.ReadImage(path)
    arr = sitk.GetArrayFromImage(read)
    return arr


def count_zeros(matrix):
    count = np.count_nonzero(matrix == 0)
    return count


def call_fc(batch, args, device):
    x1s = [] # image
    ys = [] # labels
    for x1, y in batch:
        x1s.append(x1)
        y = int(y)
        ys.append(y)
    labels = torch.LongTensor(np.array(ys)).to(device)
    images = torch.FloatTensor(np.array(x1s)).to(device)
    return images, labels


class MMDataset(Dataset):
    def __init__(self, data, args):
        self.data = data
        self.args = args
    def __len__(self):
        return len(self.data)
    def __getitem__(self, index):
        name, label = self.data[index]
        pkl_dir = self.args.data_root + self.args.pkl_file
        sample = pkl_dir + '/' +  name + '.pkl'
        with open(sample, 'rb') as f:
            sample_one = pickle.load(f)
        image = sample_one[2]
        return image, label
