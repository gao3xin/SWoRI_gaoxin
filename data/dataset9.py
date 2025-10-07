import numpy as np
import torch
from torch.utils.data import Dataset
import SimpleITK as sitk
from skimage.transform import resize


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
    def __init__(self, pkl, args):
        self.pkl = pkl
        self.args = args
    def __len__(self):
        return len(self.pkl)
    def __getitem__(self, index):
        name, label, image = self.pkl[index]
        return image, label
