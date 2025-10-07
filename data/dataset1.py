import numpy as np
import torch
from torch.utils.data import Dataset
import time


def call_fc(batch, tokenizer, args, device):
    x2s = [] # text
    ys = [] # labels

    for x2, y in batch:
        x2 = x2.replace(' ','')
        x2 = x2.replace('_x000D_','\n')
        x2 = x2.replace('\n','')
        x2s.append(x2)
        y = int(y)
        ys.append(y)
    inputs = tokenizer.batch_encode_plus(x2s, max_length=args.max_seq_len, truncation=True, padding=True, return_tensors="pt")
    labels = torch.LongTensor(np.array(ys)).to(device)
    inputs = {k:v.to(device) for k, v in inputs.items()}
    return inputs, labels


class MMDataset(Dataset):
    def __init__(self, pkl, args):
        self.pkl = pkl
        self.args = args
    def __len__(self):
        return len(self.pkl)
    def __getitem__(self, index):
        text, label = self.pkl[index]
        return text, label