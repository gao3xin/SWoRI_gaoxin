import os
os.environ["CUDA_VISIBLE_DEVICES"] = "0"
import argparse
import numpy as np
import sys
from sklearn.metrics import f1_score, accuracy_score, classification_report, confusion_matrix, roc_auc_score
from tqdm import tqdm
import torch
import random
import pandas as pd
import torch.nn as nn
from torch.utils.data import DataLoader
from data import MMDataset, call_fc
from model import BertClf, ImgCls
torch.autograd.set_detect_anomaly(True)
CUDA_LAUNCH_BLOCKING=1
import pickle
import time
from sklearn.preprocessing import label_binarize
device = "cuda" if torch.cuda.is_available() else "cpu"

model_dict = {
    "bert": BertClf,
    "img": ImgCls
}

def get_args():
    parser = argparse.ArgumentParser(description="Train Models")

    parser.add_argument("--save_name", type=str,default='')
    parser.add_argument('--data_root', type=str, default='')
    parser.add_argument('--data_file', type=str, default=' .xlsx')
    parser.add_argument('--pkl_file', type=str, default=' .pkl')
    parser.add_argument("--save_root", type=str,default='')

    parser.add_argument("--hidden_sz", type=int, default=768)
    parser.add_argument("--img_embed_pool_type", type=str, default="avg", choices=["max", "avg"])
    parser.add_argument("--img_hidden_sz", type=int, default=512) # 2D MedMNIST & 3D Med & VIT & swin
    # parser.add_argument("--img_hidden_sz", type=int, default=1664) # DenseNet &
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--model", type=str, default="img",choices=["bert", "img"])
    parser.add_argument("--num_image_embeds", type=int, default=1)
    parser.add_argument("--n_classes", type=int, default=2)
    parser.add_argument("--inp", type=int, default=5)  # 2D MedMNIST & 3D Med & VIT & swin
    # parser.add_argument("--inp", type=int, default=24)  # DenseNet

    parser.add_argument("--save_model", type=str,default='model/')
    parser.add_argument("--save_data", type=str,default='data/')
    parser.add_argument("--repeat_time", type=int,default=5)
    return parser


def train():
    parser = get_args()
    args, remaining_args = parser.parse_known_args()
    for arg, value in vars(args).items():
        print(f'{arg} = {value}')
    print('device:', device)
    print('cuda available ?:', torch.cuda.is_available())

    test_list = pd.read_excel(args.data_root + args.data_file, sheet_name='test').astype('str')

    test_name_list = test_list['name'].values
    test_label_list = test_list['label'].values

    #  2DMedMNIST
    img_pkl = args.data_root + args.pkl_file
    with open(img_pkl, 'rb') as file:
        data = pickle.load(file)
    test_data = []
    for sample in data:
        name = sample[0]
        label = sample[1]
        image = sample[2]
        if name in test_name_list:
            test_data.append([name,label,image])

    # 2D Densenetv2
    # test_data = [[x, y] for x, y in zip(test_name_list, test_label_list)]

    # 3D MedMNIST
    # test_data = [[x, y] for x, y in zip(test_name_list, test_label_list)]
    # test_list_name = np.hstack((test_list_name_0,test_list_name_1,test_list_name_2))
    # test_list_label = np.hstack((test_list_label_0,test_list_label_1,test_list_label_2))

    test_data = MMDataset(test_data, args)
    test_data = DataLoader(test_data, shuffle=False, batch_size=args.batch_size, drop_last=False,
                           collate_fn=lambda x: call_fc(x, args, device))

    model = model_dict[args.model]
    model = model(args)
    model.to(device)

    for i in range(args.repeat_time):
        model_path = args.save_root + args.save_model + args.save_name + '-f' + str(i+1) + '_best_loss.pkl'
        model.load_state_dict(torch.load(model_path))
        preds = []
        tgts = []
        outs = []
        model.eval()
        pbar = tqdm(test_data, ncols=150)
        with torch.no_grad():
            for step, (x, y) in enumerate(pbar):
                out = model(x)
                outs.append(out.cpu().detach().numpy())
                pred = torch.argmax(out, dim=-1)
                preds.append(pred.cpu().detach().numpy())
                tgt = y.cpu().detach().numpy()
                tgts.append(tgt)
        tgts = np.concatenate(tgts, axis=0)
        preds = np.concatenate(preds, axis=0)
        outs = np.concatenate(outs, axis=0)
        test_out = {'GT': tgts, 'Pre': preds, 'Out': outs}
        pkl = args.save_root + args.save_data + '/' + args.save_name + '-fold_' + str(i) + ' .pth'
        with open(pkl, 'wb') as f:
            pickle.dump(test_out, f)
            f.close()

        metrics = {}
        np.set_printoptions(precision=6, suppress=False)
        metrics["macro_f1"] = f1_score(tgts, preds, average="macro")
        metrics["micro_f1"] = f1_score(tgts, preds, average="micro")
        metrics['weighted_f1'] = f1_score(tgts, preds, average='weighted')
        metrics["accuracy"] = accuracy_score(tgts, preds)
        cls_report = classification_report(tgts, preds, digits=6)
        confusion_m = confusion_matrix(tgts, preds)
        print('best loss model test result: ')
        print(metrics)
        print('classification_report:\n', cls_report)
        print('confusion_matrix:\n', confusion_m)

        tgts = np.array(tgts)
        preds = outs[:, 1]
        roc_auc = roc_auc_score(tgts, preds)
        print('roc_auc:', roc_auc)
        print('----------------------------------------- \n')


if __name__ == '__main__':
    train()


