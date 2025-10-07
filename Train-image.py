import os
os.environ["CUDA_VISIBLE_DEVICES"] = "1"
import argparse
import numpy as np
import sys
from sklearn.metrics import f1_score, accuracy_score, classification_report, confusion_matrix, roc_auc_score
from tqdm import tqdm
import torch
import random
import pandas as pd
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from glob import glob
from transformers import BertTokenizer, AdamW, get_linear_schedule_with_warmup, AutoTokenizer
from data import MMDataset, call_fc
from model import BertClf, ImgCls
import pylab as plt
import SimpleITK as sitk
import pickle
from sklearn.metrics import roc_curve,auc
from sklearn.preprocessing import label_binarize
from scipy import interp
from itertools import cycle
import random
torch.autograd.set_detect_anomaly(True)
CUDA_LAUNCH_BLOCKING=1
import torch.optim.lr_scheduler as lr_scheduler
import math
device = "cuda" if torch.cuda.is_available() else "cpu"


model_dict = {
    "bert": BertClf,
    "img": ImgCls
}


class Logger(object):
    def __init__(self, filename, add_flag=True, stream=sys.stdout):
        self.terminal = stream
        print("filename:", filename)
        self.filename = filename
        self.add_flag = add_flag
        # self.log = open(filename, 'a+')
    def write(self, message):
        if self.add_flag:
            with open(self.filename, 'a+') as log:
                self.terminal.write(message)
                log.write(message)
        else:
            with open(self.filename, 'w') as log:
                self.terminal.write(message)
                log.write(message)
    def flush(self):
        pass


def read_nii(path):
    read = sitk.ReadImage(path)
    arr = sitk.GetArrayFromImage(read)
    return arr


def get_optimizer(model, args):
    optimizer = optim.Adam(model.parameters(), lr=args.lr)
    return optimizer


def get_scheduler(optimizer, args):
    return optim.lr_scheduler.StepLR(optimizer,step_size=args.lr_patience,gamma=args.lr_factor,last_epoch=-1,verbose=True)


def freeze(module):
    for parameter in module.parameters():
        parameter.requires_grad = False


class WarmupCosineAnnealingLR(lr_scheduler._LRScheduler):
    def __init__(self, optimizer, warmup_epochs, max_epochs, warmup_start_lr, max_lr, last_epoch=-1):
        self.warmup_epochs = warmup_epochs
        self.max_epochs = max_epochs
        self.warmup_start_lr = warmup_start_lr
        self.max_lr = max_lr
        super().__init__(optimizer, last_epoch)

    def get_lr(self):
        if self.last_epoch < self.warmup_epochs:
            return [(self.max_lr - self.warmup_start_lr) * self.last_epoch / self.warmup_epochs + self.warmup_start_lr
                    for _ in self.optimizer.param_groups]
        else:
            return [self.max_lr * (1 + math.cos(
                math.pi * (self.last_epoch - self.warmup_epochs) / (self.max_epochs - self.warmup_epochs))) / 2 for _ in
                    self.optimizer.param_groups]


def get_args():
    parser = argparse.ArgumentParser(description="Train Models")

    parser.add_argument('--save_root', type=str,default=' ')
    parser.add_argument('--save_log', type=str,default='log/')
    parser.add_argument('--save_name', type=str, default=' ')
    parser.add_argument('--data_root', type=str, default=' ')
    parser.add_argument('--train_file', type=str, default=' .xlsx')
    parser.add_argument('--val_file', type=str, default=' .xlsx')
    parser.add_argument('--test_file', type=str, default=' .xlsx')

    # DenseNet
    # parser.add_argument('--data_file', type=str, default=' .xlsx')
    # parser.add_argument('--train_list',type=str, default=' .xlsx')
    # parser.add_argument('--val_list', type=str, default=' .xlsx')
    # parser.add_argument('--test_list', type=str, default='.xlsx')
    # parser.add_argument('--pkl_dir',type=str,default=' ')

    # 2D Med
    # parser.add_argument('--data_file', type=str,default=' .xlsx')
    # parser.add_argument('--image_file', type=str,default=' .pkl')  # image
    # parser.add_argument('--train_list', type=str,default=' .xlsx')
    # parser.add_argument('--val_list', type=str,default=' .xlsx')
    # parser.add_argument('--test_list', type=str,default=' .xlsx')

    # 3D Med
    # parser.add_argument('--data_file', type=str,default=' .xlsx')
    # parser.add_argument('--train_list', type=str,default=' .xlsx')
    # parser.add_argument('--val_list', type=str,default=' .xlsx')
    # parser.add_argument('--test_list', type=str,default=' .xlsx')
    # parser.add_argument('--pkl_dir', type=str,default=' .xlsx')

    # model
    parser.add_argument("--image_size", type=int, default=256)
    parser.add_argument("--bert_model", type=str, default='hfl/chinese-roberta-wwm-ext', choices=["bert-base-uncased",
            "bert-large-uncased", 'bert-base-chinese','hfl/chinese-roberta-wwm-ext','hfl/minirbt-h256','/data/gaoxin/text-task/bert-base-chinese/'])
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--hidden", nargs="*", type=int, default=[])
    parser.add_argument("--hidden_sz", type=int, default=768)
    parser.add_argument("--img_embed_pool_type", type=str, default="avg", choices=["max", "avg"])
    # parser.add_argument("--img_hidden_sz", type=int, default=1664) # DenseNet
    parser.add_argument("--img_hidden_sz", type=int, default=512) # Med 2D
    parser.add_argument("--include_bn", type=int, default=False)

    # hyper parameter
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--lr_factor", type=float, default=0.1)
    parser.add_argument("--lr_patience", type=int, default=5)
    parser.add_argument("--max_seq_len", type=int, default=256)
    parser.add_argument("--model", type=str, default="img",choices=["bert",  "concat_bert", "mmbt", "img"])
    parser.add_argument("--n_workers", type=int, default=12)
    parser.add_argument("--num_image_embeds", type=int, default=1)
    parser.add_argument("--seed", type=int, default=47)
    parser.add_argument("--kind", type=str, default="t1")
    parser.add_argument("--pretrained", type=bool, default=True)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--n_classes", type=int, default=2)
    parser.add_argument("--video_size", type=int, default=256)
    # parser.add_argument("--inp", type=int, default=24) # Densenet
    parser.add_argument("--inp", type=int, default=5) # 2D Med
    parser.add_argument("--cls", type=int, default=101)
    parser.add_argument("--sep", type=int, default=102)
    parser.add_argument("--weight_decay", type=float, default=1e-2)
    parser.add_argument('--save_folder',type=str,default='model')

    # parser.add_argument('--save_log_path',type=str,default=' ')
    # parser.add_argument('--save_model_path',type=str,default=' ')
    # parser.add_argument('--save_checkpoint_path',type=str,default=' ')
    # parser.add_argument('--save_figure_path',type=str,default=' ')
    # parser.add_argument('--save_out_data_path',type=str,default=' ')
    return parser


def train():
    parser = get_args()
    args, remaining_args = parser.parse_known_args()
    for arg, value in vars(args).items():
        print(f'{arg} = {value}')
    print('device:', device)
    print('cuda available ?:', torch.cuda.is_available())

    log_file = args.save_root + args.save_log + args.save_name + '.log'
    sys.stdout = Logger(filename=log_file)

    metrics = {}
    weight = torch.tensor([1.00,1.00]).to(device)
    loss_fc = nn.CrossEntropyLoss()

    # DenseNet
    train_list = pd.read_excel(args.data_root + args.train_file).astype('str')
    train_list_name = train_list['name'].values
    train_list_label = train_list['label'].values
    val_list = pd.read_excel(args.val_list).astype('str')
    val_list_name = val_list['name'].values
    val_list_label = val_list['label'].values
    test_list = pd.read_excel(args.test_list).astype('str')
    test_list_name = test_list['name'].values
    test_list_label = test_list['label'].values
    train_data = [[x,y] for x,y in zip(train_list_name,train_list_label)]
    val_data = [[x,y] for x,y in zip(val_list_name,val_list_label)]
    test_data = [[x, y] for x, y in zip(test_list_name, test_list_label)]

    # 2D Med
    # img_pkl = args.image_file
    # with open(img_pkl, 'rb') as file:
    #     img_data = pickle.load(file)
    # train_list = pd.read_excel(args.train_list).astype('str')
    # train_list_name = train_list['name'].values
    # val_list = pd.read_excel(args.val_list).astype('str')
    # val_list_name = val_list['name'].values
    # test_list = pd.read_excel(args.test_list).astype('str')
    # test_list_name = test_list['name'].values
    # train_data = []
    # val_data = []
    # test_data = []
    # for i in range(len(img_data)):
    #     sample = img_data[i]
    #     name = sample[0]
    #     label = sample[1]
    #     image = sample[2]
    #     if name in train_list_name:
    #         train_data.append([image, label])
    #     if name in val_list_name:
    #         val_data.append([image, label])
    #     if name in test_list_name:
    #         test_data.append([image, label])

    random.seed(args.seed)
    random.shuffle(train_data)
    random.shuffle(val_data)
    random.shuffle(test_data)

    train_data = MMDataset(train_data, args)
    train_data = DataLoader(train_data, shuffle=True, batch_size=args.batch_size, drop_last=True,
                            collate_fn=lambda x: call_fc(x, args, device))
    val_data = MMDataset(val_data, args)
    val_data = DataLoader(val_data, shuffle=True, batch_size=args.batch_size, drop_last=True,
                            collate_fn=lambda x: call_fc(x, args, device))
    test_data = MMDataset(test_data, args)
    test_data = DataLoader(test_data, shuffle=False, batch_size=args.batch_size, drop_last=False,
                           collate_fn=lambda x: call_fc(x, args, device))

    for k in range(5):

        model = model_dict[args.model]
        model = model(args)
        model.to(device)
        model.train()
        optimizer = optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_dacay)

        k+=1
        loss_old = 100
        Loss_list = []
        Accuracy_list = []
        Loss_list_val = []
        Accuracy_list_val = []
        epoch_loss = 0
        model_save_path_loss = 0
        for epoch in range(1, args.epochs + 1):
            pbar = tqdm(train_data, ncols=150)
            loss_all = 0
            acc_all = 0
            loss_time = 0
            acc_time = 0
            for step, (x, y) in enumerate(pbar):
                out = model(x)
                loss = loss_fc(out, y)
                loss.backward()
                optimizer.step()
                optimizer.zero_grad()
                loss_all+=loss.item()
                loss_time = loss_all / (step + 1)
                acc = torch.mean((y == torch.argmax(out, dim=-1)).float())
                acc_all += acc
                acc_time = acc_all / (step + 1)
                s = ("train => epoch:{} - step:{} - loss:{:.4f} - loss_time:{:.4f} - acc:{:.4f} - acc_time:{:.4f}".format(
                    epoch, step, loss, loss_time, acc, acc_time))
                pbar.set_description(s)
            Loss_list.append(loss_time)
            Accuracy_list.append(acc_time)

            preds = []
            tgts = []
            model.eval()
            pbar = tqdm(val_data, ncols=150)
            loss_all = 0
            acc_all = 0
            loss_time_val = 0
            acc_time_val = 0
            for step, (x, y) in enumerate(pbar):
                out = model(x)
                loss = loss_fc(out, y)
                loss_all += loss.item()
                loss_time_val = loss_all / (step + 1)
                acc = torch.mean((y == torch.argmax(out, dim=-1)).float())
                acc_all += acc
                acc_time_val = acc_all / (step + 1)
                s = ("val => epoch:{} - step:{} - loss:{:.4f} - loss_time:{:.4f} - acc:{:.4f} - acc_time:{:.4f}".format(
                    epoch, step, loss, loss_time_val, acc, acc_time_val))
                pbar.set_description(s)
                pred = torch.argmax(out, dim=-1)
                preds.append(pred.cpu().detach().numpy())
                tgt = y.cpu().detach().numpy()
                tgts.append(tgt)
            Loss_list_val.append(loss_time_val)
            Accuracy_list_val.append(acc_time_val)

            if loss_time_val < loss_old:
                loss_old = loss_time_val

                model_save_path = args.save_model_path + args.save_folder
                model_save_path_loss = model_save_path + '/' + args.save_name + '-f' + str(k) + '_best_loss.pkl'
                torch.save(model.state_dict(),model_save_path_loss)

                checkpoints = {'epoch:': epoch + 1, 'state_dict:': model.state_dict(),
                               'optimizer:': optimizer.state_dict()}
                checkpoints_save_path = args.save_checkpoint_path
                torch.save(checkpoints, checkpoints_save_path + args.save_name + '-f' + str(k) + '_checkpoints.pth')

                if epoch_loss < epoch:
                    epoch_loss = epoch
        print('loss_model_epoch: ', epoch_loss)

        Accuracy_list = torch.tensor(Accuracy_list, device='cpu')
        Loss_list = torch.tensor(Loss_list, device='cpu')
        Accuracy_list_val = torch.tensor(Accuracy_list_val, device='cpu')
        Loss_list_val = torch.tensor(Loss_list_val, device='cpu')

        plt.figure(figsize=(12, 4))
        plt.subplot(1, 2, 1)
        plt.plot(Loss_list, '-x', label='Train')
        plt.plot(Loss_list_val, '-o', label='Val')
        plt.xlabel("epoch")
        plt.ylabel("loss")
        plt.legend()
        plt.title("Loss vs. No. of epochs")

        plt.subplot(1, 2, 2)
        plt.plot(Accuracy_list, '-x', label='Train')
        plt.plot(Accuracy_list_val, '-o', label='Val')
        plt.xlabel("epoch")
        plt.ylabel("accuracy")
        plt.legend()
        plt.title("Accuracy vs. No. of epochs")

        figure_root = args.save_figure_path
        loss_acc_xlsx_root = args.save_figure_path
        plt.savefig(figure_root + args.save_name + '-f' + str(k) + '_train_val_loss_acc_curves.png', dpi=300, bbox_inches='tight')
        data = {'train_loss': Loss_list, 'val_loss': Loss_list_val, 'train_acc': Accuracy_list, 'val_acc': Accuracy_list_val}
        df = pd.DataFrame(data)
        df.to_excel(loss_acc_xlsx_root + args.save_name + '-f' + str(k) + '_train_val_loss_acc_data.xlsx', index=True, engine='openpyxl')

        model.load_state_dict(torch.load(model_save_path_loss))
        preds = []
        tgts = []
        outs = []
        model.eval()
        pbar = tqdm(test_data, ncols=150)
        loss_all = 0
        acc_all = 0
        with torch.no_grad():
            for step, (x, y) in enumerate(pbar):
                out = model(x)
                outs.append(out.cpu().detach().numpy())
                loss = loss_fc(out, y)
                loss_all += loss.item()
                loss_time = loss_all / (step + 1)
                acc = torch.mean((y == torch.argmax(out, dim=-1)).float())
                acc_all += acc
                acc_time = acc_all / (step + 1)
                s = ("test => step:{} - loss:{:.4f} - loss_time:{:.4f} - acc:{:.4f} - acc_time:{:.4f}".format(
                    step, loss, loss_time, acc, acc_time))
                pbar.set_description(s)
                pred = torch.argmax(out, dim=-1)
                preds.append(pred.cpu().detach().numpy())
                tgt = y.cpu().detach().numpy()
                tgts.append(tgt)
        tgts = np.concatenate(tgts, axis=0)
        preds = np.concatenate(preds, axis=0)
        outs = np.concatenate(outs, axis=0)
        test_out = {'GT': tgts, 'Pre': preds, 'Out': outs}
        out_pkl_root = args.save_out_data_path
        pkl = out_pkl_root + args.save_name + '-f' + str(k) + '_test_out_data.pth'
        with open(pkl, 'wb') as f:
            pickle.dump(test_out, f)
            f.close()

        np.set_printoptions(precision=6, suppress=False)
        metrics["macro_f1"] = f1_score(tgts, preds, average="macro")
        metrics["micro_f1"] = f1_score(tgts, preds, average="micro")
        metrics['weighted_f1'] = f1_score(tgts, preds, average='weighted')
        metrics["accuracy"] = accuracy_score(tgts, preds)
        cls_report = classification_report(tgts, preds, digits=6)
        confusion_m = confusion_matrix(tgts, preds)
        print('best loss model test result : \n')
        print(metrics)
        print('classification_report:\n', cls_report)
        print('confusion_matrix:\n', confusion_m)

        tgts = np.array(tgts)
        preds = outs[:, 1]
        roc_auc = roc_auc_score(tgts, preds)
        print('roc_auc:', roc_auc)

if __name__ == '__main__':
    train()


