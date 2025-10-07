import os
os.environ["CUDA_VISIBLE_DEVICES"] = "0"
import argparse
import numpy as np
import sys
from sklearn.metrics import f1_score, accuracy_score, classification_report, confusion_matrix, roc_auc_score, RocCurveDisplay
from tqdm import tqdm
import torch
import random
import pandas as pd
from torch.utils.data import DataLoader
from transformers import BertTokenizer, AdamW, get_linear_schedule_with_warmup, AutoTokenizer, RobertaTokenizer
from data import MMDataset, call_fc
from model import BertClf
torch.autograd.set_detect_anomaly(True)
CUDA_LAUNCH_BLOCKING=1
device = "cuda" if torch.cuda.is_available() else "cpu"
import pickle


model_dict = {
    "bert": BertClf,
    # "img": ImgCls
}


def get_args():
    parser = argparse.ArgumentParser(description="Train Models")
    parser.add_argument('--data_file', type=str,default='')
    parser.add_argument("--bert_model", type=str, default="hfl/chinese-roberta-wwm-ext",
                        choices=["bert-base-uncased","/data/gaoxin/text-task/roberta-base","bert-large-uncased",
                                 'bert-base-chinese','hfl/chinese-roberta-wwm-ext','hfl/minirbt-h256',
                                 '/data/gaoxin/text-task/bert-base-chinese/',
                                 '/data/gaoxin/text-task/hfl-chinese-roberta-wwm-ext'])
    parser.add_argument("--hidden_sz", type=int, default=768)
    parser.add_argument("--hidden_sz_out", type=int, default=256)
    parser.add_argument("--temperature", type=int, default=16)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--head", type=int, default=8)
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--max_seq_len", type=int, default=256)
    parser.add_argument("--model", type=str, default="bert",choices=["bert", "img"])
    parser.add_argument("--n_classes", type=int, default=2)
    parser.add_argument("--repeat_time", type=int, default=5)
    parser.add_argument('--save_root', type=str, default='')
    parser.add_argument('--save_model_folder', type=str, default='model')
    parser.add_argument('--save_data_folder', type=str, default='data')
    parser.add_argument('--save_name', type=str, default='')
    return parser


def train():
    parser = get_args()
    args, remaining_args = parser.parse_known_args()
    print('device:', device)
    print('cuda available ?:', torch.cuda.is_available())

    tokenizer = BertTokenizer.from_pretrained(args.bert_model)
    metrics = {}
    data = pd.read_excel(args.data_file,sheet_name='').astype('str')
    text_data = data['text'].values
    label_data = data['label'].values
    test_data = []

    for i in range(text_data.shape[0]):
        txt = text_data[i]
        label = label_data[i]
        sample = [txt, label]
        test_data.append(sample)

    test_data = MMDataset(test_data, args)
    test_data = DataLoader(test_data, shuffle=False, batch_size=args.batch_size, drop_last=False,
                           collate_fn=lambda x: call_fc(x, tokenizer, args, device))

    model = model_dict[args.model]
    model = model(args)
    model.to(device)

    for k in range(args.repeat_time):
        k += 1
        model_path = args.save_root + args.save_model_folder + '/' + args.save_name + '-f' + str(k) + '_best_loss.pkl' # task3
        model2_dict = model.state_dict()
        pretext_model = torch.load(model_path)
        state_dict_new = {k: v for k, v in pretext_model.items() if k in model2_dict.keys()}
        model2_dict.update(state_dict_new)
        try:
            model.load_state_dict(model2_dict)
        except RuntimeError as e:
            print('Ignoring "' + str(e) + '"')

        preds = []
        tgts = []
        outs = []
        model.eval()
        pbar = tqdm(test_data, ncols=150)
        with torch.no_grad():
            for step, (x, y) in enumerate(pbar):
                out = model(**x)
                outs.append(out.cpu().detach().numpy())
                pred = torch.argmax(out, dim=-1)
                preds.append(pred.cpu().detach().numpy())
                tgt = y.cpu().detach().numpy()
                tgts.append(tgt)
        tgts = np.concatenate(tgts, axis=0)
        preds = np.concatenate(preds, axis=0)
        outs = np.concatenate(outs, axis=0)
        test_out = {'GT': tgts, 'Pre': preds, 'Out': outs}
        pkl = args.save_root + args.save_data_folder + '/' + args.save_name + '-fold_' + str(k) + '_test_out_data.pth'
        with open(pkl, 'wb') as f:
            pickle.dump(test_out, f)
            f.close()

        df = pd.DataFrame({'Tgts': tgts, 'Preds': preds})
        df.to_excel('', index=False)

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


