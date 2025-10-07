import torch.utils.data as data
import torch
import DeepRisk
from torch import utils
import config_train
# from Util import *
from LoadDataOuter import Outerdataset_final, Outerdataset
from torch.optim import AdamW
from tqdm import tqdm
import torchvision.models as models
import matplotlib
matplotlib.use('Agg')
import sys
import matplotlib.pyplot as plt
import random
import pickle
from sklearn.preprocessing import label_binarize
from sklearn.metrics import f1_score, accuracy_score, classification_report, confusion_matrix, roc_auc_score
import numpy as np
import torch.nn as nn
import pandas as pd


class Logger(object):
    def __init__(self,filename,add_flag=True,stream=sys.stdout):
        self.terminal=stream
        print("filename:",filename)
        self.filename=filename
        self.add_flag=add_flag

    def write(self,message):
        if self.add_flag:
            with open(self.filename,'a+') as log:
                self.terminal.write(message)
                log.write(message)
        else:
            with open(self.filename,'w') as log:
                self.terminal.write(message)
                log.write(message)
    def flush(self):
        pass


def build_name_mapping(pretrained_names, custom_names):
    name_mapping = {}
    for pre_name in pretrained_names:
        custom_name=pre_name
        if "layer" in pre_name:
            # Example: Convert 'layer1.0.conv1.weight' to 'block1.0.conv1.weight'
            custom_name = custom_name.replace("layer", "block")
        if "bn1" in pre_name:
            custom_name=custom_name.replace("bn1","bn0")
        if "bn2" in pre_name:
            custom_name=custom_name.replace("bn2","bn1")

        if custom_name in custom_names:
            name_mapping[pre_name] = custom_name
    return name_mapping


def initialize_pretrained_weights(custom_model, pretrained_model):
    pretrained_state_dict = pretrained_model.state_dict()
    custom_state_dict = custom_model.state_dict()
    name_mapping = build_name_mapping(pretrained_state_dict.keys(), custom_state_dict.keys())
    for pre_name, custom_name in name_mapping.items():
        if custom_state_dict[custom_name].shape == pretrained_state_dict[pre_name].shape:
            custom_state_dict[custom_name] = pretrained_state_dict[pre_name]
    custom_model.load_state_dict(custom_state_dict)
    return custom_model


def testDeepRisk(save_name, layer):
    metrics={}
    cuda = config_train.device
    device = torch.device(cuda)
    model = DeepRisk.Res34(layer_num=5 * layer, num_classes=config_train.num_classes)
    pth_path = config_train.save_root + config_train.save_model_folder + '/' + save_name + "_model.pth"
    weights = torch.load(pth_path, map_location='cpu')
    model.load_state_dict(weights)
    log_file = config_train.save_root + config_train.save_log_folder + '/' + save_name + '.log'
    sys.stdout = Logger(filename=log_file)
    model.to(device)

    test_path = config_train.data_root + config_train.test_file
    testset = Outerdataset_final(xlsx_path=test_path)
    testloader = utils.data.DataLoader(testset,
                                        batch_size=config_train.batch_size,
                                        shuffle=config_train.test_data_shuffle,
                                        num_workers=config_train.data_loader_workers,
                                       drop_last=config_train.drop_last)
    loss_func = nn.CrossEntropyLoss()

    model.eval()
    test_running_loss = 0.0
    test_correct_predictions = 0
    tgts=[]
    preds=[]
    outs=[]
    with torch.no_grad():
        for test_data in tqdm(testloader):
            img, label = test_data[0].to(device), test_data[1].to(device)
            try:
                out = model(img)
            except:
                print("Error when processing img")
                continue
            out = out.squeeze(dim=1)
            outs.append(out.cpu().detach().numpy())
            test_loss = loss_func(out, label)
            test_running_loss += test_loss.item()
            predictions = torch.argmax(out, dim=1)
            test_correct_predictions += torch.sum(predictions == label).item()
            tgts.append(label.cpu().detach().numpy())
            preds.append(predictions.cpu().detach().numpy())
    test_avg_loss = test_running_loss / len(testloader)
    test_accuracy = test_correct_predictions / len(testset)
    print(
        f" Test Loss: {test_avg_loss:.4f}, Test Accuracy: {test_accuracy:.4f}")
    tgts=np.concatenate(tgts,axis=0)
    preds=np.concatenate(preds,axis=0)
    outs=np.concatenate(outs,axis=0)
    test_out = {'GT': tgts, 'Pre': preds, 'Out': outs}
    pkl = config_train.save_root + config_train.save_data_folder + '/' + save_name  + '_test_out_data.pth'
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
    print('best loss model test result: ')
    print(metrics)
    print('classification_report:\n', cls_report)
    print('confusion_matrix:\n', confusion_m)

    tgts = np.array(tgts)
    preds = outs[:, 1]
    roc_auc = roc_auc_score(tgts, preds)
    print('roc_auc:', roc_auc)
    print('----------------------------------------- \n')


def trainDeepRisk(save_name, layer, usePretrained = config_train.usePretrained):
    log_file = config_train.save_root + config_train.save_log_folder + '/' + save_name + '.log'
    sys.stdout = Logger(filename=log_file)

    cuda = config_train.device
    device = torch.device(cuda)
    model = DeepRisk.Res34(layer_num=5 * layer, num_classes=config_train.num_classes)
    if usePretrained:
        pretrained_model = models.resnet34(pretrained=False)
        weights = torch.load(config_train.resnet34path, map_location='cpu')
        pretrained_model.load_state_dict(weights)
        model = initialize_pretrained_weights(model, pretrained_model)
    model.to(device)

    train_path = config_train.data_root + config_train.train_file
    trainset = Outerdataset_final(xlsx_path=train_path)
    val_path = config_train.data_root + config_train.val_file
    valset = Outerdataset_final(xlsx_path=val_path)
    trainloader = utils.data.DataLoader(trainset,
                                       batch_size=config_train.batch_size,
                                       shuffle=config_train.train_data_shuffle,
                                       num_workers=config_train.data_loader_workers,
                                        drop_last=config_train.drop_last)
    valloader= utils.data.DataLoader(valset,
                                       batch_size=config_train.batch_size,
                                       shuffle=config_train.val_data_shuffle,
                                       num_workers=config_train.data_loader_workers,
                                        drop_last=config_train.drop_last)

    loss_func = nn.CrossEntropyLoss(weight=config_train.loss_weight)
    optimizer = AdamW(model.parameters(), lr=config_train.lr, weight_decay=config_train.weight_decay)

    best_loss = 100
    losses = []
    accuracies = []
    val_losses = []
    val_accuracies = []

    for epoch in range(config_train.epochs):
        running_loss = 0.0
        correct_predictions = 0
        model.train()
        for data in tqdm(trainloader):
            img, label = data[0].to(device), data[1].to(device)
            try:
                out = model(img)
            except:
                print("Error in img Porcessing ,skip.")
                continue
            out = out.squeeze(dim=1)
            loss=loss_func(out, label)
            running_loss += loss.item()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            predictions = torch.argmax(out, dim=1)
            correct_predictions += torch.sum(predictions == label).item()
        avg_loss = running_loss / len(trainloader)
        accuracy = correct_predictions / len(trainset)
        losses.append(avg_loss)
        accuracies.append(accuracy)

        model.eval()
        val_running_loss = 0.0
        val_correct_predictions = 0
        with torch.no_grad():
            for val_data in tqdm(valloader):
                img, label = val_data[0].to(device), val_data[1].to(device)
                try:
                    out = model(img)
                except:
                    continue
                out = out.squeeze(dim=1)
                val_loss = loss_func(out, label)
                val_running_loss += val_loss.item()
                predictions = torch.argmax(out, dim=1)
                val_correct_predictions += torch.sum(predictions == label).item()
        val_avg_loss = val_running_loss / len(valloader)
        val_accuracy = val_correct_predictions / len(valset)
        val_losses.append(val_avg_loss)
        val_accuracies.append(val_accuracy)

        checkpoints = {'epoch:': epoch + 1, 'state_dict:': model.state_dict(), 'optimizer:': optimizer.state_dict()}
        torch.save(checkpoints,
                   config_train.save_root + config_train.save_checkpoint_folder + '/' + save_name + '_epoch_' + str(epoch) + '_checkpoints.pth')
        if val_avg_loss < best_loss:
            best_loss = val_avg_loss
            torch.save(model.state_dict(), config_train.save_root + config_train.save_model_folder + '/' + save_name + "_model.pth")
            print("Best model saved with validation loss: {:.4f}".format(val_avg_loss))
        print(f"Epoch {epoch + 1}/{config_train.epochs} - Train Loss: {avg_loss:.4f}, Train Accuracy: {accuracy:.4f}, Val Loss: {val_avg_loss:.4f}, Val Accuracy: {val_accuracy:.4f}")

    plt.figure(figsize=(12, 4))
    plt.subplot(1, 2, 1)
    plt.plot(losses, '-x', label='Train')
    plt.plot(val_losses, '-o', label='Val')
    plt.xlabel("epoch")
    plt.ylabel("loss")
    plt.legend()
    plt.title("Loss vs. No. of epochs")

    plt.subplot(1, 2, 2)
    plt.plot(accuracies, '-x', label='Train')
    plt.plot(val_accuracies, '-o', label='Val')
    plt.xlabel("epoch")
    plt.ylabel("accuracy")
    plt.legend()
    plt.title("Accuracy vs. No. of epochs")

    plt.savefig(config_train.save_root + config_train.save_figure_folder + '/' + save_name + '_train_val_loss_acc_curves.png', dpi=300, bbox_inches='tight')
    data = {'train_loss':losses, 'val_loss':val_losses, 'train_acc':accuracies, 'val_acc':val_accuracies}
    df = pd.DataFrame(data)
    df.to_excel(config_train.save_root + config_train.save_data_folder + '/' + save_name + '_train_val_loss_acc_data.xlsx', index=True, engine='openpyxl')


if __name__ == '__main__':

    for i in range(config_train.exp_num):
        exp_num = i + 1
        save_name = config_train.save_name + '_fold_' + str(exp_num)
        trainDeepRisk(save_name, layer=8, usePretrained=config_train.usePretrained)
        testDeepRisk(save_name, layer=8)
