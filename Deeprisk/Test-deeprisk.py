import numpy as np
import torch.utils.data as data
import DeepRisk
from torch import utils
import config_test
# from Util import *
from LoadDataOuter import Outerdataset_test
from tqdm import tqdm
import matplotlib
matplotlib.use('Agg')
import sys
import pickle
from sklearn.metrics import f1_score, accuracy_score, classification_report, confusion_matrix, roc_auc_score
import torch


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


def testDeepRisk_Outer(model_name):
    print(model_name)
    for attribute_name in dir(config_test):
        if not attribute_name.startswith('__'):
            print(f'{attribute_name}={getattr(config_test,attribute_name)}')
    metrics={}
    cuda = config_test.device
    device = torch.device(cuda)
    model = DeepRisk.Res34(layer_num=5 * 8, num_classes=2)
    model_path = config_test.out_root + config_test.out_model_folder + '/' + model_name + '.pth'
    weights = torch.load(model_path, map_location='cpu')
    model.load_state_dict(weights)
    model.to(device)

    testset = Outerdataset_test(config_test.data_path)
    testloader = utils.data.DataLoader(testset,
                                        batch_size=config_test.batch_size,
                                        shuffle=config_test.test_data_shuffle,
                                        num_workers=config_test.data_loader_workers,
                                       drop_last=config_test.drop_last)

    model.eval()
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
            predictions = torch.argmax(out, dim=1)
            test_correct_predictions += torch.sum(predictions == label).item()
            tgts.append(label.cpu().detach().numpy())
            preds.append(predictions.cpu().detach().numpy())
    tgts = np.concatenate(tgts, axis=0)
    preds = np.concatenate(preds, axis=0)
    outs = np.concatenate(outs, axis=0)

    test_out = {'GT': tgts, 'Pre': preds, 'Out': outs}
    pkl = config_test.out_root + config_test.out_data_folder + '/' + model_name + ' .pth'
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


if __name__ == '__main__':

    for i in range(config_test.repeat_time):
        model_name = config_test.save_name + '_' + str(i+1) + '_model'
        testDeepRisk_Outer(model_name)