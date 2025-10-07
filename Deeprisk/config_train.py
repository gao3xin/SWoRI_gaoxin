import torch

resnet34path = "./resnet34-b627a593.pth"

batch_size=8
device="cuda:2"
usePretrained=True
data_loader_workers=24
lr=1e-6
epochs=20
save_name=""
exp_num = 5
num_classes = 2
data_root = ''
train_file = ''
val_file = ''
test_file = ''
pkl_file = ''

train_data_shuffle = True
val_data_shuffle = True
test_data_shuffle = False
drop_last = False
weight_decay = 1e-2
loss_weight = torch.tensor([1.00, 1.00]).to(device) # loss weight

save_root = ''
save_checkpoint_folder = 'checkpoints'
save_model_folder = 'model'
save_figure_folder = 'figure'
save_data_folder = 'data'
save_log_folder = 'log'
