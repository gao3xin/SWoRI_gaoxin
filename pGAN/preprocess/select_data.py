import os

import pandas as pd
import shutil

train_list = ' '
train_list = pd.read_excel(train_list,sheet_name='test').astype('str')
train_list_name = train_list['name'].values
train_list_label = train_list['label'].values
image_root = ' '
save_path = ' '


for i in range(len(train_list_name)):
    name = train_list_name[i]
    path = image_root + name + '/origres/'
    t1_path = path + 't1.nii.gz'
    t1c_path = path + 't1ce.nii.gz'
    t2_path = path + 't2.nii.gz'
    adc_path = path + 'adc.nii.gz'
    new_path = save_path + '/' + name
    if not os.path.exists(new_path):
        os.makedirs(new_path)
    if os.path.exists(t1_path):
        shutil.copy(t1_path, new_path)
        shutil.copy(t1c_path, new_path)
        shutil.copy(t2_path, new_path)
        # shutil.copy(fl_path, new_path)
        shutil.copy(adc_path, new_path)
    else:
        print('error:', name)
        print('hi')




