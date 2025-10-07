import numpy as np
import os
import SimpleITK as sitk
import tqdm
import torchio as tio


def get_listdir(path):
    tmp_list = []
    for file in os.listdir(path):
        if os.path.splitext(file)[1] == '.gz':
            file_path = os.path.join(path, file)
            tmp_list.append(file_path)
    return tmp_list


def padding(img_path):
    sitk_img = sitk.ReadImage(img_path)
    img_arr = sitk.GetArrayFromImage(sitk_img)
    shape = img_arr.shape
    remainder = [index % 4 for index in shape]
    if remainder[1] != 0 or remainder[2] != 0:
        img_arr = np.expand_dims(img_arr, axis=0)
        pad_transform = tio.transforms.CropOrPad(
            (shape[0], shape[1] + remainder[1], shape[2] + remainder[2]), padding_mode='edge')
        new_arr = pad_transform(img_arr)
        new_arr = np.squeeze(new_arr, 0)
        new_img = sitk.GetImageFromArray(new_arr)
        new_img.SetDirection(sitk_img.GetDirection())
        new_img.SetOrigin(sitk_img.GetOrigin())
        new_img.SetSpacing(sitk_img.GetSpacing())
        sitk.WriteImage(new_img, img_path)


if __name__ == '__main__':
    img_path = r'../mydata/train'
    name_list = os.listdir(img_path)
    name_list.sort()
    for name in tqdm.tqdm(name_list):
        img_list = get_listdir(os.path.join(img_path, name))
        for i in img_list:
            padding(i)
