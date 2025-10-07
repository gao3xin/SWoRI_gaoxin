import SimpleITK as sitk
import os
import numpy as np
import tqdm


def get_listdir(path):
    tmp_list = []
    for file in os.listdir(path):
        if os.path.splitext(file)[1] == '.gz':
            tmp_list.append(file)
    return tmp_list


def nii2npy_path(img, save_path):
    sitk_img = sitk.ReadImage(img)
    img_arr = sitk.GetArrayFromImage(sitk_img)
    model = os.path.split(img)[-1]
    _, fullflname = os.path.split(img)
    for i in range(img_arr.shape[0]):
        np.save(os.path.join(save_path, name, model[:-7], str(i).rjust(3, '0') + '.npy'), img_arr[i, :, :])


if __name__ == '__main__':
    img_path = r' '
    save_path = r' '
    os.makedirs(save_path, exist_ok=True)

    name_list = os.listdir(img_path)
    name_list.sort()
    for name in tqdm.tqdm(name_list):
        os.makedirs(os.path.join(save_path, name), exist_ok=True)
        img_list = get_listdir(os.path.join(img_path, name))
        for i in img_list:
            os.makedirs(os.path.join(save_path, name, i[:-7]), exist_ok=True)
            nii2npy_path(os.path.join(img_path, name, i), save_path)
