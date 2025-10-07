import SimpleITK as sitk
import os
import numpy as np
from tqdm import trange
from options.test_options import TestOptions


def get_npy_listdir(path):
    tmp_list = []
    for file in os.listdir(path):
        if os.path.splitext(file)[1] == '.npy':
            file_path = os.path.join(path, file)
            tmp_list.append(file_path)
    return tmp_list


if __name__ == '__main__':
    opt = TestOptions().parse()
    nii_path = os.path.join(opt.dataroot, 'out_Flair', 'pGAN_Flair')
    patients_name_list = os.listdir(nii_path)
    patients_name_list.sort()
    save_path = os.path.join(opt.results_dir, 'out_flair_nii')
    nii_path_adc = os.path.join(opt.dataroot, 'test_nii')
    patients_name_list_adc = os.listdir(nii_path_adc)
    patients_path_list_adc = [os.path.join(nii_path_adc, i, opt.model_xs[0] + '.nii.gz') for i in patients_name_list_adc]
    patients_path_list_adc.sort()

    for i in range(len(patients_name_list_adc)):
        sitk_img = sitk.ReadImage(patients_path_list_adc[i])
        img_arr = sitk.GetArrayFromImage(sitk_img)
        new_img = np.zeros_like(img_arr)
        img_list = [i for i in get_npy_listdir(
            os.path.join(' ',
                         patients_name_list[i]))]
        img_list.sort()
        for j in trange(len(img_list)):
            image = np.load(img_list[j])
            new_img[j, :, :] = image
        new_img = sitk.GetImageFromArray(new_img)
        new_img.SetDirection(sitk_img.GetDirection())
        new_img.SetSpacing(sitk_img.GetSpacing())
        new_img.SetOrigin(sitk_img.GetOrigin())
        sitk.WriteImage(new_img, os.path.join(save_path, patients_name_list[i] + '.nii.gz'))
