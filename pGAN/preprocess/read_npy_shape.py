import os
import numpy as np
import tqdm


def get_listdir(path):
    tmp_list = []
    for file in os.listdir(path):
        for model in os.listdir(os.path.join(path, file)):
            file_path = os.listdir(os.path.join(path, file, model))[0]
            tmp_list.append(os.path.join(path, file, model, file_path))
    return tmp_list


if __name__ == '__main__':
    img_path = r' '
    nii_list = get_listdir(img_path)
    nii_list.sort()
    temp = []
    for n in tqdm.tqdm(nii_list):
        img = np.load(n)
        shape = img.shape
        remainder = [index % 4 for index in shape]
        if remainder[0] != 0 or remainder[1] != 0:
            temp.append(n)
    unique_temp = np.unique(temp)
    print(unique_temp)



