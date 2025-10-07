import tqdm
from nipype.interfaces import fsl as fsl
import os


def get_listdir(path):
    tmp_list = []
    for file in os.listdir(path):
        for model in os.listdir(os.path.join(path, file)):
            if os.path.splitext(model)[1] == '.gz':
                file_path = os.path.join(path, file, model)
                tmp_list.append(file_path)
    return tmp_list


def MNI_reorient(structural_nifti_file, out_file):
    """This function swaps the dimensions of the file by doing 90, 180, 0r 270 degree
    rotations. The final product is in the RAS+ orientation (Right, Anterior, and Superior parts of the brain
    are the positive values).

    - in order to swap the dimensions, fsl.Reorient2Std calls fsl.SwapDimensions. In other words,
    it is a specified version of Reorient2Std. For more info on Reorient2Std, look at RPI_reorient.py


    input
    ------
    structural_nifti_file: nifti/nifti.gz file
    The original T1 weighted anatomical file

    output
    ------
    out_file: nifti.gz file
    an MNI reoriented image in the RAS+ orientation

    """

    MNI = fsl.Reorient2Std()
    MNI.inputs.in_file = structural_nifti_file
    MNI.inputs.out_file = out_file
    MNI_results = MNI.run()
    return MNI_results


if __name__ == '__main__':
    base_path = r' '
    nii_list = get_listdir(base_path)
    nii_list.sort()
    for i in tqdm.tqdm(nii_list):
        try:
            MNI_reorient(i, i)
        except Exception as e:
            print(e)
            print('reorient file fail\r\n')
