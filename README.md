# Simple Words over Rich Imaging: Accurate Brain Disease Classification via Language Model Analysis of Radiological Reports
This repository provides the code for "Simple Words over Rich Imaging: Accurate Brain Disease Classification via Language Model Analysis of Radiological Reports".  
Our preprint version can be download in https://www.medrxiv.org/content/10.1101/2024.11.13.24317214v1.full#page. 

## Set up the Environment
To run this model, make sure you have all of the packages listed below installed in your environment.
- Pytorch 1.13.1 + torchvision 0.14.1
- huggingface
- opencv-python
- scipy
- numpy
- pandas
- sklearn
- pickle
- transformers
- SimpleITK
- tqdm

## Model Usage
We provide the code for both our SWoRI model that processes the radiological reports with language models and six competing models that process the brain imaging with image-based models.

The referenced models can be found in our full paper.  

The use of LLMs is referenced from the LLaMA Factory: `git@github.com:hiyouga/LLaMA-Factory.git`.

### Data preprocess
We have provided the data preprocessing methods for all the comparison image-based models mentioned in the paper for reference. 

You can use `pGAN.py` in `pGAN folder` to train your brain segmentation model. All other operations related to segmentation are within the `pGAN folder`. 

We employed a total of four types of image preprocessing methods. They were shown in `image_preprocess.py`, `image_preprocess2.py`, `image_preprocess4.py`, and `Deeprisk/image_preprocess_deeprisk.py`. 

The preprocessing of the radiological reports is in `data/dataset1.py`. 

### Model training and testing 
You can use the `train-text.py` and `test-text.py` to train and test your language model.   

You can use the `Train-image.py` and `Test-image.py` to train and test your image-based models.   

The image-based models are in `model/img1`, `model/img2`, `model/img3`, `model/img4`, `model/img5`. The related data processing are in `data/dataset5.py`, `data/dataset6.py`, `data/dataset7.py`, `data/dataset8.py`, `data/dataset9.py`.   

The report-based model is in `model/txt1`, the related data preprocessing is in `data/dataset1.py`. 

### Pretrained weights
You can download the pretrained weights in `GitHub Release`. 






























