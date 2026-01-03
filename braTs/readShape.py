import os
import shutil
import pydicom
import nibabel as nib
import numpy as np
import SimpleITK as sitk
from PIL import Image

# DATAPATH = 'E:\LL\Dataset\BraTS2020\BraTS2020_TrainingData\MICCAI_BraTS2020_TrainingData'  # Path to the dataset folder
# DATAPATH = 'E:\LL\Dataset\BraTS2021\BraTS2021_Training_Data'  # Path to the dataset folder
DATAPATH = r'E:\LL\Dataset\BraTS-Africa\BraTS-Africa\95_Glioma'  # Path to the dataset folder
# Loop through all subjects in the dataset
for sid in os.listdir(DATAPATH):
    srcFolderName = os.path.join(DATAPATH,sid)
    # srcImgFileName = os.path.join(srcFolderName, sid + "_t1ce.nii")
    # id = int(sid.split("_")[-1])
    srcImgFileName = os.path.join(srcFolderName, sid + "-t2f.nii.gz")

    id = int(sid.split("-")[2])
    img = sitk.ReadImage(srcImgFileName)
    img = sitk.GetArrayFromImage(img)
    print("img.shape:", img.shape)