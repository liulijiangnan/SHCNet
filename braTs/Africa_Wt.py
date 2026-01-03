import os
import shutil
import pydicom
import nibabel as nib
import numpy as np
import SimpleITK as sitk
from PIL import Image
# Feed path to the downloaded data here

DATAPATH = r'E:\LL\Dataset\BraTS-Africa\BraTS-Africa\95_Glioma'  # Path to the dataset folder
OUTPATH = 'E:\LL\CDFSSDataSet\Target domains\AfricaV2-Glioma'  # Path to the output folder

# DATAPATH = r'E:\LL\Dataset\BraTS-Africa\BraTS-Africa\51_OtherNeoplasms'  # Path to the dataset folder
# OUTPATH = 'E:\LL\CDFSSDataSet\Target domains\AfricaV2-OtherNeoplasms'  # Path to the output folder

for sid in os.listdir(DATAPATH):
    srcFolderName = os.path.join(DATAPATH,sid)
    srcImgFileName = os.path.join(srcFolderName,sid+ "-t2f.nii.gz")
    srcSegFileName = os.path.join(srcFolderName, sid + "-seg.nii.gz")

    id = int(sid.split("-")[2])

    img = sitk.ReadImage(srcImgFileName)
    mask = sitk.ReadImage(srcSegFileName)

    img = sitk.GetArrayFromImage(img)
    mask = sitk.GetArrayFromImage(mask)

    # 0 - background - 背景
    # 1 - NT
    # 2 - ED
    # 3 - ET

    # WT = 1+2+3
    # TC = 1+3
    # ET = 3

    # 开始处理 WT
    count = img.shape[0]
    for i in range(count):
        # if not 50<i<100:
        #     continue
        mask_singal = mask[i]
        img_singal = img[i]
        # print(np.unique(img_singal))
        unique_element = np.unique(mask_singal)
        # thesold1 = 400 * 255
        # thesold2 = 600 * 255
        # thesold3 = 800 * 255
        thesold3 = 100 * 255

        print("WT--start--")
        mask_save = ((mask_singal == 3) | (mask_singal == 1) | (mask_singal == 2)).astype(np.uint8) * 255
        foreground_pixel_count = np.sum(mask_save)
        if foreground_pixel_count >= thesold3:
            mask_image = Image.fromarray(mask_save)
            save_name = "" + str(id) + "_" + str(i) + ".jpg"
            save_dir = os.path.join(OUTPATH, '3', save_name)
            mask_image.save(save_dir)

            norm_array = (img_singal - img_singal.min()) / (img_singal.max() - img_singal.min())
            uint8_array = (norm_array * 255).astype(np.uint8)
            img_np = Image.fromarray(uint8_array)

            save_name = "" + str(id) + "_" + str(i) + ".png"
            save_dir = os.path.join(OUTPATH, '3', save_name)
            img_np.save(save_dir)
        print("WT-end--")

