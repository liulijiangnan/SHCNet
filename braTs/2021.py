import os
import shutil
import pydicom
import nibabel as nib
import numpy as np
import SimpleITK as sitk
from PIL import Image
# Feed path to the downloaded data here
DATAPATH = 'E:\LL\Dataset\BraTS2021\BraTS2021_Training_Data'  # Path to the dataset folder
# DATAPATH = 'F:\WHT\CDFSS4MICDataSet\BraTS_Africa\\95_Glioma'  # Path to the dataset folder
OUTPATH = 'E:\LL\CDFSSDataSet\Target domains\\2021_BraTS'  # Path to the output folder

# Check if output directory exists, if not, create it
# t2spir_output_path = os.path.join(OUTPATH, 'niis')
# os.makedirs(t2spir_output_path, exist_ok=True)

# Loop through all subjects in the dataset
for sid in os.listdir(DATAPATH):
    srcFolderName = os.path.join(DATAPATH,sid)
    srcImgFileName = os.path.join(srcFolderName, sid + "_t1ce.nii.gz")
    srcSegFileName = os.path.join(srcFolderName, sid + "_seg.nii.gz")

    id = int(sid.split("_")[-1])

    # print("srcImgFileName:", srcImgFileName)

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
        if not 65<i<75:
            continue

        mask_singal = mask[i]
        img_singal = img[i]
        # print(np.unique(img_singal))
        unique_element = np.unique(mask_singal)
        thesold1 = 800 * 255
        thesold2 = 1200 * 255
        thesold3 = 1600 * 255
        # print("aaaaaaaa")
        # print("unique_element:", unique_element)
        if 4 in unique_element:
            mask_save = (mask_singal==4).astype(np.uint8) * 255

            foreground_pixel_count = np.sum(mask_save)

            if foreground_pixel_count >= thesold1:

                print(foreground_pixel_count)
                mask_image = Image.fromarray(mask_save)
                save_name = "" + str(id) + "_" + str(i) + ".jpg"
                save_dir = os.path.join(OUTPATH, 'ET', save_name)
                mask_image.save(save_dir)


                norm_array = (img_singal - img_singal.min()) / (img_singal.max() - img_singal.min())
                uint8_array = (norm_array * 255).astype(np.uint8)
                img_np = Image.fromarray(uint8_array)

                save_name = "" + str(id) + "_" + str(i) + ".png"
                save_dir = os.path.join(OUTPATH, 'ET', save_name)
                img_np.save(save_dir)
            # print("ET")
        if 1 in unique_element and 4 in unique_element:
            mask_save = ((mask_singal == 4) | (mask_singal == 1)).astype(np.uint8) * 255
            foreground_pixel_count = np.sum(mask_save)
            if foreground_pixel_count >=thesold2:
                mask_image = Image.fromarray(mask_save)
                save_name = "" + str(id) + "_" + str(i) + ".jpg"
                save_dir = os.path.join(OUTPATH, 'TC', save_name)
                mask_image.save(save_dir)

                norm_array = (img_singal - img_singal.min()) / (img_singal.max() - img_singal.min())
                uint8_array = (norm_array * 255).astype(np.uint8)
                img_np = Image.fromarray(uint8_array)

                save_name = "" + str(id) + "_" + str(i) + ".png"
                save_dir = os.path.join(OUTPATH, 'TC', save_name)
                img_np.save(save_dir)
            # print("TC")
        if 1 in unique_element and 4 in unique_element and 2 in unique_element:
            mask_save = ((mask_singal == 4) | (mask_singal == 1)| (mask_singal == 2)).astype(np.uint8) * 255
            foreground_pixel_count = np.sum(mask_save)
            if foreground_pixel_count >= thesold3:
                mask_image = Image.fromarray(mask_save)
                save_name = "" + str(id) + "_" + str(i) + ".jpg"
                save_dir = os.path.join(OUTPATH, 'WT', save_name)
                mask_image.save(save_dir)

                norm_array = (img_singal - img_singal.min()) / (img_singal.max() - img_singal.min())
                uint8_array = (norm_array * 255).astype(np.uint8)
                img_np = Image.fromarray(uint8_array)

                save_name = "" + str(id) + "_" + str(i) + ".png"
                save_dir = os.path.join(OUTPATH, 'WT', save_name)
                img_np.save(save_dir)
            # print("WT")
        # print("i:",i," unique=",np.unique(mask_singal))
        # print(i)
    # break
