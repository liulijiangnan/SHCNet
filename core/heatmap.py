import numpy as np
import cv2
from PIL import Image
import torch
def vis_heatmap(image, heatmaps, file_name):
    hm_h, hm_w = heatmaps.shape[1:]
    masked_image = np.zeros((hm_h * heatmaps.shape[0], hm_w, 3))

    for i in range(heatmaps.shape[0]):
        heatmap = heatmaps[i]
        heatmap = np.clip(heatmap * 255, 0, 255).astype(np.uint8)
        heatmap = np.squeeze(heatmap)

        heatmap_h = heatmap.shape[0]
        heatmap_w = heatmap.shape[1]

        resized_image = cv2.resize(image, (int(heatmap_h), int(heatmap_w)))
        colored_heatmap = cv2.applyColorMap(heatmap, cv2.COLORMAP_JET)
        masked_image[hm_h * i:hm_h * (i + 1), :] = colored_heatmap * 0.7 + resized_image * 0.3
    cv2.imwrite(file_name, masked_image)

def cal_mask_wh(p, mask):
    cy, cx = p
    mask_h, mask_w = mask.shape
    w = 0
    h = 0

    for i in [-1, 1]:
        shift_y = 0
        while (cy+shift_y > -mask_h) and (cy+shift_y < mask_h) and (mask[cy+shift_y, cx] > 128):
            w += 1
            shift_y += i

        shift_x = 0
        while (cx+shift_x > -mask_w) and (cx+shift_x < mask_w) and (mask[cy, cx+shift_x] > 128):
            h += 1
            shift_x += i

    return w, h
def gaussian_radius(det_size, min_overlap=0.7):
    height, width = det_size

    a1  = 1
    b1  = (height + width)
    c1  = width * height * (1 - min_overlap) / (1 + min_overlap)
    sq1 = np.sqrt(b1 ** 2 - 4 * a1 * c1)
    r1  = (b1 + sq1) / 2

    a2  = 4
    b2  = 2 * (height + width)
    c2  = (1 - min_overlap) * width * height
    sq2 = np.sqrt(b2 ** 2 - 4 * a2 * c2)
    r2  = (b2 + sq2) / 2

    a3  = 4 * min_overlap
    b3  = -2 * min_overlap * (height + width)
    c3  = (min_overlap - 1) * width * height
    sq3 = np.sqrt(b3 ** 2 - 4 * a3 * c3)
    r3  = (b3 + sq3) / 2
    return min(r1, r2, r3)

def _new_encode_target(target_mask, normalize_max=True):
    # 该代码片段的目的是通过计算一个高斯核并将其叠加到热图中，
    # 来增强目标检测中目标的位置信息。
    # 具体地，通过给目标中心点附近的区域分配较高的热度值，生成一个平滑的热图。


    # fake_ratio = [0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
    n_outputs = 1
    # hm_w = hm_h = 96
    hm_w = 96
    hm_h = 96
    patches = [[0, 0], [0, 1 / 2], [1 / 2, 0], [1 / 2, 1 / 2]]
    target_H, target_W = target_mask[..., 0].shape[:2]
    # 创建 [1,H,W] 的numpy矩阵
    heatmap = np.zeros((n_outputs, target_H, target_W), dtype=np.float32)
    cstency_hm = np.zeros((n_outputs, target_H, target_W), dtype=np.float32)
    max_val_all = target_mask[..., 0].max()

    # Draw heatmap for blending region 绘画混合区域的heatmap
    for fr in range(len(patches)):
        # target_mask_ = np.where(((target_mask[..., 0] > 255*fake_ratio[fr]) & (target_mask[..., 0] <= 255*fake_ratio[fr+1])), 1, 0)
        p_x1, p_y1 = int(target_W * patches[fr][0]), int(target_H * patches[fr][1])
        p_x2, p_y2 = int(target_W * (patches[fr][0] + 1 / 2)), int(target_H * (patches[fr][1] + 1 / 2))

        max_value = target_mask[p_y1:p_y2, p_x1:p_x2, 0].max()
        # max_value = max_value or 1
        max_value = max_value if max_value > 0 else 1
        # 找到 target_mask 在固定区域[p_y1:p_y2, p_x1:p_x2, 0]里面 找到和 max_value 一致的点
        target_mask_ = (target_mask[p_y1:p_y2, p_x1:p_x2, 0] == (max_value)).astype(np.uint8)
        points = np.where(target_mask_ == 1)

        if len(points[0]):
            # 相对位置 + 绝对起始点
            p = (points[0] + p_y1, points[1] + p_x1)

            for j, i in zip(p[0], p[1]):
                if True:
                    w_sbi, h_sbi = cal_mask_wh((j, i), target_mask[..., 0])
                    # 计算高斯核半径
                    radius = gaussian_radius((h_sbi, w_sbi))
                    # 设置高斯 radius 的点
                    sigma = radius / 3 + 1e-4

                # 生成高斯热图
                tmp = sigma * 3
                size = tmp * 2 + 1
                # 目标中心点(i,j)的左上角和右下角的坐标，决定高斯核覆盖的区域
                ul = [int(i - tmp), int(j - tmp)]
                br = [int(i + tmp + 1), int(j + tmp + 1)]
                x = np.arange(0, size, 1, np.float32)
                y = x[:, np.newaxis]

                # 计算高斯核
                # 使用公式计算高斯核 g
                # x 和 y 中每个点到中心点 (x0, y0) 的距离决定了该点在高斯核中的值。
                # 越靠近中心的点值越大，越远离中心的点值越小。
                x0 = y0 = size // 2
                g = np.exp(-((x - x0) ** 2 + (y - y0) ** 2) / (2 * (sigma ** 2)))

                # 计算高斯核在热图中的有效区域
                g_x = max(0, -ul[0]), min(br[0], hm_w) - ul[0]
                g_y = max(0, -ul[1]), min(br[1], hm_h) - ul[1]

                # 将生成的高斯核 叠加到 热图-heatmap
                img_x = max(0, ul[0]), min(br[0], hm_w)
                img_y = max(0, ul[1]), min(br[1], hm_h)

                heatmap[0][img_y[0]:img_y[1], img_x[0]:img_x[1]] = np.maximum(
                    g[g_y[0]:g_y[1], g_x[0]:g_x[1]],
                    heatmap[0][img_y[0]:img_y[1], img_x[0]:img_x[1]])

            # cstency_hm = consistency heatmap = 一致性热图
            # 可以通过代码上下文进行推测，通常这种热图用于检测预测与目标之间的一致性，
            if n_outputs > 1:
                # 多通道 / 多个输出层
                cstency_hm[fr][p_y1:p_y2, p_x1:p_x2] = 255 - np.absolute(
                    max_value - target_mask[p_y1:p_y2, p_x1:p_x2, 0])
            else:
                # 这行代码表示对 目标掩码区域target_mask 与 预测输出 之间的一致性进行计算。
                cstency_hm[0][p_y1:p_y2, p_x1:p_x2] = 255 - np.absolute(
                    max_val_all - target_mask[p_y1:p_y2, p_x1:p_x2, 0])

    return heatmap, cstency_hm


def generateHeatmap(x,type="support_origial"):

    # print(x.shape)

    # shape = (a,way,aug,3,h,w)
    if type == "support_aug":
        a, way, aug, c, h, w = x.shape
        xlist = []
        for i in range(way):
            for j in range(aug):
                temp = x[0, i, j, :, :, :]
                temp = torch.permute(temp, (1, 2, 0)).numpy()
                temp = cv2.resize(temp, (96, 96))
                _, cstency_hm_f = _new_encode_target(temp, normalize_max=True)
                xlist.append(torch.from_numpy(cstency_hm_f))
        xlist = torch.stack(xlist, dim=0)
        xlist = xlist.view((a, way, aug, 96, 96))
        return xlist

    # shape = (a,way,3,h,w)
    elif type == "support_origial":
        a, way, c, h, w = x.shape
        xlist = []
        for i in range(way):
            temp = x[0, i, :, :, :]
            temp = torch.permute(temp, (1, 2, 0)).numpy()
            temp = cv2.resize(temp, (96, 96))
            _, cstency_hm_f = _new_encode_target(temp, normalize_max=True)
            xlist.append(torch.from_numpy(cstency_hm_f))
        xlist = torch.stack(xlist, dim=0)
        xlist = xlist.view((a, way, 96, 96))
        return xlist

    # shape = (a,3,h,w)
    elif type=="query_origial":
        a, c, h, w = x.shape
        temp = x[0, :, :, :]
        temp = torch.permute(temp,(1,2,0)).numpy()
        temp = cv2.resize(temp, (96, 96))
        _, cstency_hm_f = _new_encode_target(temp, normalize_max=True)
        # print("cstency_hm_f.shape:", cstency_hm_f.shape)
        # print("a:", a)
        # cstency_hm_f = cstency_hm_f.view((a,96,96))
        cstency_hm_f = torch.from_numpy(cstency_hm_f)
        return cstency_hm_f

    # shape = (a,aug,3,h,w)
    elif type == "query_aug":
        a,aug, c, h, w = x.shape
        xlist = []
        for i in range(aug):
            temp = x[0, i, :, :, :]
            temp = torch.permute(temp, (1, 2, 0)).numpy()
            temp = cv2.resize(temp, (96, 96))
            _, cstency_hm_f = _new_encode_target(temp, normalize_max=True)
            xlist.append(torch.from_numpy(cstency_hm_f))
        xlist = torch.stack(xlist, dim=0)
        xlist = xlist.view((a, aug, 96, 96))
        return xlist



# img = Image.open("frame_0.png")
# img = Image.open("../BraTSImgs/b36c1a9c759fc8bb1125ab229139390.png")
# # img = Image.open("ISIC_0000000.jpg")
# img = np.array(img)
# img = img[:,:,0:3]
# print(img.shape)
# resized_img = cv2.resize(img,(96,96))


# heatmap_f, cstency_hm_f = _new_encode_target(resized_img, normalize_max=True)
# # #
# vis_heatmap(resized_img, cstency_hm_f/255, f'cstency_mask_f_{00}.jpg')
#     # vis_heatmap(input, heatmap, f'samples/debugs/hm_{idx}.jpg')
# vis_heatmap(resized_img, heatmap_f, f'ht/hm_f_{00}.jpg')