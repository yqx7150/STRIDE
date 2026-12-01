from PIL import Image
from CT_rec_lib.cuda_tools import fp_2d
from CT_rec_lib.limited_CT_tool import FanBeam
from CT_rec_lib.recon_tool import bp_2d
from CT_rec_lib import *

import math
import random
import glob
import os
import blobfile as bf
# from mpi4py import MPI
import numpy as np
from torch.utils.data import DataLoader, Dataset
# from CT_rec_lib.cuda_tools import fp_2d
# from CT_rec_lib.limited_CT_tool import FanBeam
# from CT_rec_lib.recon_tool import bp_2d
# from CT_rec_lib import *
import torch as th
import pywt
import cv2 
import functools
from scipy import integrate
from skimage.metrics import peak_signal_noise_ratio as compare_psnr, structural_similarity as compare_ssim, \
    mean_squared_error as compare_mse
import odl
import glob
from radon_utils import (create_sinogram, bp, filter_op,
                         fbp, reade_ima, write_img, sinogram_2c_to_img,
                         padding_img, unpadding_img, indicate)

import imageio
Fan_angle_partition = odl.uniform_partition(0, 2 * np.pi, 720)
Fan_detector_partition = odl.uniform_partition(-360, 360, 720)
Fan_geometry = odl.tomo.FanBeamGeometry(Fan_angle_partition, Fan_detector_partition, src_radius=500, det_radius=500)
# Fan_geometry = odl.tomo.Parallel2dGeometry(Fan_angle_partition, Fan_detector_partition)
#Fan_geometry = odl.tomo.FanBeamGeometry(Fan_angle_partition, Fan_detector_partition)
Fan_reco_space = odl.uniform_discr(min_pt=[-128, -128], max_pt=[128, 128], shape=[512, 512], dtype='float32')
Fan_ray_trafo = odl.tomo.RayTransform(Fan_reco_space, Fan_geometry)
Fan_FBP = odl.tomo.fbp_op(Fan_ray_trafo)
Fan_filter = odl.tomo.fbp_filter_op(Fan_ray_trafo)

def swt_decompose(img_tensor, wave='haar', level=1):

    coeffs = [pywt.swt2(img_tensor, wavelet=wave, level=level)[0]]

    # 分别提取 cA, (cH, cV, cD)
    cA = np.stack([c[0] for c in coeffs])
    cH = np.stack([c[1][0] for c in coeffs])
    cV = np.stack([c[1][1] for c in coeffs])
    cD = np.stack([c[1][2] for c in coeffs])

    return cA, cH, cV, cD


def _list_ct_files(data_dir):
    # 读取raw文件路径
    img_data_dir = data_dir
    img_raw_files = glob.glob(os.path.join(img_data_dir, '*.raw'))
    img_results = []
    for file in img_raw_files:
        img_results.append(file)
    return img_results


def _list_npy_files(data_dir):
    # 读取raw文件路径
    img_data_dir = data_dir
    img_raw_files = glob.glob(os.path.join(img_data_dir, '*.npy'))
    img_results = []
    for file in img_raw_files:
        img_results.append(file)
    return img_results

def normalize_image(img):
    # 检查是否为 NumPy 数组
    if not isinstance(img, np.ndarray):
        raise ValueError("输入图像必须是 NumPy 数组")
    # 检查是否为二维
    if img.ndim != 2:
        raise ValueError("输入图像必须是二维数组")
    # 计算最小值和最大值
    min_val = np.min(img)
    max_val = np.max(img)

    # 防止最大值等于最小值（避免除零）
    if max_val == min_val:
        return np.zeros_like(img)
    # 归一化公式
    normalized_img = (img - min_val) / (max_val - min_val)
    return normalized_img

class CT_img_Dataset_640x640(Dataset):
    def __init__(self, image_paths, image_size, angle):
        self.image_paths = image_paths
        self.image_size = image_size
        self.angle = angle

    def __len__(self):
        return len(self.image_paths)

    
    def padding_img(self, img): # 调整图像大小为64的倍数
        b,w, h = img.shape
        h1 = (h // 64 + 1) * 64
        tmp = np.zeros([b,h1, h1])
        x_start = int((h1 - w) // 2)
        y_start = int((h1 - h) // 2)
        tmp[:,x_start:x_start + w, y_start:y_start + h] = img
        return tmp


    def __getitem__(self, idx):
        path = self.image_paths[idx]
        img_data = np.load(path)   #图像域数据
        img_data = normalize_image(img_data)
        cv2.imwrite("img_data.png",img_data*255)

        #输入一个sinogram
        sinogram = Fan_ray_trafo(img_data).data.astype(np.float32) #[0,255] 720*720
        cv2.imwrite("sinogram.png",sinogram)
        sinogram = sinogram / sinogram.max()

        r=12
        #输入一个稀疏角CT的sinogram
        sparse_sinogram = np.zeros(sinogram.shape)
        sparse_sinogram[:: r, :] = sinogram[::r, :]  # 720*720

        t = np.copy(sinogram[::r, :])
        sparse_sinogram_cz = cv2.resize(t, [720, 720])
        L_sparse, cH, cV, cD = swt_decompose(sparse_sinogram_cz)

        sinogram = sinogram[None, :, :].astype(np.float32)
        sparse_sinogram = sparse_sinogram[None, :, :].astype(np.float32)

        sinogram = self.padding_img(sinogram).astype(np.float32)
        sparse_sinogram = self.padding_img(sparse_sinogram).astype(np.float32)
        L_sparse = self.padding_img(L_sparse).astype(np.float32)


        # r = 180
        # sparse_sinogram = np.zeros(sinogram.shape)
        # sparse_sinogram[:r, :] = sinogram[:r, :]  # 720*720

        # img_wrong = Fan_FBP(sparse_sinogram).data
        # cv2.imwrite("img_wrong.png", np.squeeze(255*normalize_image(img_wrong)).astype(np.float32))


        # guided_sino = Fan_ray_trafo(img_wrong).data.astype(np.float32)  # 直接正向投影
        # guided_sino[:r, :] = sinogram[:r, :]  # 720*720
        # cv2.imwrite("guided_sino.png", np.squeeze(255*normalize_image(guided_sino)).astype(np.float32))

        # sinogram = sinogram / sinogram.max()
        # guided_sino = guided_sino / guided_sino.max()

        # sinogram = sinogram[None, :, :].astype(np.float32)
        # guided_sino = guided_sino[None, :, :].astype(np.float32)


        return sinogram, sparse_sinogram, L_sparse


def load_CT_IMG_data_640x640(
        *,
        data_dir,
        batch_size,
        image_size,
        mode,
        angle
):
    if not data_dir:
        raise ValueError("data directory exit Error !!!!!!!!" + data_dir)
    img_files = _list_npy_files(data_dir) # 递归找到路径的所有图片文件

    ct_dataset = CT_img_Dataset_640x640(image_paths=img_files,
                                        image_size=image_size,
                                        angle=angle
                                        )

    loader = DataLoader(
        ct_dataset,
        batch_size=batch_size,
        shuffle=True
    )
    if mode == 'train':
        while True:
            yield from loader
    elif mode == 'test':
        yield from loader

