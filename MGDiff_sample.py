import argparse
import os
import cv2
from functools import partial
import numpy as np
import torch as th

from guided_diffusion import dist_util, logger
from image_datasets1 import load_CT_IMG_data_640x640
from guided_diffusion.script_util import (
    add_dict_to_argparser,
    args_to_dict, CT_IMG_create_model_and_diffusion, diffusion_defaults,
)
from skimage.metrics import peak_signal_noise_ratio as PSNR
from skimage.metrics import structural_similarity as SSIM
from skimage.metrics import mean_squared_error as MSE
from scipy import integrate
# from skimage.metrics import peak_signal_noise_ratio as compare_psnr, structural_similarity as compare_ssim, \
#     mean_squared_error as compare_mse
import odl
import glob
from radon_utils import (create_sinogram, bp, filter_op,
                         fbp, reade_ima, write_img, sinogram_2c_to_img,
                         padding_img, unpadding_img, indicate)
import imageio
import torch
Fan_angle_partition = odl.uniform_partition(0, 2 * np.pi, 720)
Fan_detector_partition = odl.uniform_partition(-360, 360, 720)
Fan_geometry = odl.tomo.FanBeamGeometry(Fan_angle_partition, Fan_detector_partition, src_radius=500, det_radius=500)
#Fan_geometry = odl.tomo.FanBeamGeometry(Fan_angle_partition, Fan_detector_partition)
Fan_reco_space = odl.uniform_discr(min_pt=[-128, -128], max_pt=[128, 128], shape=[512, 512], dtype='float32')
Fan_ray_trafo = odl.tomo.RayTransform(Fan_reco_space, Fan_geometry)
Fan_FBP = odl.tomo.fbp_op(Fan_ray_trafo)
Fan_filter = odl.tomo.fbp_filter_op(Fan_ray_trafo)

def unpadding(img):
    w, h = 720, 720
    h1 = 768
    x_start = int((h1 - w) // 2)
    y_start = int((h1 - h) // 2)
    return img[ x_start:x_start + w, y_start:y_start + h]

def padding_img(img): # 调整图像大小为64的倍数
    b, w, h = img.shape
    h1 = (h // 64 + 1) * 64
    tmp = np.zeros([b, h1, h1])
    x_start = int((h1 - w) // 2)
    y_start = int((h1 - h) // 2)
    tmp[:, x_start:x_start + w, y_start:y_start + h] = img
    return tmp

def unnormalize(value):
    """
    将 [0, 255] 范围内的数值映射到 [-1, 1] 范围内
    :param value: 原始数值
    :return: 映射后的数值
    """
    value=(value.astype(np.float32)+1)*127.5
    return value.astype(np.float32)

def init_ct_op(img, r):
    batch = img.shape[0]
    sinogram = np.zeros([batch, 720, 720])
    sparse_sinogram = np.zeros([batch, 720, 720])
    ori_img = np.zeros_like(img)
    for i in range(batch):
        sinogram[i, ...] = Fan_ray_trafo(img[i, ...]).data
        ori_img[i, ...] = Fan_FBP(sinogram[i, ...]).data
        cv2.imwrite("sinogram.png",np.squeeze(sinogram).astype(np.float32))
        sinogram_max=sinogram.max()
        sparse_sinogram[i, ...] = np.zeros(sinogram[i, ...].shape)
        sparse_sinogram[i,:: r, :] = sinogram[i,::r, :]  # 构造稀疏图
        cv2.imwrite("sparse_sinogram.png",np.squeeze(sparse_sinogram).astype(np.float32))
        # t = np.copy(sinogram[i, ::r, :])
        # sparse_sinogram[i, ...] = cv2.resize(t, [720, 720])  # 输入稀疏角

    return ori_img, sparse_sinogram.astype(np.float32), sinogram.astype(np.float32), sinogram_max

def main():
    # os.environ['TORCH_USE_CUDA_DSA'] = '1'
    # os.environ['RDMAV_FORK_SAFE'] = '1'

    args = create_argparser().parse_args()

    device = dist_util.dev(args.gpu_id)
    dist_util.setup_dist()
    logger.configure()

    logger.log("creating model and diffusion...")
    model, diffusion = CT_IMG_create_model_and_diffusion(
        **args_to_dict(args, CT_IMG_model_and_diffusion_defaults().keys())
    )

    model.load_state_dict(
        dist_util.load_state_dict(args.model_path, map_location='cpu')
    )
    model.to(device)
    if args.use_fp16:
        model.convert_to_fp16()
    model.eval()

    logger.log("Sampling start...")
    # all_GT_images, all_Result, all_sparse_images = [],[],[]

    # 设置数据读取步骤
    data = load_CT_IMG_data_640x640(
        data_dir=args.data_dir,
        batch_size=args.batch_size,
        image_size=args.image_size,
        mode='test',
        angle=args.angle,
    )

    run_sampler = partial(diffusion.CT_IMG_sample_loop_test)
    psnr_all, mse_all, ssim_all = [], [], []

    #先定义稀疏角的角度view
    # CS=[30,60,90,120,180]
    CS=[60]

    for view in CS:
        r = 720 // view  #间隔数量
        img = np.load('/home/lqg/code_E/doctor/zzk/Test_aapm/Test_AAPM.npy')
        num_img = img.shape[0] 
        img = img.astype(np.float32)
        for k in range(1):  # num_img
            img1 = img[k, :, :]
            img1 = img1[None,...] # 1 * 512 * 512
            ori_img, sparse_sinogram, sinogram, sinogram_max = init_ct_op(img1, r)  # 1 * 720*720

            sparse_bz= sinogram  # 制作一个保真项
            sparse_bz = (padding_img(sparse_bz))[None, ...].astype(np.float32)  # 1*1*768*768

            sparse_sinogram = (padding_img(sparse_sinogram))[None, ...].astype(np.float32)  # 1*1*768*768
            
            # 检查 sparse_sinogram 是否是 NumPy 数组
            if isinstance(sparse_sinogram, np.ndarray):
                sparse_sinogram = th.from_numpy(sparse_sinogram).to(device)
            elif isinstance(sparse_sinogram, th.Tensor):
                sparse_sinogram = sparse_sinogram.to(device)
            else:
                raise TypeError(f"Unsupported type for sparse_sinogram: {type(sparse_sinogram)}")
            
            # 检查 sparse_sinogram 是否是 NumPy 数组
            if isinstance(sparse_bz, np.ndarray):
                sparse_bz = th.from_numpy(sparse_bz).to(device)
            elif isinstance(sparse_bz, th.Tensor):
                sparse_bz = sparse_bz.to(device)
            else:
                raise TypeError(f"Unsupported type for sparse_bz: {type(sparse_bz)}")

            th.cuda.empty_cache() # 清理未使用的 GPU 缓存，释放显存

            result_img = run_sampler(
                model=model,
                limited_img=sparse_sinogram,
                shape=sparse_sinogram.shape,
                slover_data=args.slover_data,
                ori_img=ori_img[0,...],
                # 加一个保真项 和 角度数量
                limited_sino=sparse_bz,
                limited_num=r,
                sinogram_max=sinogram_max,
            )

            result_img=unpadding(np.squeeze(result_img.cpu().numpy())).astype(np.float32)
            result_img = unnormalize(result_img)
            result_img = np.clip(result_img, 0, 255)

            # result_img=unpadding(np.squeeze(result_img.cpu().numpy())).astype(np.float32)
            # result_img = np.clip(result_img, 0, sinogram_max)
            # result_img[::r,:]=np.squeeze(sinogram)[::r,:]
            cv2.imwrite("result_img.png",(result_img).astype(np.float32))


            #归一化
            # sino_img = result_img*sinogram_max
            # sino_img = np.clip(sino_img, 0, 255)
            # cv2.imwrite("sino_img1.png",sino_img.astype(np.float32))


            if True:
                sino_img = result_img.astype(np.float32)  # 720*720
                rec_img = Fan_FBP(sino_img).data
                rec_img = np.clip(rec_img, 0, 1)
                cv2.imwrite("rec_img.png",rec_img)    

                '''将扩散模型+滤波 后 的结果计算PSNR'''
                psnr0, ssim0, mse0 = indicate(rec_img[None,...], ori_img.astype(np.float32))


            print("Step: {}   Views:{}  PSNR:{} SSIM:{} MSE:{}".format(k, view, np.round(psnr0[:4], 3),
                                                                    np.round(ssim0[:5], 4),
                                                                    np.round(1000 * mse0[:4], 3)))



def CT_IMG_model_and_diffusion_defaults():
    """
    Defaults for CT_image training.
    """
    res = dict(
        image_size=768,
        num_channels=64,
        num_res_blocks=2,
        num_heads=4,
        num_heads_upsample=-1,
        num_head_channels=-1,
        attention_resolutions="16,8",
        channel_mult="",
        dropout=0.0,
        use_checkpoint=False,
        use_scale_shift_norm=True,
        resblock_updown=False,
        use_fp16=False,
        use_new_attention_order=False,
        learn_sigma=True,
    )
    res.update(diffusion_defaults())
    return res
def create_argparser():

    defaults = dict(
        clip_denoised=False,
        use_ddim=False,
        gpu_id=1,
        data_dir="/home/lqg/code_D/code/doctor/zzk/mask_guided_diffusion/Test_CT",
        # data_dir="/home/ly/Python/Guided_difussion/test/img",
        batch_size=1,  # 设置成1 ，一张一张采样, This is best
        image_size=768,
        angle=90,
        model_path="/home/lqg/code_D/code/doctor/zzk/mask_guided_diffusion/model/ema_img_0.9999_200000.pt",
        # save_dir='/home/lqg/code_D/code/doctor/zzk/MGDiff_ts/Guided_difussion/Guided_difussion/result/',
        slover_data='no',  # CG: img ; APGM: sino; no
    )
    defaults.update(CT_IMG_model_and_diffusion_defaults())

    parser = argparse.ArgumentParser()
    add_dict_to_argparser(parser, defaults)
    return parser



if __name__ == "__main__":
    main()
