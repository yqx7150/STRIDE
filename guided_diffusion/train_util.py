import copy
import functools
import os
import time

import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation

import blobfile as bf
import numpy as np
import torch as th
import torch.distributed as dist
from torch.nn.parallel.distributed import DistributedDataParallel as DDP
from torch.optim import AdamW
import cv2

from . import dist_util, logger
from .fp16_util import MixedPrecisionTrainer
from .nn import update_ema
from .resample import LossAwareSampler, UniformSampler

from radon_utils import (create_sinogram, bp, filter_op,
                         fbp, reade_ima, write_img, sinogram_2c_to_img,
                         padding_img, unpadding_img, indicate)

INITIAL_LOG_LOSS_SCALE = 20.0

import pandas as pd
import csv

# 打开 CSV 文件以写入数据
# 如果文件不存在，会自动创建
with open("loss_data.csv", mode="w", newline="") as file:
    writer = csv.writer(file)
    # 写入表头
    writer.writerow(["step_size", "loss"])

# 初始化一个空的 DataFrame 来存储损失值和步长
# loss_data = pd.DataFrame(columns=["step_size", "loss"])

# from torch.utils.tensorboard import SummaryWriter

# # 初始化 TensorBoard 的 SummaryWriter
# writer = SummaryWriter(log_dir="runs")

# def log_loss_dict(diffusion, t, loss_dict, step):
#     for key, value in loss_dict.items():
#         writer.add_scalar(f"{key}_t{t}", value.mean().item(), step)

class TrainLoop:
    def __init__(
        self,
        *,
        model,
        diffusion,
        data,
        data_mode,
        batch_size,
        microbatch,
        lr,
        ema_rate,
        log_interval,
        save_interval,
        resume_checkpoint,
        use_fp16=False,
        fp16_scale_growth=1e-3,
        schedule_sampler=None,
        weight_decay=0.0,
        lr_anneal_steps=0,
        device_id=None,
        save_path
    ):
        self.data_mode = data_mode
        self.device = device_id
        self.save_path = save_path
        self.model = model
        self.diffusion = diffusion
        self.data = data
        self.batch_size = batch_size
        self.microbatch = microbatch if microbatch > 0 else batch_size
        self.lr = lr
        self.ema_rate = (
            [ema_rate]
            if isinstance(ema_rate, float)
            else [float(x) for x in ema_rate.split(",")]
        )
        self.log_interval = log_interval
        self.save_interval = save_interval
        self.resume_checkpoint = resume_checkpoint
        self.use_fp16 = use_fp16
        self.fp16_scale_growth = fp16_scale_growth
        self.schedule_sampler = schedule_sampler or UniformSampler(diffusion)
        self.weight_decay = weight_decay
        self.lr_anneal_steps = lr_anneal_steps

        self.step = 0
        self.resume_step = 0
        self.global_batch = self.batch_size * dist.get_world_size()

        self.sync_cuda = th.cuda.is_available()

        self._load_and_sync_parameters()
        self.mp_trainer = MixedPrecisionTrainer(
            model=self.model,
            use_fp16=self.use_fp16,
            fp16_scale_growth=fp16_scale_growth,
        )

        self.opt = AdamW(
            self.mp_trainer.master_params, lr=self.lr, weight_decay=self.weight_decay
        )
        if self.resume_step:
            self._load_optimizer_state()
            # Model was resumed, either due to a restart or a checkpoint
            # being specified at the command line.
            self.ema_params = [
                self._load_ema_parameters(rate) for rate in self.ema_rate
            ]
        else:
            self.ema_params = [
                copy.deepcopy(self.mp_trainer.master_params)
                for _ in range(len(self.ema_rate))
            ]

        if th.cuda.is_available():
            self.use_ddp = True
            self.ddp_model = DDP(
                self.model,
                device_ids=[self.device],
                output_device=self.device,
                broadcast_buffers=False,
                bucket_cap_mb=128,
                find_unused_parameters=False,
            )
        else:
            if dist.get_world_size() > 1:
                logger.warn(
                    "Distributed training requires CUDA. "
                    "Gradients will not be synchronized properly!"
                )
            self.use_ddp = False
            self.ddp_model = self.model

    def _load_and_sync_parameters(self):
        resume_checkpoint = find_resume_checkpoint() or self.resume_checkpoint

        if resume_checkpoint:
            self.resume_step = parse_resume_step_from_filename(resume_checkpoint)
            print("self.resume_step : ", self.resume_step)
            if dist.get_rank() == 0:
                logger.log(f"loading model from checkpoint: {resume_checkpoint}...")
                self.model.load_state_dict(
                    dist_util.load_state_dict(
                        resume_checkpoint, map_location=self.device
                    )
                )

        dist_util.sync_params(self.model.parameters())

    def _load_ema_parameters(self, rate):
        ema_params = copy.deepcopy(self.mp_trainer.master_params)

        main_checkpoint = find_resume_checkpoint() or self.resume_checkpoint
        ema_checkpoint = find_ema_checkpoint(main_checkpoint, self.resume_step, rate)
        if ema_checkpoint:
            if dist.get_rank() == 0:
                logger.log(f"loading EMA from checkpoint: {ema_checkpoint}...")
                state_dict = dist_util.load_state_dict(
                    ema_checkpoint, map_location=self.device
                )
                ema_params = self.mp_trainer.state_dict_to_master_params(state_dict)

        dist_util.sync_params(ema_params)
        return ema_params

    def _load_optimizer_state(self):
        main_checkpoint = find_resume_checkpoint() or self.resume_checkpoint
        opt_checkpoint = bf.join(
            bf.dirname(main_checkpoint), f"opt{self.resume_step:06}.pt"
        )
        if bf.exists(opt_checkpoint):
            logger.log(f"loading optimizer state from checkpoint: {opt_checkpoint}")
            state_dict = dist_util.load_state_dict(
                opt_checkpoint, map_location=self.device
            )
            self.opt.load_state_dict(state_dict)

    # 训练函数入口
    def run_loop(self):
        while (not self.lr_anneal_steps or self.step + self.resume_step < self.lr_anneal_steps):

            sinogram, sparse_sinogram, L_sparse = next(self.data)

            sparse_sino = th.tensor(sparse_sinogram).to(device=self.device)
            L_sparse_sino = th.tensor(L_sparse).to(device=self.device)
            step_size = self.step

            self.run_step(sinogram, sparse_sino, L_sparse_sino,step_size)

            if self.step % self.log_interval == 0:
                logger.dumpkvs() 
            if self.step % self.save_interval == 0:
                self.save(self.data_mode)
                # Run for a finite amount of time in integration tests.
                if os.environ.get("DIFFUSION_TRAINING_TEST", "") and self.step > 0:
                    return
            self.step += 1
        # Save the last checkpoint if it wasn't already saved.
        if (self.step - 1) % self.save_interval != 0:
            self.save(self.data_mode)

    def run_step(self, sinogram, sparse_sino, L_sparse_sino, step_size):
        self.forward_backward(sinogram, sparse_sino, L_sparse_sino, step_size)
        took_step = self.mp_trainer.optimize(self.opt)
        if took_step:
            self._update_ema()
        self._anneal_lr()
        self.log_step()

    def forward_backward(self, sinogram, sparse_sino, L_sparse_sino, step_size): # 前向与反向传播

        self.mp_trainer.zero_grad()
        for i in range(0, sinogram.shape[0], self.microbatch):

            micro = sinogram[i: i + self.microbatch].to(self.device)   #全采样
            sparse_sino_tmp = sparse_sino[i: i + self.microbatch].to(self.device) #[1,3,256,256]   #欠采样
            L_sparse_sino_tmp = L_sparse_sino[i: i + self.microbatch].to(self.device) #[1,3,256,256]   #欠采样

            last_sinogram = (i + self.microbatch) >= sinogram.shape[0]
            '''
            根据给定的批量大小（micro.shape[0]）来获取一个时间步长（t）和一个权重数组（weights）
            '''
            t, weights = self.schedule_sampler.sample(micro.shape[0], self.device)

            compute_losses = functools.partial(
                self.diffusion.training_losses,
                self.ddp_model,
                micro,  #全采样
                sparse_sino_tmp, #欠采样
                L_sparse_sino_tmp,
                t,
                step_size,
                device=self.device,
            )

            if last_sinogram or not self.use_ddp:
                losses = compute_losses()
            else:
                with self.ddp_model.no_sync():
                    losses = compute_losses()
            

            if isinstance(self.schedule_sampler, LossAwareSampler):
                self.schedule_sampler.update_with_local_losses(
                    t, losses["loss"].detach()
                )

            loss = (losses["loss"] * weights).mean() #  对每个样本的损失值乘以对应的权重。

            # 记录加权后的损失值到 TensorBoard
            # log_loss_dict(self.diffusion, t, {k: v * weights for k, v in losses.items()})
            # 关闭 TensorBoard 的 SummaryWriter
            # writer.close()

            if step_size % 10 == 0:
                # 将损失值和步长写入 CSV 文件
                with open("loss_data.csv", mode="a", newline="") as file:
                    writer = csv.writer(file)
                    writer.writerow([step_size, loss.item()])


            log_loss_dict(
                self.diffusion, t, {k: v * weights for k, v in losses.items()}
            ) # 加权后的损失值记录到日志中，便于后续分析和监控训练过程

            self.mp_trainer.backward(loss) # 执行反向传播，更新模型参数。


    def _update_ema(self):
        for rate, params in zip(self.ema_rate, self.ema_params):
            update_ema(params, self.mp_trainer.master_params, rate=rate)

    def _anneal_lr(self):
        if not self.lr_anneal_steps:
            return
        frac_done = (self.step + self.resume_step) / self.lr_anneal_steps
        lr = self.lr * (1 - frac_done)
        for param_group in self.opt.param_groups:
            param_group["lr"] = lr

    def log_step(self):
        logger.logkv("step", self.step + self.resume_step)
        logger.logkv("samples", (self.step + self.resume_step + 1) * self.global_batch)

    def save(self, data_mode):
        def save_checkpoint(rate, params):
            state_dict = self.mp_trainer.master_params_to_state_dict(params)
            save_path = self.save_path

            if dist.get_rank() == 0:
                if data_mode == "img":
                    logger.log(f"saving model {rate}...")
                    if not rate:
                        filename = f"mode_{data_mode}_{(self.step+self.resume_step):06d}.pt"
                    else:
                        filename = f"ema_{data_mode}_{rate}_{(self.step+self.resume_step):06d}.pt"

                    with bf.BlobFile(bf.join(save_path, filename), "wb") as f:
                        th.save(state_dict, f)
                        print("Model saved in{save_path}".format(save_path=save_path))
                elif data_mode == "sino":
                    logger.log(f"saving model {rate}...")
                    if not rate:
                        filename = f"model_{data_mode}_{(self.step + self.resume_step):06d}.pt"
                    else:
                        filename = f"ema_{data_mode}_{rate}_{(self.step + self.resume_step):06d}.pt"

                    with bf.BlobFile(bf.join(save_path, filename), "wb") as f:
                        th.save(state_dict, f)
                        print("Model saved in{save_path}".format(save_path=save_path))

        save_checkpoint(0, self.mp_trainer.master_params)
        for rate, params in zip(self.ema_rate, self.ema_params):
            save_checkpoint(rate, params)

        if dist.get_rank() == 0:
            with bf.BlobFile(
                bf.join(get_blob_logdir(), f"opt{(self.step+self.resume_step):06d}.pt"),
                "wb",
            ) as f:
                th.save(self.opt.state_dict(), f)

        dist.barrier()

    def save_test(self):
        def save_checkpoint(rate, params):
            state_dict = self.mp_trainer.master_params_to_state_dict(params)
            save_path = self.save_path

            if dist.get_rank() == 0:
                logger.log(f"saving model {rate}...")
                if not rate:
                    filename = f"Test_model{(self.step + self.resume_step):06d}.pt"
                else:
                    filename = f"Test_ema_{rate}_{(self.step + self.resume_step):06d}.pt"

                with bf.BlobFile(bf.join(save_path, filename), "wb") as f:
                    th.save(state_dict, f)
                    print("Model saved in{save_path}".format(save_path=save_path))

        save_checkpoint(0, self.mp_trainer.master_params)
        for rate, params in zip(self.ema_rate, self.ema_params):
            save_checkpoint(rate, params)

        if dist.get_rank() == 0:
            with bf.BlobFile(
                    bf.join(get_blob_logdir(), f"Test_opt{(self.step + self.resume_step):06d}.pt"),
                    "wb",
            ) as f:
                th.save(self.opt.state_dict(), f)

        dist.barrier()


def parse_resume_step_from_filename(filename):
    """
    Parse filenames of the form path/to/modelNNNNNN.pt, where NNNNNN is the
    checkpoint's number of steps.
    """
    split = filename.split("mode_img_")
    if len(split) < 2:
        return 0
    split1 = split[-1].split(".")[0]
    try:
        return int(split1)
    except ValueError:
        return 0


def get_blob_logdir():
    # You can change this to be a separate path to save checkpoints to
    # a blobstore or some external drive.
    return logger.get_dir()


def find_resume_checkpoint():
    # On your infrastructure, you may want to override this to automatically
    # discover the latest checkpoint on your blob storage, etc.
    return None


def find_ema_checkpoint(main_checkpoint, step, rate):
    if main_checkpoint is None:
        return None
    filename = f"ema_{rate}_{(step):06d}.pt"
    path = bf.join(bf.dirname(main_checkpoint), filename)
    if bf.exists(path):
        return path
    return None


def log_loss_dict(diffusion, ts, losses):
    for key, values in losses.items():
        logger.logkv_mean(key, values.mean().item())
        # Log the quantiles (four quartiles, in particular).
        for sub_t, sub_loss in zip(ts.cpu().numpy(), values.detach().cpu().numpy()):
            quartile = int(4 * sub_t / diffusion.num_timesteps)
            logger.logkv_mean(f"{key}_q{quartile}", sub_loss)



# if __name__ == "__main__":
#     main()




