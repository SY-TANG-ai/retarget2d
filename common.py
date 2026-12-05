import os
from functional import utils
import torch
import numpy as np


PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))


class Config:
    name = None
    model_structure = 'cnn'
    device = None

    # data paths
    data_dir = os.path.join(PROJECT_DIR, 'data', 'motion')
    split_path = os.path.join(PROJECT_DIR, 'data', 'motion_split.json')
    meanpose_path = None
    stdpose_path = None

    # training paths
    save_dir = os.path.join(PROJECT_DIR, 'train_log')
    exp_dir = None
    log_dir = None
    model_dir = None

    # data info
    img_size = (512, 512)
    unit = 128
    nr_joints = 15
    len_joints = 2 * nr_joints - 2
    view_angles = [(0, 0, -np.pi / 2),
                   (0, 0, -np.pi / 3),
                   (0, 0, -np.pi / 6),
                   (0, 0, 0),
                   (0, 0, np.pi / 6),
                   (0, 0, np.pi / 3),
                   (0, 0, np.pi / 2)]

    # network channels
    mot_en_channels = None
    body_en_channels = None
    view_en_channels = None
    de_channels = None

    # training settings
    use_triplet = True
    triplet_margin = 1
    triplet_weight = 1
    use_footvel_loss = False
    foot_idx = [20, 21, 26, 27]
    footvel_loss_weight = 0.1

    nr_epochs = 300
    batch_size = 64
    # Windows multiprocessing can hide worker-side errors and is fragile with
    # some Anaconda/OpenMP setups; keep data loading in the main process by default.
    num_workers = 0
    lr = 1e-3

    save_frequency = 2
    val_frequency = 100
    visualize_frequency = 500

    def initialize(self, args):
        self.name = getattr(args, 'name', 'full')
        self.model_structure = getattr(args, 'model_structure', 'cnn')
        self.use_triplet = not args.disable_triplet if hasattr(args, 'disable_triplet') else None
        self.use_footvel_loss = args.use_footvel_loss if hasattr(args, 'use_footvel_loss') else None
        self.run_id = getattr(args, 'run_id', None)

        os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu_ids)
        self.device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

        self.exp_dir = os.path.join(
            self.save_dir, 'exp_' + self.name, self.model_structure
        )
        if self.run_id:
            self.exp_dir = os.path.join(self.exp_dir, self.run_id)
        self.log_dir = os.path.join(self.exp_dir, 'log/')
        self.model_dir = os.path.join(self.exp_dir, 'model/')
        utils.ensure_dirs([self.log_dir, self.model_dir])

        if self.name == 'skeleton':
            self.mot_en_channels = [self.len_joints + 2, 64, 96, 128]
            self.body_en_channels = [self.len_joints, 32, 48, 64]
            self.de_channels = [self.mot_en_channels[-1] + self.body_en_channels[-1], 128, 64, self.len_joints + 2]
            self.view_angles = None

            self.meanpose_path = os.path.join(PROJECT_DIR, 'data', 'meanpose.npy')
            self.stdpose_path = os.path.join(PROJECT_DIR, 'data', 'stdpose.npy')
        elif self.name == 'view':
            self.mot_en_channels = [self.len_joints + 2, 64, 96, 128]
            self.view_en_channels = [self.len_joints, 64, 96, 128, 32]
            self.de_channels = [self.mot_en_channels[-1] + self.view_en_channels[-1], 128, 64, self.len_joints + 2]

            self.meanpose_path = os.path.join(PROJECT_DIR, 'data', 'meanpose_with_view.npy')
            self.stdpose_path = os.path.join(PROJECT_DIR, 'data', 'stdpose_with_view.npy')
        else:
            self.mot_en_channels = [self.len_joints + 2, 64, 96, 128]
            self.body_en_channels = [self.len_joints, 32, 48, 64, 16]
            self.view_en_channels = [self.len_joints, 32, 48, 64, 8]
            self.de_channels = [self.mot_en_channels[-1] + self.body_en_channels[-1] + self.view_en_channels[-1],
                                128, 64, self.len_joints + 2]

            self.meanpose_path = os.path.join(PROJECT_DIR, 'data', 'meanpose_with_view.npy')
            self.stdpose_path = os.path.join(PROJECT_DIR, 'data', 'stdpose_with_view.npy')


config = Config()
