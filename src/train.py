"""Training module"""

from pathlib import Path
import argparse
import os
import numpy as np

import torch
import lightning.pytorch as pl
from lightning.pytorch.loggers import NeptuneLogger, TensorBoardLogger

from datamodules.datamodule import DataModule
from models.model import Model
from utils.helpers import load_config
from utils.dataset_utils import crop_and_resize
import utils.vox

XMIN, XMAX = -50, 50
ZMIN, ZMAX = -50, 50
YMIN, YMAX = -5, 5
bounds = (XMIN, XMAX, YMIN, YMAX, ZMIN, ZMAX)

# the scene centroid is defined wrt a reference camera,
# which is usually random
scene_centroid_x = 0.0
scene_centroid_y = 1.0 # down 1 meter
scene_centroid_z = 0.0

scene_centroid_py = np.array([scene_centroid_x,
                              scene_centroid_y,
                              scene_centroid_z]).reshape([1, 3])
scene_centroid = torch.from_numpy(scene_centroid_py).float()

Z, Y, X = 200, 8, 200


def train(args):
    """
    :param args: parsed arguments
    :rtype: None
    """
    # Overrides used graphic card
    os.environ["CUDA_VISIBLE_DEVICES"] = "1"
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    config = load_config(args.config)
    token = config['config']['NEPTUNE_API_TOKEN']
    project = config['config']['NEPTUNE_PROJECT']

    if args.use_neptune:
        logger = NeptuneLogger(
            project=project,
            api_token=token)
    else:
        logger = TensorBoardLogger(save_dir="logs/")

    pl.seed_everything(42, workers=True)
    patience = 25

    res_scale=2
    final_dim = (int(224 * res_scale), int(400 * res_scale))
    print('resolution:', final_dim)

    resize_lim, crop_offset = crop_and_resize(True, final_dim=final_dim)

    data_aug_conf = {
        'crop_offset': crop_offset,
        'resize_lim': resize_lim,
        'final_dim': final_dim,
        'H': 900, 'W': 1600,
        'cams': ['CAM_FRONT_LEFT', 'CAM_FRONT', 'CAM_FRONT_RIGHT',
                 'CAM_BACK_LEFT', 'CAM_BACK', 'CAM_BACK_RIGHT'],
        'ncams': 6,
    }

    datamodule = DataModule(
        data_path=Path(args.data),
        version='trainval',
        data_aug_conf=data_aug_conf,
        n_sweeps=3,
        bounds=bounds,
        centroid=scene_centroid_py,
        res_3d=(Z,Y,X),
        seqlen=1,
        refcam_id=1,
        get_tids=False,
        temporal_aug=False,
        use_radar_filters=False,
        do_shuffle_cams=True,
        num_workers_val=4,
        batch_size=32,
        num_workers=4,
        train_size=0.8
    )

    vox_util = utils.vox.VoxUtil(
        Z, Y, X,
        scene_centroid=scene_centroid.to(device),
        bounds=bounds,
        assert_cube=False)

    model = Model(
        lr=2.55e-5,
        lr_patience=5,
        weight_decay=1e-7,
        num_steps=100000,
        lr_factor=0.5,
        X=X,
        Y=Y,
        Z=Z,
        eps=1e-8,
        vox_util=vox_util,
        use_radar=False,
        use_lidar=False,
        use_metaradar=False,
        do_rgbcompress=True,
        encoder_type='res101',
        rand_flip=True,
    )

    model.hparams.update(datamodule.hparams)

    model_summary_callback = pl.callbacks.ModelSummary(max_depth=-1)
    checkpoint_callback = pl.callbacks.ModelCheckpoint(filename='{epoch}-{val_MeanAbsoluteError:.5f}', mode='min',
                                                       monitor='val_MeanAbsoluteError', verbose=True, save_last=True)
    early_stop_callback = pl.callbacks.EarlyStopping(monitor='val_MeanAbsoluteError', mode='min', patience=patience)
    lr_monitor = pl.callbacks.LearningRateMonitor(logging_interval='epoch')

    trainer = pl.Trainer(
        logger=logger,
        devices=1,
        callbacks=[model_summary_callback, checkpoint_callback, early_stop_callback, lr_monitor],
        accelerator='cuda',  # change to 'cpu' if needed
        max_epochs=args.epochs
    )

    trainer.fit(model=model, train_dataloaders=datamodule.train_dataloader(),
                val_dataloaders=datamodule.val_dataloader())

    results = trainer.test(model=model, ckpt_path=checkpoint_callback.best_model_path, datamodule=datamodule)

    print(results)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        prog='ProgramName',
        description='What the program does',
        epilog='Text at the bottom of help')
    parser.add_argument('-c', '--config', action='store', type=str, default='config.yaml')
    parser.add_argument('-e', '--epochs', action='store', default=100000,
                        type=int, help='Specified number of maximum epochs')
    parser.add_argument('-d', '--data', action='store', default="../data",
                        type=str, help='Path to root folder of data')
    parser.add_argument('-n', '--use-neptune', action='store', type=bool, default=False,
                        help="Use neptune logger with credentials provided in config")
    args_parsed = parser.parse_args()
    train(args_parsed)
