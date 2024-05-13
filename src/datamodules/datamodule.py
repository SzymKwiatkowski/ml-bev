from pathlib import Path
from typing import Optional
import os
import numpy as np

from nuscenes.nuscenes import NuScenes
from lightning import pytorch as pl
from torch.utils.data import DataLoader

from datamodules.dataset_split import DatasetSplits
from datasets.dataset import LearningDataset
from mmdet3d.datasets import NuScenesDataset

from datasets.viz_data import VizData

class DataModule(pl.LightningDataModule):
    def __init__(
            self,
            data_path: Path,
            version,
            data_aug_conf,
            n_sweeps,
            bounds,
            centroid,
            res_3d,
            seqlen,
            refcam_id,
            get_tids,
            temporal_aug,
            use_radar_filters,
            do_shuffle_cams,
            num_workers_val,
            batch_size: int = 32,
            num_workers: int = 4,
            train_size: float = 0.8):
        super().__init__()

        self._data_path = Path(data_path)
        self._batch_size = batch_size
        self._num_workers = num_workers
        self._train_size = train_size
        self._num_workers_val = num_workers_val

        nusc = NuScenes(version='v1.0-{}'.format(version),
                        dataroot=os.path.join(data_path, version),
                        verbose=False)

        train_data = VizData(
            nusc,
            is_train=True,
            data_aug_conf=data_aug_conf,
            nsweeps=n_sweeps,
            centroid=centroid,
            bounds=bounds,
            res_3d=res_3d,
            seqlen=seqlen,
            refcam_id=refcam_id,
            get_tids=get_tids,
            temporal_aug=temporal_aug,
            use_radar_filters=use_radar_filters,
            do_shuffle_cams=do_shuffle_cams)
        val_data = VizData(
            nusc,
            is_train=False,
            data_aug_conf=data_aug_conf,
            nsweeps=n_sweeps,
            centroid=centroid,
            bounds=bounds,
            res_3d=res_3d,
            seqlen=seqlen,
            refcam_id=refcam_id,
            get_tids=get_tids,
            temporal_aug=False,
            use_radar_filters=use_radar_filters,
            do_shuffle_cams=False)

        self.train_dataset = train_data
        self.val_dataset = val_data
        self.test_dataset = None

        self.save_hyperparameters(ignore=['data_path', 'number_of_workers'])

    def setup(self, stage: Optional[str] = None):
        dataset = NuScenesDataset(self._data_path)

        self.test_dataset = LearningDataset(
            self._data_path / 'test.csv'
        )

    def train_dataloader(self):
        return DataLoader(
            self.train_dataset,
            batch_size=self._batch_size,
            num_workers=self._num_workers,
            drop_last=True,
            worker_init_fn=self.worker_rnd_init,
            pin_memory=False,
        )

    def val_dataloader(self):
        return DataLoader(
            self.val_dataset,
            batch_size=self._batch_size,
            shuffle=False,
            num_workers=self._num_workers_val,
            drop_last=True,
            pin_memory=False,
        )

    def test_dataloader(self):
        return DataLoader(
            self.test_dataset, batch_size=self._batch_size, num_workers=self._num_workers,
        )

    @staticmethod
    def worker_rnd_init(x):
        np.random.seed(13 + x)
