import torch.linalg
from lightning import pytorch as pl
import torchmetrics

from nets.segnet import Segnet


class Model(pl.LightningModule):
    def __init__(self,
                 lr: float,
                 lr_patience: int,
                 lr_factor: float,
                 weight_decay: float,
                 num_steps: int,
                 eps,
                 X,
                 Y,
                 Z,
                 vox_util,
                 use_radar,
                 use_lidar,
                 use_metaradar,
                 do_rgbcompress,
                 encoder_type,
                 rand_flip):
        super().__init__()

        self.save_hyperparameters()

        self.lr = lr
        self.weight_decay = weight_decay
        self.num_steps = num_steps
        self.eps = eps
        self.lr_factor = lr_factor
        self.lr_patience = lr_patience
        self.network = Segnet(
            X=X,
            Y=Y,
            Z=Z,
            vox_util=vox_util,
            use_radar=use_radar,
            use_lidar=use_lidar,
            use_metaradar=use_metaradar,
            do_rgbcompress=do_rgbcompress,
            rand_flip=rand_flip,
            latent_dim=128,
            encoder_type=encoder_type,
        )

        metrics = torchmetrics.MetricCollection([
            torchmetrics.MeanAbsoluteError(),
            torchmetrics.MeanAbsolutePercentageError(),
            torchmetrics.MeanSquaredError(),
        ])

        self.train_metrics = metrics.clone('train_')
        self.val_metrics = metrics.clone('val_')
        self.test_metrics = metrics.clone('test_')
        self.save_hyperparameters()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.network(x)

    def training_step(self, batch, batch_idx):
        x, y = batch
        x = x.squeeze(0)
        y = y.squeeze(0)
        y_pred = self.forward(x)
        loss = self.loss_function(y_pred, y, self.miner(y_pred, y))
        self.log('train_loss', loss, sync_dist=True, prog_bar=True)
        self.log_dict(self.train_metrics)
        return loss

    def validation_step(self, batch, batch_idx) -> None:
        inputs, labels = batch
        outputs = self(inputs)
        loss = self.loss_function(outputs, labels)

        self.val_metrics.update(outputs, labels)

        self.log('val_loss', loss, prog_bar=True)
        self.log_dict(self.val_metrics)

    def test_step(self, batch, batch_idx):
        inputs, labels = batch
        outputs = self(inputs)
        loss = self.loss_function(outputs, labels)

        self.test_metrics.update(outputs, labels)

        self.log('test_loss', loss, prog_bar=True)
        self.log_dict(self.test_metrics)

    def configure_optimizers(self):
        optimizer = torch.optim.AdamW(self.parameters(), lr=self.lr, weight_decay=self.weight_decay, eps=self.eps)

        scheduler = torch.optim.lr_scheduler.OneCycleLR(optimizer, self.lr, self.num_steps + 100,
                                                        pct_start=0.05, cycle_momentum=False, anneal_strategy='linear')

        return {
            'optimizer': optimizer,
            'lr_scheduler': scheduler,
            'monitor': 'val_MeanAbsoluteError',
        }
