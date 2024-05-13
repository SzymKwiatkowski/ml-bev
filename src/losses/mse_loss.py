import torch
import utils
import torch.nn.functional as F


class MSELoss(torch.nn.Module):
    def __init__(self, pos_weight):
        super(MSELoss, self).__init__()
        self.loss_fn = torch.nn.BCEWithLogitsLoss(pos_weight=torch.Tensor([pos_weight]), reduction='none')

    def forward(self, pred, gt, valid=None):
        pos_mask = gt.gt(0.5).float()
        neg_mask = gt.lt(0.5).float()
        if valid is None:
            valid = torch.ones_like(pos_mask)
        mse_loss = F.mse_loss(pred, gt, reduction='none')
        pos_loss = utils.basic.reduce_masked_mean(mse_loss, pos_mask * valid)
        neg_loss = utils.basic.reduce_masked_mean(mse_loss, neg_mask * valid)
        loss = (pos_loss + neg_loss) * 0.5
        return loss