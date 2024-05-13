# import torch
# import os
# import numpy as np

# from nuscenes.nuscenes import NuScenes

# from datasets.viz_data import VizData

# def worker_rnd_init(x):
#     np.random.seed(13 + x)


# def compile_data(version, dataroot, data_aug_conf, centroid, bounds, res_3d, bsz,
#                  nworkers, shuffle=True, nsweeps=1, nworkers_val=1, seqlen=1, refcam_id=1, get_tids=False,
#                  temporal_aug=False, use_radar_filters=False, do_shuffle_cams=True):

#     if 'lyft' in version:
#         print('loading lyft...')
#         dataroot = os.path.join(dataroot, 'trainval')
#         nusc = LyftDataset(data_path=dataroot,
#                            json_path=os.path.join(dataroot, 'train_data'),
#                            verbose=True)
#     else:
#         print('loading nuscenes...')
#         nusc = NuScenes(version='v1.0-{}'.format(version),
#                         dataroot=os.path.join(dataroot, version),
#                         verbose=False)
#     print('making parser...')
#     traindata = VizData(
#         nusc,
#         is_train=True,
#         data_aug_conf=data_aug_conf,
#         nsweeps=nsweeps,
#         centroid=centroid,
#         bounds=bounds,
#         res_3d=res_3d,
#         seqlen=seqlen,
#         refcam_id=refcam_id,
#         get_tids=get_tids,
#         temporal_aug=temporal_aug,
#         use_radar_filters=use_radar_filters,
#         do_shuffle_cams=do_shuffle_cams)
#     valdata = VizData(
#         nusc,
#         is_train=False,
#         data_aug_conf=data_aug_conf,
#         nsweeps=nsweeps,
#         centroid=centroid,
#         bounds=bounds,
#         res_3d=res_3d,
#         seqlen=seqlen,
#         refcam_id=refcam_id,
#         get_tids=get_tids,
#         temporal_aug=False,
#         use_radar_filters=use_radar_filters,
#         do_shuffle_cams=False)

#     trainloader = torch.utils.data.DataLoader(
#         traindata,
#         batch_size=bsz,
#         shuffle=shuffle,
#         num_workers=nworkers,
#         drop_last=True,
#         worker_init_fn=worker_rnd_init,
#         pin_memory=False)
#     valloader = torch.utils.data.DataLoader(
#         valdata,
#         batch_size=bsz,
#         shuffle=shuffle,
#         num_workers=nworkers_val,
#         drop_last=True,
#         pin_memory=False)
#     print('data ready')
#     return trainloader, valloader



# def gen_dx_bx(xbound, ybound, zbound):
#     dx = torch.Tensor([row[2] for row in [xbound, ybound, zbound]])
#     bx = torch.Tensor([row[0] + row[2]/2.0 for row in [xbound, ybound, zbound]])
#     nx = torch.LongTensor([int((row[1] - row[0]) / row[2]) for row in [xbound, ybound, zbound]])

#     return dx, bx, nx


# def cumsum_trick(x, geom_feats, ranks):
#     x = x.cumsum(0)
#     kept = torch.ones(x.shape[0], device=x.device, dtype=torch.bool)
#     kept[:-1] = (ranks[1:] != ranks[:-1])

#     x, geom_feats = x[kept], geom_feats[kept]
#     x = torch.cat((x[:1], x[1:] - x[:-1]))

#     return x, geom_feats