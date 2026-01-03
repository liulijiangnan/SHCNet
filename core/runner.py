from data.dataset import FSSDataset
from core.backbone import Backbone
from eval.logger import Logger, AverageMeter
from eval.evaluation import Evaluator
from utils import commonutils as utils
import utils.segutils as segutils
import utils.crfhelper as crfutils
import core.contrastivehead as ctrutils
import core.denseaffinity as dautils
import torch

def set_args(_args):
    global args
    # _args should write benchmark, datapath, nshot, adapt-to, postprocessing, logpath, verbosity
    args = _args
    args.nworker = 0
    args.bsz = 1 # the method works on a single task, hence bsz=1
    args.fold = 0


def makeDataloader():
    if args.backbone == 'resnet50' or args.backbone == 'vgg16':
        FSSDataset.initialize(img_size=400, datapath=args.datapath)
    elif args.backbone == 'sam':
        FSSDataset.initialize(img_size=1024, datapath=args.datapath)
    elif args.backbone == 'dinov2':
        FSSDataset.initialize(img_size=560, datapath=args.datapath)

    dataloader = FSSDataset.build_dataloader(args.benchmark, args.bsz, args.nworker, args.fold, 'test', args.nshot)
    return dataloader


def makeConfig():
    config = ctrutils.ContrastiveConfig()

    config.fitting.keepvarloss = False

    config.fitting.maskloss = True

    # 1 in 3
    config.fitting.proto_loss = False
    config.fitting.selfattention_loss = False
    config.fitting.o_t_contr_proto_loss = False
    config.fitting.triplet_loss = True

    config.fitting.symmetricloss = False
    config.fitting.q_nceloss = True
    config.fitting.s_nceloss = True

    # 这个是需要调整的超参数
    # braTs 5-shot = 150 1-shot = 150
    #
    config.fitting.num_epochs = 150
    config.fitting.lr = 1e-2
    config.fitting.debug = args.verbosity > 2

    # used in ContrastiveFeatureTransformer
    config.model.out_channels = 64
    config.model.debug = args.verbosity > 0
    config.featext.fit_every_episode = False

    # Augmen(config.aug)
    config.aug.blurkernelsize = [1]
    config.aug.n_transformed_imgs = 2
    config.aug.maxjitter = 0.0
    config.aug.maxangle = 0
    config.aug.maxscale = 1
    config.aug.maxshear = 20
    config.aug.apply_affine = True
    config.aug.debug = args.verbosity > 2
    return config


def makeFeatureMaker(dataset, config, device='cpu', randseed=2, feat_extr_method=None):
    utils.fix_randseed(randseed)
    if feat_extr_method is None:
        if args.backbone=='resnet50':
            feat_extr_method = Backbone(args.backbone).to(device).extract_feats
        elif args.backbone=='vgg16':
            feat_extr_method = Backbone(args.backbone).to(device).extract_feats_vgg
        elif args.backbone=='sam':
            feat_extr_method = Backbone(args.backbone).to(device).extract_feats_sam
        elif args.backbone=='dinov2':
            feat_extr_method = Backbone(args.backbone).to(device).extract_feats_dinov2
    feat_maker = ctrutils.FeatureMaker(feat_extr_method, dataset.class_ids, config)
    utils.fix_randseed(randseed)
    feat_maker.norm_bb_feats = False
    return feat_maker


# Motivation of this class: Handle every task individually -> create an object for each task, example: see main.py
class SingleSampleEval:
    def __init__(self, batch, feat_maker):
        self.damat_comp = dautils.DAMatComparison()
        self.device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        self.batch = batch
        self.feat_maker = feat_maker
        self.thresh_method = 'pred_mean'
        self.post_proc_method = 'off'
        self.verbosity = args.verbosity

    def taskAdapt(self, detach=True):
        b = self.batch
        if self.device.type == 'cuda': b = utils.to_cuda(b)
        # annotation: query_images support_images support_masks and support_class
        self.q_img, self.s_img, self.s_mask, self.class_id = b['query_img'], b['support_imgs'], b['support_masks'], b[
            'class_id'].item()
        # do taskAdapt
        self.task_adapted = self.feat_maker.taskAdapt(self.q_img, self.s_img, self.s_mask, self.class_id)

    def compare_feats(self):
        if self.task_adapted is None:
            print("error, do task adaption first")
            return None
        self.logit_mask = self.damat_comp.forward(self.task_adapted[0], self.task_adapted[1], self.s_mask)
        return self.logit_mask

    def threshold(self, method=None):
        if self.logit_mask is None:
            print("error, calculate logit mask first (do forward pass)")
        if method is None:
            method = self.thresh_method
        self.thresh = segutils.calcthresh(self.logit_mask, self.s_mask, method)
        self.pred_mask = (self.logit_mask > self.thresh).float()
        return self.thresh, self.pred_mask

    def postprocess(self):
        if self.post_proc_method == 'off':
            apply = False
        elif self.post_proc_method == 'always':
            apply = True
        elif self.post_proc_method == 'dynamic':
            apply = crfutils.crf_is_good(self)
        else:
            apply = False
            print(f'Unknown postproc method: {self.post_proc_method=}')
        return crfutils.apply_crf(self.q_img, self.logit_mask, segutils.thresh_fn(self.thresh_method)).to(self.device) if apply else self.pred_mask

    # this method calls above components sequentially
    def forward(self):
        self.taskAdapt()

        self.logit_mask = self.compare_feats()

        self.thresh, self.pred_mask = self.threshold()

        self.pred_mask = self.postprocess()

        return self.logit_mask, self.pred_mask

    def dice_metrics(self, pred, gt):
        smooth = 1.
        num = pred.shape[0]
        m1 = pred.view(num, -1)  # Flatten
        m2 = gt.view(num, -1)  # Flatten
        intersection = (m1 * m2).sum()
        return (2. * intersection + smooth) / (m1.sum() + m2.sum() + smooth)

    def hd95_metrics(self,pred_mask,gt_mask,spacing=None):
        pred_pts = torch.nonzero(pred_mask, as_tuple=False).float()
        gt_pts = torch.nonzero(gt_mask, as_tuple=False).float()

        if pred_pts.numel() == 0 or gt_pts.numel() == 0:
            return float('nan')

        if spacing is not None:
            spacing = torch.tensor(spacing, device=pred_pts.device)
            pred_pts *= spacing
            gt_pts *= spacing

        # 计算两组点之间的距离矩阵
        dists_1 = torch.cdist(pred_pts.unsqueeze(0), gt_pts.unsqueeze(0), p=2)[0]
        dists_2 = dists_1.T  # 对称

        # 每个点到最近点的距离
        min_dist_1 = dists_1.min(dim=1)[0]
        min_dist_2 = dists_2.min(dim=1)[0]

        # 取95%分位数
        hd95_1 = torch.quantile(min_dist_1, 0.95)
        hd95_2 = torch.quantile(min_dist_2, 0.95)

        # print("hd95_1:", hd95_1)
        # print("torch.max(hd95_1, hd95_2).item():", torch.max(hd95_1, hd95_2).item())
        return torch.max(hd95_1, hd95_2).item()

    def calc_metrics(self):
        # assert torch.logical_or(self.logit_mask<0, self.logit_mask>1).sum()==0, display(tensor_table(logit_mask=self.logit_mask))
        self.area_inter, self.area_union = Evaluator.classify_prediction(self.pred_mask, self.batch)
        self.fgratio_pred = self.pred_mask.float().mean()
        self.fgratio_gt = self.batch['query_mask'].float().mean()
        self.dice = self.dice_metrics(self.pred_mask, self.batch['query_mask'])
        self.hd95 = self.hd95_metrics(self.pred_mask, self.batch['query_mask'],spacing=[0.1])
        # print("dice:", )
        return self.area_inter[1] / self.area_union[1] , self.dice, self.hd95# fg-iou

    def plots(self):
        # display(pilImageRow(norm(self.logit_mask[0]), (self.logit_mask[0] > self.thresh).float(), self.pred_mask,
        #                     self.batch['query_mask'][:1], norm(self.q_img[0]), norm(self.s_img[0, 0])))
        # display(segutils.tensor_table(probs=self.logit_mask))

        print('s_mask.mean, pred_mask.mean, thresh:', self.s_mask.mean().item(), self.logit_mask.mean().item(),
              self.thresh.item())


class AverageMeterWrapper:
    def __init__(self, dataloader, device='cpu', initlogger=True):
        if initlogger: Logger.initialize(args, training=False)
        self.average_meter = AverageMeter(dataloader.dataset, device)
        self.device = device
        self.dataloader = dataloader
        self.write_batch_idx = 50

    def update(self, sseval):
        self.average_meter.update(sseval.area_inter, sseval.area_union, torch.tensor(sseval.class_id).to(self.device),
                                  loss=None,dice=sseval.dice,hd95=sseval.hd95)

    def update_manual(self, area_inter, area_union, class_id):
        if isinstance(class_id, int): class_id = torch.tensor(class_id).to(self.device)
        self.average_meter.update(area_inter, area_union, class_id, loss=None)

    def write(self, i):
        self.average_meter.write_process(i, len(self.dataloader), 0, self.write_batch_idx)

