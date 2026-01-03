from core import runner
import torch
import argparse

def parse_opts():
    r"""arguments"""
    parser = argparse.ArgumentParser(description='Backbone is more important: A New Perspective on Source-free Cross-Domain Few-Shot Segmentation')

    parser.add_argument('--benchmark', type=str, default='brats2020',
                        choices=['africa', 'africa_et', 'africa_tc','africa_wt',
                                 'brats2020','brats2020_et','brats2020_tc', 'brats2020_wt',
                                 'brats2021','brats2021_et','brats2021_tc', 'brats2021_wt',])
    parser.add_argument('--datapath', type=str, default=r"E:\\LL\\CDFSSDataSet\\Target domains")
    parser.add_argument('--nshot', type=int, default=25, choices=[1,5])
    parser.add_argument('--adapt-to', type=str, default='first-episode', choices=['first-episode', 'every-episode'])
    # postprocessing前处理 我们先用off整体测一下 然后使用dynamic进行进一步测试
    parser.add_argument('--postprocessing', type=str, default='off', choices=['off', 'dynamic', 'always'])
    parser.add_argument('--logpath', type=str, default='./logs')
    parser.add_argument('--verbosity', type=int, default=0)
    parser.add_argument('--backbone', type=str, default='resnet50', choices=['vgg16', 'sam', 'dinov2','resnet50'])

    args = parser.parse_args()
    return args


if __name__ == '__main__':
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    args = parse_opts()
    runner.set_args(args)

    dataloader = runner.makeDataloader()
    config = runner.makeConfig()
    config.featext.fit_every_episode = args.adapt_to == 'every-episode'
    feat_maker = runner.makeFeatureMaker(dataloader.dataset, config, device=device)
    average_meter = runner.AverageMeterWrapper(dataloader, device)

    print(len(dataloader))
    for idx, batch in enumerate(dataloader):
        sseval = runner.SingleSampleEval(batch, feat_maker)
        sseval.post_proc_method = args.postprocessing
        sseval.forward()
        sseval.calc_metrics()
        average_meter.update(sseval)
        average_meter.write(idx)
    print('Result m|FB:', average_meter.average_meter.compute_iou())