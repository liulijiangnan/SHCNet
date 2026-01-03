r""" Dataloader builder for few-shot semantic segmentation dataset  """
from torch.utils.data.distributed import DistributedSampler as Sampler
from torch.utils.data import DataLoader
from torchvision import transforms

from data.pascal import DatasetPASCAL
from data.isic import DatasetISIC
from data.lung import DatasetLung
from data.kvasir import DatasetKvasir
from data.wbc import DatasetWBC
from data.tcia import DatasetTCIA
from data.africa import DatasetAfrica
from data.africa_et import DatasetAfricaET
from data.africa_tc import DatasetAfricaTC
from data.africa_wt import DatasetAfricaWT
from data.braTs2020 import DatasetBraTS2020
from data.braTs2020_et import DatasetBraTS2020ET
from data.braTs2020_wt import DatasetBraTS2020WT
from data.braTs2020_tc import DatasetBraTS2020TC
from data.braTs2021 import DatasetBraTS2021
from data.braTs2021_et import DatasetBraTS2021ET
from data.braTs2021_wt import DatasetBraTS2021WT
from data.braTs2021_tc import DatasetBraTS2021TC

class FSSDataset:

    @classmethod
    def initialize(cls, img_size, datapath):

        cls.datasets = {
            'pascal': DatasetPASCAL,
            'isic': DatasetISIC,
            'lung': DatasetLung,
            'kvasir':DatasetKvasir,
            'wbc':DatasetWBC,
            'tcia':DatasetTCIA,
            'africa':DatasetAfrica,
            'africa_et':DatasetAfricaET,
            'africa_tc':DatasetAfricaTC,
            'africa_wt':DatasetAfricaWT,
            'brats2020':DatasetBraTS2020,
            'brats2020_et': DatasetBraTS2020ET,
            'brats2020_tc': DatasetBraTS2020TC,
            'brats2020_wt': DatasetBraTS2020WT,

            'brats2021': DatasetBraTS2021,
            'brats2021_et': DatasetBraTS2021ET,
            'brats2021_tc': DatasetBraTS2021TC,
            'brats2021_wt': DatasetBraTS2021WT

        }

        cls.img_mean = [0.485, 0.456, 0.406]
        cls.img_std = [0.229, 0.224, 0.225]
        cls.datapath = datapath

        cls.transform = transforms.Compose([transforms.Resize(size=(img_size, img_size)),
                                            transforms.ToTensor(),
                                            transforms.Normalize(cls.img_mean, cls.img_std)])

    @classmethod
    def build_dataloader(cls, benchmark, bsz, nworker, fold, split, shot=1):
        nworker = nworker if split == 'trn' else 0

        dataset = cls.datasets[benchmark](cls.datapath, fold=fold,
                                          transform=cls.transform,
                                          split=split, shot=shot)
        # Force randomness during training for diverse episode combinations
        # Freeze randomness during testing for reproducibility
        #train_sampler = Sampler(dataset) if split == 'trn' else None
        dataloader = DataLoader(dataset, batch_size=bsz, shuffle=split=='trn', num_workers=nworker,
                                pin_memory=True)

        return dataloader
