from functools import reduce
from operator import add
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import resnet
from .segment_anything import sam_model_registry
from .dinov2.dinov2.hub.backbones import dinov2_vitb14
from torchvision.models import vgg
class Backbone(nn.Module):

    def __init__(self, typestr):
        super(Backbone, self).__init__()

        self.backbone = typestr
        # feature extractor initialization
        if typestr == 'resnet50':
            self.feature_extractor = resnet.resnet50(weights=resnet.ResNet50_Weights.DEFAULT)
            self.feat_channels = [256, 512, 1024, 2048]
            self.nlayers = [3, 4, 6, 3]
            self.feat_ids = list(range(0, 17))
        elif typestr == 'vgg16':
            self.feature_extractor = vgg.vgg16(weights=vgg.VGG16_Weights.DEFAULT)
            self.feat_channels = [512]
            self.nlayers = [2, 2, 3, 3, 3, 1]
            self.feat_ids = [17, 19, 21, 24, 26, 28, 30]
        elif typestr == 'sam':
            model_type = "vit_b"
            sam_pretrained_path = "./pretrained_model/sam_vit_b_01ec64.pth"
            self.feature_extractor = sam_model_registry[model_type](checkpoint=sam_pretrained_path).eval()
            self.feat_channels = [768,256]
            self.nlayers = [12,1]
            self.feat_ids = list(range(0, 13))
        elif typestr == 'dinov2':
            self.feature_extractor = dinov2_vitb14().eval()
            self.feat_channels = [768]
            self.nlayers = [13]
            self.feat_ids = list(range(0, 12))
            torch.hub.load_state_dict_from_url("https://dl.fbaipublicfiles.com/dinov2/dinov2_vitl14/dinov2_vitl14_pretrain.pth", map_location="cpu")
        else:
            raise Exception('Unavailable backbone: %s' % typestr)
        self.feature_extractor.eval()

        # define model
        self.lids = reduce(add, [[i + 1] * x for i, x in enumerate(self.nlayers)])
        self.stack_ids = torch.tensor(self.lids).bincount()[-4:].cumsum(dim=0)

        self.cross_entropy_loss = nn.CrossEntropyLoss()

    def extract_feats_vgg(self,img):
        r""" Extract intermediate features from VGG """
        feats = []
        feat = img

        vgg = self.feature_extractor
        for lid, module in enumerate(vgg.features):
            feat = module(feat)
            if lid in self.feat_ids:
                feats.append(feat.clone())
                # print("feat.shape:",feat.shape)
        return feats

    def extract_feats(self, img):
        r""" Extract input image features """
        feats = []
        bottleneck_ids = reduce(add, list(map(lambda x: list(range(x)), self.nlayers)))
        # Layer 0
        feat = self.feature_extractor.conv1.forward(img)
        feat = self.feature_extractor.bn1.forward(feat)
        feat = self.feature_extractor.relu.forward(feat)
        feat = self.feature_extractor.maxpool.forward(feat)

        # Layer 1-4
        for hid, (bid, lid) in enumerate(zip(bottleneck_ids, self.lids)):
            res = feat
            feat = self.feature_extractor.__getattr__('layer%d' % lid)[bid].conv1.forward(feat)
            feat = self.feature_extractor.__getattr__('layer%d' % lid)[bid].bn1.forward(feat)
            feat = self.feature_extractor.__getattr__('layer%d' % lid)[bid].relu.forward(feat)
            feat = self.feature_extractor.__getattr__('layer%d' % lid)[bid].conv2.forward(feat)
            feat = self.feature_extractor.__getattr__('layer%d' % lid)[bid].bn2.forward(feat)
            feat = self.feature_extractor.__getattr__('layer%d' % lid)[bid].relu.forward(feat)
            feat = self.feature_extractor.__getattr__('layer%d' % lid)[bid].conv3.forward(feat)
            feat = self.feature_extractor.__getattr__('layer%d' % lid)[bid].bn3.forward(feat)

            if bid == 0:
                res = self.feature_extractor.__getattr__('layer%d' % lid)[bid].downsample.forward(res)

            feat += res

            if hid + 1 in self.feat_ids:
                feats.append(feat.clone())

            feat = self.feature_extractor.__getattr__('layer%d' % lid)[bid].relu.forward(feat)

        return feats

    def extract_feats_sam(self, img):
        r""" Extract input image features """
        assert (img.shape[-1]==1024 and img.shape[-2]==1024),"image's shape must be as 1024*1024"
        if img.shape[0] == 10:
            img_x1 = img[0:5,:,:,:]
            img_x2 = img[5:10, :, :, :]
            image_embeding1,image_embedings1 = self.feature_extractor.image_encoder(img_x1)
            image_embeding2, image_embedings2 = self.feature_extractor.image_encoder(img_x2)
            image_embeddings = []
            for i in range(len(image_embedings1)):
                image_embeddings.append(torch.cat((image_embedings1[i], image_embedings2[i]), dim=0))
        else:
            image_embedding,image_embeddings = self.feature_extractor.image_encoder(img)

        return image_embeddings

    def extract_feats_dinov2(self, img):
        r""" Extract input image features """
        assert (img.shape[-1]==560 and img.shape[-2]==560),"image's shape must be as 560*560"

        if img.shape[0] == 10:
            img_x1 = img[0:5,:,:,:]
            img_x2 = img[5:10, :, :, :]
            feature1 = self.feature_extractor.forward_features(img_x1)['xs']
            feature2 = self.feature_extractor.forward_features(img_x2)['xs']
            features = []
            for i in range(len(feature1)):
                temp = torch.cat((feature1[i].permute(0, 2, 1), feature2[i].permute(0, 2, 1)), dim=0)
                bsz, c, x = temp.shape
                temp = temp.view(bsz, c, 40, 40)
                features.append(temp)

        else:
            features = self.feature_extractor.forward_features(img)['xs']
            for i in range(len(features)):
                bsz,x,c = features[i].shape
                features[i] = features[i].permute(0, 2, 1).view(bsz,c,40,40)

        # for i in range(len(features)):
        #     print("features[i].shape:",features[i].shape)

        return features

