import torch
import torch.nn as nn
from .info_fuse_layer import *


def random_sample(prob, sampling_num):
    batch_size, channels, h, w = prob.shape
    temp=prob.view(batch_size * channels, -1) + 1e-8

    return torch.multinomial(temp, sampling_num, replacement=True)

finetune_wo_infodrop=False


class InfoDropout(nn.Module):
    
    _type_mapping={
        "direct": DirectFuseLayer,
        "hard": HardFuseLayer,
        "hard_multi":HardMultiFuseLayer,
        "res_hard": ResHardFuseLayer,
        "res_hard_multi": ResHardMultiFuseLayer,
        "soft": SoftFuseLayer,
        "soft_multi": SoftMultiFuseLayer,
        "res_soft": ResSoftFuseLayer,
        "res_soft_multi": ResSoftMultiFuseLayer,
        "learnable": LearnableFuseLayer,
        "gate": GateFuseLayer,
    }
    
    def __init__(self, indim, outdim, kernel_size, stride=1, padding=0, patch_sampling_num=9,
                 dilation=1, groups=1, if_pool=False, pool_kernel_size=2, pool_stride=None,
                 pool_padding=0, pool_dilation=1,drop_rate = 0.1,temperature = 0.5,fuse_type='direct'):
        super(InfoDropout, self).__init__()
        if groups != 1:
            raise ValueError('InfoDropout only supports groups=1')

        self.indim = indim
        self.outdim = outdim
        self.if_pool = if_pool
        self.drop_rate = drop_rate
        self.temperature = temperature
        self.band_width = 1.0
        self.radius = 3

        self.patch_sampling_num = patch_sampling_num

        self.all_one_conv_indim_wise = nn.Conv2d(self.patch_sampling_num, self.patch_sampling_num,
                                                 kernel_size=kernel_size, stride=stride, padding=0, dilation=dilation,
                                                 groups=self.patch_sampling_num, bias=False)
        # self.all_one_conv_indim_wise.weight.data = torch.ones_like(self.all_one_conv_indim_wise.weight, dtype=torch.float)
        # self.all_one_conv_indim_wise.weight.requires_grad = False

        self.all_one_conv_radius_wise = nn.Conv2d(self.patch_sampling_num, outdim, kernel_size=1, padding=0, bias=False)
        # self.all_one_conv_radius_wise.weight.data = torch.ones_like(self.all_one_conv_radius_wise.weight, dtype=torch.float)
        # self.all_one_conv_radius_wise.weight.requires_grad = False
        

        if if_pool:
            self.pool = nn.MaxPool2d(pool_kernel_size, pool_stride, pool_padding, pool_dilation)

        self.padder = nn.ConstantPad2d((padding + self.radius, padding + self.radius + 1,
                                         padding + self.radius, padding + self.radius + 1), 0)   
        assert fuse_type in self._type_mapping.keys()
        self.fuse_type=fuse_type
        fuse_cls=self._type_mapping.get(self.fuse_type)
        self.fuse_layer=fuse_cls()
        
        
           

    def init_weights(self):
        self.all_one_conv_indim_wise.weight.data = torch.ones_like(self.all_one_conv_indim_wise.weight, dtype=torch.float)
        self.all_one_conv_indim_wise.weight.requires_grad = False

        self.all_one_conv_radius_wise.weight.data = torch.ones_like(self.all_one_conv_radius_wise.weight, dtype=torch.float)
        self.all_one_conv_radius_wise.weight.requires_grad = False


    def forward(self, x_old, x):
        device=x_old.device

        if finetune_wo_infodrop:
            return x

        with torch.no_grad():
            distances = []
            padded_x_old = self.padder(x_old)
            sampled_i = torch.randint(-self.radius, self.radius + 1, size=(self.patch_sampling_num,)).tolist()
            sampled_j = torch.randint(-self.radius, self.radius + 1, size=(self.patch_sampling_num,)).tolist()
            for i, j in zip(sampled_i, sampled_j):
                tmp = padded_x_old[:, :, self.radius: -self.radius - 1, self.radius: -self.radius - 1] - \
                      padded_x_old[:, :, self.radius + i: -self.radius - 1 + i,
                      self.radius + j: -self.radius - 1 + j]
                distances.append(tmp.clone())
            distance = torch.cat(distances, dim=1)
            batch_size, _, h_dis, w_dis = distance.shape
            
            distance = (distance**2).view(-1, self.indim, h_dis, w_dis).sum(dim=1).view(batch_size, -1, h_dis, w_dis)
            

            distance = self.all_one_conv_indim_wise(distance)
            
           
            distance = torch.exp(
                -distance / distance.mean() / 2 / self.band_width ** 2)  # using mean of distance to normalize
            
            prob = (self.all_one_conv_radius_wise(distance) / self.patch_sampling_num) ** (1 / self.temperature)

            if self.if_pool:
                prob = -self.pool(-prob)  # min pooling of probability
            prob /= prob.sum(dim=(-2, -1), keepdim=True)


            batch_size, channels, h, w = x.shape

            random_choice = random_sample(prob, sampling_num=int(self.drop_rate * h * w))

            random_mask = torch.ones((batch_size * channels, h * w), device=device)
            random_mask[torch.arange(batch_size * channels, device=device).view(-1, 1), random_choice] = 0

        out=self.fuse_layer(x,random_mask.view(x.shape))
        return out