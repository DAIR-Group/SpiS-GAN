# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT
import functools
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.ops import deform_conv2d
from torch.nn.utils import spectral_norm
from timm.layers import DropPath, trunc_normal_
import numpy as np
from . import BigGAN_layers as layers
from networks.utils import init_weights, _len2mask, make_one_hot

class ModulatedSpiralFC(nn.Module):
    def __init__(self, embed_dim, kernel_size=3, groups=1, bias=True):
        super().__init__()
        if embed_dim % groups != 0:
            raise ValueError(f'embed_dim ({embed_dim}) must be divisible by groups ({groups})')
        self.embed_dim = embed_dim
        self.groups = groups
        self.weight = nn.Parameter(torch.empty(embed_dim, embed_dim // groups, 1, 1))
        self.bias = nn.Parameter(torch.empty(embed_dim)) if bias else None
        self.register_buffer('offset', self._gen_elliptical_spiral_offset())
        
        self._reset_parameters()
    
    def _reset_parameters(self):
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))
        if self.bias is not None:
            fan_in, _ = nn.init._calculate_fan_in_and_fan_out(self.weight)
            bound = 1 / math.sqrt(fan_in)
            nn.init.uniform_(self.bias, -bound, bound)
    
    def _gen_elliptical_spiral_offset(self, base_ch=64.0):
        offset = torch.zeros(1, self.embed_dim * 2, 1, 1)
        k = 2
        scale_factor = base_ch / float(max(self.embed_dim, 1))
        Rx_layer = max(16.0 * scale_factor, 2.0)
        Ry_layer = max(5.0 * scale_factor, 1.0) #FOR 32PIXEL
        #Rx_layer = max(32.0 * scale_factor, 2.0)
	    #Ry_layer = max(24.0 * scale_factor, 1.0) FOR 64PIXEL
        num_per_part = self.embed_dim // k
        
        for part in range(k):
            for i in range(num_per_part):
                idx = part * num_per_part + i
                if idx >= self.embed_dim: break
                
                if i <= num_per_part // 2: 
                    ratio = i / (num_per_part // 2) 
                else: 
                    ratio = (num_per_part - i) / (num_per_part // 2)
                
                radius_x = ratio * Rx_layer
                radius_y = ratio * Ry_layer
                angle = math.pi * i / 16
                
                offset[0, 2 * idx + 0, 0, 0] = round(radius_y * math.sin(angle))
                offset[0, 2 * idx + 1, 0, 0] = round(radius_x * math.cos(angle))
        return offset
    
    def forward(self, x):
        b, c, h, w = x.shape
        offset = self.offset.expand(b, -1, h, w)
        out = deform_conv2d(x, offset, self.weight, self.bias, stride=1, padding=0, dilation=1)
        return out

class SpectralGating(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.complex_weight = nn.Parameter(torch.randn(dim, 2, dtype=torch.float32) * 0.02)

    def forward(self, x):
        B, C, H, W = x.shape
        x_fft = torch.fft.rfft2(x, norm='ortho')
        weight = torch.view_as_complex(self.complex_weight) 
        weight = weight.view(1, C, 1, 1) 
        
        x_fft = x_fft * weight
        x_out = torch.fft.irfft2(x_fft, s=(H, W), norm='ortho')
        
        return x_out


class StarSpiralBlock(nn.Module):
    def __init__(self, dim, which_bn, which_conv, mlp_ratio=3.0, 
                 drop_path=0., activation=None):
        super().__init__()
        self.dwconv1_h = which_conv(dim, dim, kernel_size=(1, 7), padding=(0, 3), groups=dim)
        self.dwconv1_v = which_conv(dim, dim, kernel_size=(7, 1), padding=(3, 0), groups=dim)
        
        self.bn1 = which_bn(dim) if which_bn else nn.BatchNorm2d(dim)
        hidden_dim = int(dim * mlp_ratio)
        
        self.f1 = ModulatedSpiralFC(embed_dim=dim)      
        self.f1_spectral = SpectralGating(dim)          
        
        self.f2 = which_conv(dim, hidden_dim, kernel_size=1, bias=False)  
        
        self.proj_star = which_conv(dim, hidden_dim, kernel_size=1, bias=False)
        self.g = which_conv(hidden_dim, dim, kernel_size=1)
        self.bn_g = which_bn(dim) if which_bn else nn.BatchNorm2d(dim)
        self.dwconv2_h = which_conv(dim, dim, kernel_size=(1, 7), padding=(0, 3), groups=dim)
        self.dwconv2_v = which_conv(dim, dim, kernel_size=(7, 1), padding=(3, 0), groups=dim)
        
        self.act = activation if activation else nn.ReLU6()
        self.drop_path = DropPath(drop_path) if drop_path > 0. else nn.Identity()
        
        self.apply(self._init_weights)
    
    def _init_weights(self, m):
        if isinstance(m, (nn.Conv2d, nn.Linear)):
            nn.init.kaiming_normal_(m.weight, mode='fan_out')
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.BatchNorm2d):
            nn.init.constant_(m.weight, 1)
            nn.init.constant_(m.bias, 0)
    
    def forward(self, x, y):
        residual = x
        out_conv1 = self.dwconv1_h(x) + self.dwconv1_v(x)
        x = self.bn1(out_conv1, y)

        x_spiral = self.f1(x)
        x_spectral = self.f1_spectral(x)
        
        x1 = self.proj_star(x_spiral + x_spectral)
        x2 = self.f2(x)
        
        # Element-wise multiplication computes high-order, non-linear feature interactions
        x_star = self.act(x1) * x2
        x = self.bn_g(self.g(x_star), y)
        x = self.dwconv2_h(x) + self.dwconv2_v(x)
        
        if x.shape != residual.shape:
            x = F.interpolate(x, size=residual.shape[2:], mode='bilinear', align_corners=False)
        
        return residual + self.drop_path(x)

class StarSpiralGBlock(nn.Module):
    def __init__(self, in_channels, out_channels,
                 which_conv1=nn.Conv2d, which_conv2=nn.Conv2d, which_bn=layers.bn, activation=None,
                 upsample=None, mlp_ratio=4., drop_rate=0., drop_path=0.):
        super(StarSpiralGBlock, self).__init__()
        
        self.in_channels, self.out_channels = in_channels, out_channels
        self.activation = activation
        self.upsample = upsample

        self.star_spiral1 = StarSpiralBlock(
            dim=in_channels,
            which_bn=which_bn,
            which_conv=which_conv1,
            mlp_ratio=3.0,
            drop_path=drop_path,
            activation=activation
        )
        
        self.star_spiral2 = StarSpiralBlock(
            dim=out_channels,  
            which_bn=which_bn,
            which_conv=which_conv2,
            mlp_ratio=3.0,
            drop_path=drop_path,
            activation=activation
        )
        
        self.conv1 = which_conv1(in_channels, out_channels)
        self.conv2 = which_conv2(out_channels, out_channels)
        
        self.learnable_sc = in_channels != out_channels or upsample
        if self.learnable_sc:
            self.conv_sc = which_conv1(in_channels, out_channels, kernel_size=1, padding=0)
        
        self.bn1 = which_bn(in_channels)
        self.bn2 = which_bn(out_channels)
        
        # Initialize network weights
        self.apply(self._init_weights)
    
    def _init_weights(self, m):
        if isinstance(m, (nn.Conv2d, nn.Linear)):
            nn.init.kaiming_normal_(m.weight, mode='fan_out')
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.BatchNorm2d):
            nn.init.constant_(m.weight, 1)
            nn.init.constant_(m.bias, 0)
    
    def forward(self, x, y):
        residual = x
        
        x = self.activation(self.bn1(x, y))
        
        x = self.star_spiral1(x, y)
        
        if self.upsample:
            x = self.upsample(x)
            residual = self.upsample(residual)
        
        h = self.conv1(x)
        h = self.activation(self.bn2(h, y))
        
        h = self.star_spiral2(h, y)
        
        h = self.conv2(h)
        
        if self.learnable_sc:
            residual = self.conv_sc(residual)
        
        return h + residual

# Architectures for G
# Attention is passed in in the format '32_64' to mean applying an attention
# block at both resolution 32x32 and 64x64. Just '64' will apply at 64x64.
def G_arch(ch=64, attention='64', ksize='333333', dilation='111111'):
    arch = {}


    arch[32] = {'in_channels': [ch * item for item in [4, 2, 1]],
                'out_channels': [ch * item for item in [2, 1, 1]],
                'upsample': [(2,1), (2,2), (2,2)],
                'resolution': [8, 16, 16],
                'attention': {2 ** i: (2 ** i in [int(item) for item in attention.split('_')])
                                    for i in range(3, 6)},
                }
    arch[64] = {'in_channels': [ch * item for item in [8, 4, 2, 1]],
                'out_channels': [ch * item for item in [4, 2, 1, 1]],
                'upsample': [(2,1), (2,2), (2,2), (2,2)],
                'resolution': [8, 16, 32, 64],
                'attention': {2 ** i: (2 ** i in [int(item) for item in attention.split('_')])
                              for i in range(2, 7)}}

    return arch

class Generator(nn.Module):
    def __init__(self, G_ch=64, style_dim=128, bottom_width=4, bottom_height=4, resolution=128,
                 G_kernel_size=3, G_attn='64', n_class=1000,
                 num_G_SVs=1, num_G_SV_itrs=1,
                 G_shared=True, shared_dim=0, no_hier=False,
                 cross_replica=False, mybn=False,
                 G_activation=nn.ReLU(inplace=False),
                 BN_eps=1e-5, SN_eps=1e-12, G_fp16=False,
                 init='ortho', G_param='SN', norm_style='bn', bn_linear='embed', input_nc=3,
                 one_hot=False, first_layer=False, one_hot_k=1):
        super(Generator, self).__init__()
        dim_z = style_dim
        self.name = 'G'
        
        self.first_layer = first_layer
        
        self.one_hot = one_hot
        self.one_hot_k = one_hot_k
        
        self.ch = G_ch
        self.dim_z = dim_z
        self.bottom_width = bottom_width
        self.bottom_height = bottom_height
        
        self.resolution = resolution
        self.kernel_size = G_kernel_size
        self.attention = G_attn
        
        self.n_classes = n_class
        
        self.G_shared = G_shared
        self.shared_dim = shared_dim if shared_dim > 0 else dim_z
        
        self.hier = not no_hier
        
        self.cross_replica = cross_replica
        self.mybn = mybn
        self.activation = G_activation
        self.init = init
        self.G_param = G_param
        self.norm_style = norm_style
        self.BN_eps = BN_eps
        self.SN_eps = SN_eps
        self.fp16 = G_fp16
        
        self.arch = G_arch(self.ch, self.attention)[resolution]
        self.bn_linear = bn_linear

        if self.hier:
            self.num_slots = len(self.arch['in_channels']) + 1
            self.z_chunk_size = (self.dim_z // self.num_slots)
            self.dim_z = self.z_chunk_size * self.num_slots
        else:
            self.num_slots = 1
            self.z_chunk_size = 0

        if self.G_param == 'SN':
            self.which_conv = functools.partial(layers.SNConv2d,
                                                kernel_size=3, padding=1,
                                                num_svs=num_G_SVs, num_itrs=num_G_SV_itrs,
                                                eps=self.SN_eps)
            self.which_linear = functools.partial(layers.SNLinear,
                                                  num_svs=num_G_SVs, num_itrs=num_G_SV_itrs,
                                                  eps=self.SN_eps)
        else:
            self.which_conv = functools.partial(nn.Conv2d, kernel_size=3, padding=1)
            self.which_linear = nn.Linear

        if one_hot:
            self.which_embedding = functools.partial(layers.SNLinear,
                                                     num_svs=num_G_SVs, num_itrs=num_G_SV_itrs,
                                                     eps=self.SN_eps)
        else:
            self.which_embedding = nn.Embedding

        bn_linear = (functools.partial(self.which_linear, bias=False) if self.G_shared
                     else self.which_embedding)
        if self.bn_linear=='SN':
            bn_linear = functools.partial(self.which_linear, bias=False)
            
        if self.G_shared:
            input_size = self.shared_dim + self.z_chunk_size
        elif self.hier:
            if self.first_layer:
                input_size = self.z_chunk_size
            else:
                input_size = self.n_classes + self.z_chunk_size
            self.which_bn = functools.partial(layers.ccbn,
                                              which_linear=bn_linear,
                                              cross_replica=self.cross_replica,
                                              mybn=self.mybn,
                                              input_size=input_size,
                                              norm_style=self.norm_style,
                                              eps=self.BN_eps)
        else:
            input_size = self.n_classes
            self.which_bn = functools.partial(layers.bn,
                                              cross_replica=self.cross_replica,
                                              mybn=self.mybn,
                                              eps=self.BN_eps)

        self.shared = (self.which_embedding(self.n_classes, self.shared_dim) if G_shared
                       else layers.identity())

        if self.first_layer:
            if self.one_hot:
                self.linear = self.which_linear(self.dim_z // self.num_slots + self.n_classes,
                                        self.arch['in_channels'][0] * (self.bottom_width * self.bottom_height))
            else:
                self.linear = self.which_linear(self.dim_z // self.num_slots + 1,
                                                self.arch['in_channels'][0] * (self.bottom_width * self.bottom_height))
            if self.one_hot_k==1:
                self.linear = self.which_linear((self.dim_z // self.num_slots) * self.n_classes,
                                        self.arch['in_channels'][0] * (self.bottom_width * self.bottom_height))
            if self.one_hot_k>1:
                self.linear = self.which_linear(self.dim_z // self.num_slots + self.n_classes*self.one_hot_k,
                                        self.arch['in_channels'][0] * (self.bottom_width * self.bottom_height))
            if self.one_hot_k == 0:
                self.linear = self.which_linear(self.n_classes,
                                                self.arch['in_channels'][0] * (self.bottom_width * self.bottom_height))

        else:
            self.linear = self.which_linear(self.dim_z // self.num_slots,
                                            self.arch['in_channels'][0] * (self.bottom_width * self.bottom_height))
                                            
        self.blocks = []
        for index in range(len(self.arch['out_channels'])):
            if 'kernel1' in self.arch.keys():
                padd1 = 1 if self.arch['kernel1'][index]>1 else 0
                padd2 = 1 if self.arch['kernel2'][index]>1 else 0
                conv1 = functools.partial(layers.SNConv2d,
                                                kernel_size=self.arch['kernel1'][index], padding=padd1,
                                                num_svs=num_G_SVs, num_itrs=num_G_SV_itrs,
                                                eps=self.SN_eps)
                conv2 = functools.partial(layers.SNConv2d,
                                                kernel_size=self.arch['kernel2'][index], padding=padd2,
                                                num_svs=num_G_SVs, num_itrs=num_G_SV_itrs,
                                                eps=self.SN_eps)
                self.blocks += [[StarSpiralGBlock(in_channels=self.arch['in_channels'][index],
                                               out_channels=self.arch['out_channels'][index],
                                               which_conv1=conv1,
                                               which_conv2=conv2,
                                               which_bn=self.which_bn,
                                               activation=self.activation,
                                               mlp_ratio=3.0,  
                                               drop_rate=0.1,
                                               drop_path=0.,
                                               upsample=(functools.partial(F.interpolate,
                                                                           scale_factor=self.arch['upsample'][index])
                                                         if index < len(self.arch['upsample']) else None))]]
            else:
                self.blocks += [[StarSpiralGBlock(in_channels=self.arch['in_channels'][index],
                                               out_channels=self.arch['out_channels'][index],
                                               which_conv1=self.which_conv,
                                               which_conv2=self.which_conv,
                                               which_bn=self.which_bn,
                                               activation=self.activation,
                                               mlp_ratio=3.0, 
                                               drop_rate=0.1,
                                               drop_path=0.,
                                               upsample=(functools.partial(F.interpolate, scale_factor=self.arch['upsample'][index])
                                                         if index < len(self.arch['upsample']) else None))]]

            if self.arch['attention'][self.arch['resolution'][index]]:
                print('Adding attention layer in G at resolution %d' % self.arch['resolution'][index])
                self.blocks[-1] += [layers.Attention(self.arch['out_channels'][index], self.which_conv)]

        self.blocks = nn.ModuleList([nn.ModuleList(block) for block in self.blocks])

        self.output_layer = nn.Sequential(layers.bn(self.arch['out_channels'][-1],
                                                    cross_replica=self.cross_replica,
                                                    mybn=self.mybn),
                                          self.activation,
                                          self.which_conv(self.arch['out_channels'][-1], input_nc))

        if self.init != 'none':
            self = init_weights(self, self.init)

    def forward(self, z, y, y_lens):

        if self.hier:
            zs = torch.split(z, self.z_chunk_size, 1)
            z = zs[0]
            if len(y.shape)<2:
                y = y.unsqueeze(1)
            if self.first_layer:
                ys = zs[1:]
            else:
                ys = [torch.cat([y.type(torch.float32), item], 1) for item in zs[1:]]
        else:
            ys = [y] * len(self.blocks)

        if self.first_layer:
            if self.one_hot:
                y = make_one_hot(y, y_lens, self.n_classes).float().to(y.device)

            if self.one_hot_k==1:
                z = z.unsqueeze(1).repeat(1, y.shape[1], y.shape[2]) * torch.repeat_interleave(y, z.shape[1], 2)
            elif self.one_hot_k>1:
                y = torch.repeat_interleave(y, self.one_hot_k, 2)
                z = torch.cat((z.unsqueeze(1).repeat(1, y.shape[1], 1), y), 2)
            elif self.one_hot_k == 0:
                z = y
            else:
                z = torch.cat((z.unsqueeze(1).repeat(1, y.shape[1], 1), y), 2)

        h = self.linear(z)

        if self.first_layer:
            h = h.view(h.size(0), h.shape[1] * self.bottom_width, self.bottom_height, -1)
            h = h.permute(0, 3, 2, 1)
        else:
            h = h.view(h.size(0), -1, self.bottom_width, self.bottom_height)

        for index, blocklist in enumerate(self.blocks):
            for block in blocklist:
                h = block(h, ys[index])

        output = torch.tanh(self.output_layer(h))

        if not self.training:
            out_lens = y_lens * output.size(-2) // 2
            mask = _len2mask(out_lens.int(), output.size(-1), torch.float32).to(z.device).detach()
            mask = mask.unsqueeze(1).unsqueeze(1)
            output = output * mask + (mask - 1)

        return output



# Discriminator architecture, same paradigm as G's above
def D_arch(ch=64, attention='64', input_nc=3, ksize='333333', dilation='111111'):
    arch = {}
    arch[32] = {'in_channels': [input_nc] + [ch * item for item in [1, 4, 8]],
                 'out_channels': [item * ch for item in [1, 4, 8, 8]],
                 'downsample': [True] * 3 + [False],
                 'resolution': [8, 4, 4, 4],
                 'attention': {2 ** i: 2 ** i in [int(item) for item in attention.split('_')]
                               for i in range(2, 5)}}
    arch[33] = {'in_channels': [input_nc] + [ch * item for item in [1, 1, 2, 2, 4, 4]],
                'out_channels': [item * ch for item in [1, 1, 2, 2, 4, 4, 4]],
                'downsample': [False, True, False, True, False, True, False],
                'resolution': [8, 8, 4, 4, 4, 4, 16],
                'attention': {2 ** i: 2 ** i in [int(item) for item in attention.split('_')]
                              for i in range(2, 9)}}
    arch[64] = {'in_channels': [input_nc] + [ch * item for item in [1, 2, 4]],
               'out_channels': [item * ch for item in [1, 2, 4, 4]],
               'downsample': [True] * 3 + [False],
               'resolution': [32, 16, 8, 8],
               'attention': {2 ** i: 2 ** i in [int(item) for item in attention.split('_')]
                               for i in range(2, 7)}}
    #FOR OPTIMAL RESULT AT 64PIXEL
    # arch[64] = {
    #      'in_channels': [input_nc] + [ch * item for item in [1, 2, 4, 8]], 
    #      'out_channels': [ch * item for item in [1, 2, 4, 8, 8]],          
    #      'downsample': [True] * 4 + [False],                               
    #      'resolution': [32, 16, 8, 4, 4],                                  
    #      'attention': {2 ** i: 2 ** i in [int(item) for item in attention.split('_')]
    #                    for i in range(2, 7)}
    return arch


class Discriminator(nn.Module):
    def __init__(self, D_ch=64, D_wide=True, resolution=128,
                 D_kernel_size=3, D_attn='64', n_class=1000,
                 num_D_SVs=1, num_D_SV_itrs=1, D_activation=nn.ReLU(inplace=False),
                 SN_eps=1e-12, output_dim=1, D_fp16=False,
                 init='ortho', D_param='SN', bn_linear='embed', input_nc=3, one_hot=False):
        super(Discriminator, self).__init__()
        self.name = 'D'
        # one_hot representation
        self.one_hot = one_hot
        # Width multiplier
        self.ch = D_ch
        # Use Wide D as in BigGAN and SA-GAN or skinny D as in SN-GAN?
        self.D_wide = D_wide
        # Resolution
        self.resolution = resolution
        # Kernel size
        self.kernel_size = D_kernel_size
        # Attention?
        self.attention = D_attn
        # Number of classes
        self.n_classes = n_class
        # Activation
        self.activation = D_activation
        # Initialization style
        self.init = init
        # Parameterization style
        self.D_param = D_param
        # Epsilon for Spectral Norm?
        self.SN_eps = SN_eps
        # Fp16?
        self.fp16 = D_fp16
        # Architecture
        self.arch = D_arch(self.ch, self.attention, input_nc)[resolution]

        # Which convs, batchnorms, and linear layers to use
        # No option to turn off SN in D right now
        if self.D_param == 'SN':
            self.which_conv = functools.partial(layers.SNConv2d,
                                                kernel_size=3, padding=1,
                                                num_svs=num_D_SVs, num_itrs=num_D_SV_itrs,
                                                eps=self.SN_eps)
            self.which_linear = functools.partial(layers.SNLinear,
                                                  num_svs=num_D_SVs, num_itrs=num_D_SV_itrs,
                                                  eps=self.SN_eps)
            self.which_embedding = functools.partial(layers.SNEmbedding,
                                                     num_svs=num_D_SVs, num_itrs=num_D_SV_itrs,
                                                     eps=self.SN_eps)
            if bn_linear=='SN':
                self.which_embedding = functools.partial(layers.SNLinear,
                                                         num_svs=num_D_SVs, num_itrs=num_D_SV_itrs,
                                                         eps=self.SN_eps)
        else:
            self.which_conv = functools.partial(nn.Conv2d, kernel_size=3, padding=1)
            self.which_linear = nn.Linear
            # We use a non-spectral-normed embedding here regardless;
            # For some reason applying SN to G's embedding seems to randomly cripple G
            self.which_embedding = nn.Embedding
        if one_hot:
            self.which_embedding = functools.partial(layers.SNLinear,
                                                         num_svs=num_D_SVs, num_itrs=num_D_SV_itrs,
                                                         eps=self.SN_eps)
        # Prepare model
        # self.blocks is a doubly-nested list of modules, the outer loop intended
        # to be over blocks at a given resolution (resblocks and/or self-attention)
        self.blocks = []
        for index in range(len(self.arch['out_channels'])):
            self.blocks += [[layers.DBlock(in_channels=self.arch['in_channels'][index],
                                           out_channels=self.arch['out_channels'][index],
                                           which_conv=self.which_conv,
                                           wide=self.D_wide,
                                           activation=self.activation,
                                           preactivation=(index > 0),
                                           downsample=(nn.AvgPool2d(2) if self.arch['downsample'][index] else None))]]
            # If attention on this block, attach it to the end
            if self.arch['attention'][self.arch['resolution'][index]]:
                print('Adding attention layer in D at resolution %d' % self.arch['resolution'][index])
                self.blocks[-1] += [layers.Attention(self.arch['out_channels'][index],
                                                     self.which_conv)]
        # Turn self.blocks into a ModuleList so that it's all properly registered.
        self.blocks = nn.ModuleList([nn.ModuleList(block) for block in self.blocks])
        # Linear output layer. The output dimension is typically 1, but may be
        # larger if we're e.g. turning this into a VAE with an inference output
        self.linear = self.which_linear(self.arch['out_channels'][-1], output_dim)
        # Embedding for projection discrimination
        self.embed = self.which_embedding(self.n_classes, self.arch['out_channels'][-1])

        # Initialize weights
        if self.init != 'none':
            self = init_weights(self, self.init)

    def forward(self, x, x_lens=None, y_lens=None, **kwargs):
        # print('Discriminator y:', y)
        # Stick x into h for cleaner for loops without flow control
        h = x
        # Loop over blocks
        for index, blocklist in enumerate(self.blocks):
            for block in blocklist:
                h = block(h)
        # Apply global sum pooling as in SN-GAN
        if x_lens is None:
            h = torch.sum(self.activation(h), [2, 3])
        else:
            h = self.activation(h)
            h_lens = x_lens * h.size(-1) // (x.size(-1) + 1e-8)
            mask = _len2mask(h_lens.int(), h.size(-1), torch.float32).to(x.device).detach()
            mask = mask.unsqueeze(1).unsqueeze(1)
            # print('h:{} mask:{}'.format(h.size(), mask.size()))
            # print(h_lens.data)
            h = torch.sum(h * mask, [2, 3])
            h = h / y_lens.unsqueeze(dim=-1)

        # Get initial class-unconditional output
        out = self.linear(h)

        return out

    def get_shared_features(self, x):
        # print('Discriminator y:', y)
        # Stick x into h for cleaner for loops without flow control
        h = x
        for index, blocklist in enumerate(self.blocks):
            for block in blocklist:
                h = block(h)
        return h


class ModulatedSpiralFCForDis(nn.Module):
    def __init__(self, embed_dim, kernel_size=3, groups=1, bias=True):
        super().__init__()
        if embed_dim % groups != 0:
            raise ValueError(f'embed_dim ({embed_dim}) must be divisible by groups ({groups})')

        self.embed_dim = embed_dim
        self.groups = groups
        
        self.weight = nn.Parameter(torch.empty(embed_dim, embed_dim // groups, 1, 1))
        self.bias = nn.Parameter(torch.empty(embed_dim)) if bias else None

        self.register_buffer('offset', self._gen_elliptical_spiral_offset())
        
        self._reset_parameters()
    
    def _reset_parameters(self):
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))
        if self.bias is not None:
            fan_in, _ = nn.init._calculate_fan_in_and_fan_out(self.weight)
            bound = 1 / math.sqrt(fan_in)
            nn.init.uniform_(self.bias, -bound, bound)
    
    def _gen_elliptical_spiral_offset(self, base_ch=64.0):

        offset = torch.zeros(1, self.embed_dim * 2, 1, 1)
        k = 2
        scale_factor = base_ch / float(max(self.embed_dim, 1))
        
        Rx_layer = max(16.0 * scale_factor, 2.0)
        Ry_layer = max(5.0 * scale_factor, 1.0)# FOR 32PIXEL
        #Rx_layer = max(32.0 * scale_factor, 2.0)
	    #Ry_layer = max(24.0 * scale_factor, 1.0) FOR 64PIXEL
        num_per_part = self.embed_dim // k
        
        for part in range(k):
            for i in range(num_per_part):
                idx = part * num_per_part + i
                if idx >= self.embed_dim: break
                
                if i <= num_per_part // 2: 
                    ratio = i / (num_per_part // 2) 
                else: 
                    ratio = (num_per_part - i) / (num_per_part // 2)
                
                radius_x = ratio * Rx_layer
                radius_y = ratio * Ry_layer
                angle = math.pi * i / 16
                
                offset[0, 2 * idx + 0, 0, 0] = round(radius_y * math.sin(angle))
                offset[0, 2 * idx + 1, 0, 0] = round(radius_x * math.cos(angle))
        return offset
    
    def forward(self, x):
        b, c, h, w = x.shape
        
        offset = self.offset.expand(b, -1, h, w)
        
        out = deform_conv2d(x, offset, self.weight, self.bias, stride=1, padding=0, dilation=1)
        return out


class SP_MLP(nn.Module):
    def __init__(self, dim,
                 num_D_SVs=1,
                 num_D_SV_itrs=1,
                 SN_eps=1e-12,
                 drop=0.0):
        super().__init__()

        self.dim = dim

        which_linear = functools.partial(
            layers.SNLinear,
            num_svs=num_D_SVs,
            num_itrs=num_D_SV_itrs,
            eps=SN_eps
        )

        self.fc_self = which_linear(dim, dim)

        self.fc_spiral = ModulatedSpiralFCForDis(
            embed_dim=dim,
            kernel_size=3,
            groups=1
        )

        self.fc_spectral = SpectralGating(dim)

        gate_hidden_dim = max(8, dim // 4)

        self.gate = nn.Sequential(
            which_linear(dim, gate_hidden_dim),
            nn.LayerNorm(gate_hidden_dim),
            nn.GELU(),
            which_linear(gate_hidden_dim, dim * 3)
        )

        self.proj = which_linear(dim, dim)

        self.proj_drop = nn.Dropout(drop)

    def forward(self, x):

        residual = x
        b, c, h, w = x.shape

        x_hwc = x.permute(0, 2, 3, 1)

        out_self = self.fc_self(x_hwc)

        out_spiral = self.fc_spiral(x).permute(0, 2, 3, 1)

        out_spectral = self.fc_spectral(x).permute(0, 2, 3, 1)

        ctx = out_spiral + out_self
        ctx = ctx.mean(dim=[1, 2])

        gates = self.gate(ctx).reshape(b, c, 3)

        gates = torch.sigmoid(gates).unsqueeze(1).unsqueeze(1)

        x_out = (
            (out_spiral * gates[..., 0]) +
            (out_self * gates[..., 1]) +
            (out_spectral * gates[..., 2])
        )

        x_out = self.proj_drop(self.proj(x_out))

        x_out = x_out.permute(0, 3, 1, 2)

        return residual + x_out


class SPDBlock(nn.Module):
    def __init__(self, in_channels, out_channels, which_conv=None, wide=True,
                 preactivation=False, activation=None, downsample=None):
        super(SPDBlock, self).__init__()
        
        self.sp_attn = SP_MLP(dim=in_channels)
        
        self.in_channels, self.out_channels = in_channels, out_channels
        self.hidden_channels = self.out_channels if wide else self.in_channels
        
        self.which_conv = which_conv
        self.preactivation = preactivation
        self.activation = activation
        self.downsample = downsample

        self.conv1 = self.which_conv(self.in_channels, self.hidden_channels)
        self.conv2 = self.which_conv(self.hidden_channels, self.out_channels)
        
        self.learnable_sc = True if (in_channels != out_channels) or downsample else False
        if self.learnable_sc:
            self.conv_sc = self.which_conv(in_channels, out_channels,
                                           kernel_size=1, padding=0)

    def shortcut(self, x):
        if self.preactivation:
            if self.learnable_sc: x = self.conv_sc(x)
            if self.downsample: x = self.downsample(x)
        else:
            if self.downsample: x = self.downsample(x)
            if self.learnable_sc: x = self.conv_sc(x)
        return x

    def forward(self, x):
        x_enhanced = self.sp_attn(x)
        if self.preactivation:
            h = self.activation(x_enhanced) 
        else:
            h = x_enhanced
            
        h = self.conv1(h)
        h = self.conv2(self.activation(h))
        
        if self.downsample:
            h = self.downsample(h)

        return h + self.shortcut(x)

class SPDiscriminator(nn.Module):
    def __init__(self, D_ch=64, D_wide=True, resolution=128,
                 D_kernel_size=3, D_attn='64', n_class=1000,
                 num_D_SVs=1, num_D_SV_itrs=1, D_activation=nn.ReLU(inplace=False),
                 SN_eps=1e-12, output_dim=1, D_fp16=False,
                 init='ortho', D_param='SN', bn_linear='embed', input_nc=3, one_hot=False):
        super(SPDiscriminator, self).__init__()
        self.name = 'D'
        
        # one_hot representation flag
        self.one_hot = one_hot
        # Channel capacity multiplier (determines network width)
        self.ch = D_ch
        # Architecture style: Wide (BigGAN/SA-GAN style) or Skinny (SN-GAN style)
        self.D_wide = D_wide
        # Expected input resolution
        self.resolution = resolution
        self.kernel_size = D_kernel_size
        self.attention = D_attn
        # Vocabulary size
        self.n_classes = n_class
        self.activation = D_activation
        self.init = init
        # Parameterization style (defaults to Spectral Normalization)
        self.D_param = D_param
        self.SN_eps = SN_eps
        self.fp16 = D_fp16
        
        # Retrieve layer configurations (channels, resolutions, downsampling rules)
        self.arch = D_arch(self.ch, self.attention, input_nc)[resolution]

        # Define fundamental operations with Spectral Normalization to enforce Lipschitz continuity
        if self.D_param == 'SN':
            self.which_conv = functools.partial(layers.SNConv2d,
                                                kernel_size=3, padding=1,
                                                num_svs=num_D_SVs, num_itrs=num_D_SV_itrs,
                                                eps=self.SN_eps)
            self.which_linear = functools.partial(layers.SNLinear,
                                                  num_svs=num_D_SVs, num_itrs=num_D_SV_itrs,
                                                  eps=self.SN_eps)
            self.which_embedding = functools.partial(layers.SNEmbedding,
                                                     num_svs=num_D_SVs, num_itrs=num_D_SV_itrs,
                                                     eps=self.SN_eps)
            if bn_linear=='SN':
                self.which_embedding = functools.partial(layers.SNLinear,
                                                         num_svs=num_D_SVs, num_itrs=num_D_SV_itrs,
                                                         eps=self.SN_eps)
        else:
            self.which_conv = functools.partial(nn.Conv2d, kernel_size=3, padding=1)
            self.which_linear = nn.Linear
            # Fallback to standard embedding if SN is disabled
            self.which_embedding = nn.Embedding
            
        if one_hot:
            self.which_embedding = functools.partial(layers.SNLinear,
                                                     num_svs=num_D_SVs, num_itrs=num_D_SV_itrs,
                                                     eps=self.SN_eps)
                                                     
        # Construct the discriminator backbone using SPDBlock
        self.blocks = []
        for index in range(len(self.arch['out_channels'])):
            self.blocks += [[SPDBlock(in_channels=self.arch['in_channels'][index],
                                       out_channels=self.arch['out_channels'][index],
                                       which_conv=self.which_conv,
                                       wide=self.D_wide,
                                       activation=self.activation,
                                       preactivation=(index > 0),
                                       downsample=(nn.AvgPool2d(2) if self.arch['downsample'][index] else None))]]

            if self.arch['attention'][self.arch['resolution'][index]]:
                print('Adding attention layer in D at resolution %d' % self.arch['resolution'][index])
                self.blocks[-1] += [layers.Attention(self.arch['out_channels'][index],
                                                     self.which_conv)]
                                                     
        # Register the nested list of blocks as a ModuleList
        self.blocks = nn.ModuleList([nn.ModuleList(block) for block in self.blocks])
        
        # Final linear projection layer for unconditioned real/fake classification
        self.linear = self.which_linear(self.arch['out_channels'][-1], output_dim)
        
        # Optional embedding layer for projection-based conditional discrimination
        self.embed = self.which_embedding(self.n_classes, self.arch['out_channels'][-1])

        # Apply specific weight initialization
        if self.init != 'none':
            self = init_weights(self, self.init)

    def forward(self, x, x_lens=None, y_lens=None, **kwargs):
        h = x
        
        for index, blocklist in enumerate(self.blocks):
            for block in blocklist:
                h = block(h)
                
        if x_lens is None:
            h = torch.sum(self.activation(h), [2, 3])
        else:
            h = self.activation(h)
            
            h_lens = x_lens * h.size(-1) // (x.size(-1) + 1e-8)
            
            mask = _len2mask(h_lens.int(), h.size(-1), torch.float32).to(x.device).detach()
            mask = mask.unsqueeze(1).unsqueeze(1)
            
            h = torch.sum(h * mask, [2, 3])
            h = h / y_lens.unsqueeze(dim=-1)

        out = self.linear(h)

        return out

    def get_shared_features(self, x):
        h = x
        for index, blocklist in enumerate(self.blocks):
            for block in blocklist:
                h = block(h)
        return h