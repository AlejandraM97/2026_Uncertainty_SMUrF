# -*- coding: UTF-8 -*-

import os
os.environ["CUDA_DEVICE_ORDER"]="PCI_BUS_ID"
os.environ["CUDA_VISIBLE_DEVICES"] ="0"  # specify which GPU(s) to be used
os.environ["CUDA_LAUNCH_BLOCKING"] = "1"

import torch as T
import torch.nn as nn
import torch.nn.functional as F
from einops.layers.torch import Rearrange
from models.torchspdnet import nn as nn_spd

T.set_default_dtype(T.double)
def conv3x3(in_planes, out_planes, stride=1):
    """3x3 convolution with padding"""
    return nn.Conv2d(in_planes, out_planes, kernel_size=3, stride=stride, padding=1, bias=False)

class BasicBlock(nn.Module):
    expansion = 1

    def __init__(self, inplanes, planes, stride=1, downsample=None):
        super(BasicBlock, self).__init__()
        self.conv1 = conv3x3(inplanes, planes, stride)
        self.bn1 = nn.BatchNorm2d(planes)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = conv3x3(planes, planes)
        self.bn2 = nn.BatchNorm2d(planes)
        self.downsample = downsample
        self.stride = stride

    def forward(self, x):
        identity = x

        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)

        out = self.conv2(out)
        out = self.bn2(out)

        if self.downsample is not None:
            identity = self.downsample(x)

        out += identity
        out = self.relu(out)

        return out

class BasicConv2dRBF(nn.Module):
    def __init__(self, in_planes, out_planes, kernel_size, stride=1, padding=0, dilation=1):
        super(BasicConv2dRBF, self).__init__()
        self.conv = nn.Conv2d(in_planes, out_planes,
                              kernel_size=kernel_size, stride=stride,
                              padding=padding, dilation=dilation, bias=False)
        self.bn = nn.BatchNorm2d(out_planes)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        x = self.conv(x)
        x = self.bn(x)
        return x
    
class RBF_modified(nn.Module):
    def __init__(self, in_channel, out_channel):
        super(RBF_modified, self).__init__()
        self.relu = nn.ReLU(True)
        self.branch0 = nn.Sequential(
            BasicConv2dRBF(in_channel, out_channel, 1),
        )
        self.branch1 = nn.Sequential(
            BasicConv2dRBF(in_channel, out_channel, 1),
            BasicConv2dRBF(out_channel, out_channel, kernel_size=(1, 3), padding=(0, 1)),
            BasicConv2dRBF(out_channel, out_channel, kernel_size=(3, 1), padding=(1, 0)),
            BasicConv2dRBF(out_channel, out_channel, 3, padding=3, dilation=3)
        )
        self.branch2 = nn.Sequential(
            BasicConv2dRBF(in_channel, out_channel, 1),
            BasicConv2dRBF(out_channel, out_channel, kernel_size=(1, 5), padding=(0, 2)),
            BasicConv2dRBF(out_channel, out_channel, kernel_size=(5, 1), padding=(2, 0)),
            BasicConv2dRBF(out_channel, out_channel, 3, padding=5, dilation=5)
        )
        self.branch3 = nn.Sequential(
            BasicConv2dRBF(in_channel, out_channel, 1),
            BasicConv2dRBF(out_channel, out_channel, kernel_size=(1, 7), padding=(0, 3)),
            BasicConv2dRBF(out_channel, out_channel, kernel_size=(7, 1), padding=(3, 0)),
            BasicConv2dRBF(out_channel, out_channel, 3, padding=7, dilation=7)
        )
        self.conv_cat = BasicConv2dRBF(4*out_channel, out_channel, 3, padding=1)
        self.conv_res = BasicConv2dRBF(in_channel, out_channel, 1)

    def forward(self, x):
        x0 = self.branch0(x)
        x1 = self.branch1(x)
        x2 = self.branch2(x)
        x3 = self.branch3(x)
        x_cat = self.conv_cat(T.cat((x0, x1, x2, x3), 1))

        x = self.relu(x_cat + self.conv_res(x))
        
        return x
    
class RFBMultiHeadAttn_V2(nn.Module):
    def __init__(self, in_dim, filters_head, num_multiheads):
        super(RFBMultiHeadAttn_V2, self).__init__()  
        """
            Multi-head attention
            in_dim = entry dimmension
            filters_head = filters by head
            We plan to make as much attentions as possible, in order to provide a reliable
            classification. Thus, creating different types of projections called k, q and v.
        """    
        self.in_dim = in_dim
        self.filters_head = filters_head
        self.num_multiheads = num_multiheads
        self.inner_filters = filters_head * num_multiheads

        #Queries of each attention made
        self.qkv_rfb = RBF_modified(in_dim, self.inner_filters * 3)

        self.rearrange_for_matmul = Rearrange(
            #"b (d nh) h w  -> b nh d h w", nh=num_multiheads
            "b (nh d) h w  -> b nh d h w", nh=num_multiheads
        )
        self.rearrange_back = Rearrange("b nh d h w -> b (nh d) h w")
        self.rearrange_for = Rearrange("nh b d h w -> b (nh d) h w")
        self.gamma_one = nn.Parameter(T.zeros(1, dtype=T.double))
        self.gamma_two = nn.Parameter(T.zeros(1, dtype=T.double))
        self.gamma_thr = nn.Parameter(T.zeros(1, dtype=T.double))
        self.gamma_fou = nn.Parameter(T.zeros(1, dtype=T.double))
        self.gamma_fiv = nn.Parameter(T.zeros(1, dtype=T.double))
        self.softmax = nn.Softmax(dim=-1)
    
    def forward(self, x):
        """
            inputs :
                x : input feature maps( B X C X W X H)
            returns :
                out : self attention value + input feature + num of heads
                attention: B X N X N (N is Width*Height)
        """
        
        #It is important to obtain a size of the input
        m_batchsize, C, width, height = x.size()

        #Now, we're gonna obtain an attention for each one 
        proj_qkv = self.qkv_rfb(x).view(m_batchsize, -1, width,  height)
        #print("proj_qkv", proj_qkv.shape)
        proj_qkv_rearranged = self.rearrange_for_matmul(proj_qkv)
        #print(proj_qkv_rearranged.shape)
        q, k, v = proj_qkv_rearranged.chunk(chunks=3, dim=2)

        sim = (k @ q.permute(0, 1, 2, 4, 3))
        att_map = self.softmax(sim)  # BX (N) X (N)
        proj_v = att_map @ v
        
        out_att = self.rearrange_back(proj_v)
        out_heads = out_att.chunk(chunks=self.num_multiheads, dim=1)
        out_gamma = T.cat([self.gamma_one,self.gamma_two,self.gamma_thr,self.gamma_fou,self.gamma_fiv])
        result = T.stack([(out_gamma[index] * heads + x) for index, heads in enumerate(out_heads)])

        return self.rearrange_for(result)
    
#If you want to print inside the sequential module
class PrintLayer(nn.Module):
    def __init__(self):
        super(PrintLayer, self).__init__()
    
    def forward(self, x):
        # Do your print / debug stuff here
        print(x.size())
        return x
    
class SPD_union(nn.Module):
    def __init__(self, in_dim, filters_head, num_multiheads):
        super(SPD_union, self).__init__()  
        
        self.in_dim = in_dim
        self.filters_head = filters_head
        self.num_multiheads = num_multiheads
        
        self.rearrange_for_matmul = Rearrange(
            #"b (d nh) h w  -> b nh d h w", nh=num_multiheads
            "b (nh d) h w  -> b nh d h w", nh=num_multiheads
        )
        self.rearrange_back = Rearrange("b nh d h w -> b (nh d) h w")
        self.rearrange_for = Rearrange("nh b d h w -> b (nh d) h w")
        
        self.covariancePooling = nn_spd.CovPool()        
        self.bimap_log_1st = nn.Sequential(
                            nn_spd.BiMap(1, 1, 32, 16, dtype=T.double, device='cpu'),
                            #(No.Mat output,No.matrices input,Size input,size output)
                            nn_spd.ReEig(),                                           
                            nn_spd.LogEig())       
        
        self.bimap_log_2nd = nn.Sequential(
                            nn_spd.BiMap(1, 1, 32, 16, dtype=T.double, device='cpu'),
                            #(No.Mat output,No.matrices input,Size input,size output)
                            nn_spd.ReEig(),                                           
                            nn_spd.LogEig())  
            
    def forward(self, x):
        m_batchsize, C, width, height = x.size()
        
        x_rearranged = self.rearrange_for_matmul(x)
        first_attn, secnd_attn = x_rearranged.chunk(chunks = self.num_multiheads, dim=1)
        
        first_attn = self.rearrange_back(first_attn)
        first_attn = first_attn.view(first_attn.size(0),first_attn.size(1), -1)
        secnd_attn = self.rearrange_back(secnd_attn)
        secnd_attn = secnd_attn.view(secnd_attn.size(0),secnd_attn.size(1), -1)

        first_attn = self.covariancePooling(first_attn) #(Bsize, 1, 32, 32)
        first_attn = self.bimap_log_1st(first_attn) #(Bsize, 1, 32, 32)
        
        secnd_attn = self.covariancePooling(secnd_attn) #(Bsize, 1, 32, 32)
        secnd_attn = self.bimap_log_2nd(secnd_attn) #(Bsize, 1, 32, 32)
        result = T.stack((first_attn, secnd_attn))
        
        return self.rearrange_for(result)
    
class SPD_union_1H(nn.Module):
    def __init__(self, in_dim, filters_head, num_multiheads):
        super(SPD_union_1H, self).__init__()  
        
        self.in_dim = in_dim
        self.filters_head = filters_head
        self.num_multiheads = num_multiheads
        
        self.covariancePooling = nn_spd.CovPool()        
        self.bimap_log_1st = nn.Sequential(
                            nn_spd.BiMap(1, 1, 32, 16, dtype=T.double, device='cpu'),
                            #(No.Mat output,No.matrices input,Size input,size output)
                            nn_spd.ReEig(),                                           
                            nn_spd.LogEig())       
            
    def forward(self, x):
        m_batchsize, C, width, height = x.size()
        first_attn = x.view(x.size(0),x.size(1), -1)

        first_attn = self.covariancePooling(first_attn) #(Bsize, 1, 32, 32)
        first_attn = self.bimap_log_1st(first_attn) #(Bsize, 1, 32, 32)
        
        return first_attn

class RFBMultiHAttnNetwork_V3(nn.Module):
    def __init__(self):
        super().__init__()
        self.heads = 2
        self.RFBMHA_V3 = nn.Sequential(
            BasicBlock(1, 32),
            RFBMultiHeadAttn_V2(32, 32, self.heads),
            nn.BatchNorm2d(32*self.heads),
            nn.Dropout(0.1),
            SPD_union(32*self.heads, 32*self.heads, self.heads)
            # SPD_union_1H(32*self.heads, 32*self.heads, self.heads)
            # nn.AdaptiveAvgPool2d((1,1)),
        )
        
        self.linear1 = nn.Linear(16**2*self.heads,512)     #SPD
        # self.linear1 = nn.Linear(32*self.heads,512)      # NonSPD

        # self.linear1 = nn.Linear(32*self.heads, 1)
        # self.linear2 = nn.Linear(128,1) 

    def forward(self, x):
        x = self.RFBMHA_V3(x)
        # print(x.shape)
        x = x.reshape(x.size(0), -1)
        # print(x.shape)
        x = self.linear1(x)
#         print(x.shape)
        # x = self.linear2(x)
#         print(x.shape)
        x = T.sigmoid(x)
#         print(x.shape)
#         print(x)
        return x 

def SpdBlock():
    return RFBMultiHAttnNetwork_V3()


if __name__ == '__main__':
    net = SpdBlock()
    y = net(T.randn(2, 3, 32, 32))
    print(y.size())
