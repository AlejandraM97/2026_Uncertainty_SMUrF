import os
import numpy as np
from networkx import radius
import torch
import torch.nn as nn
import torch.nn.functional as F

def mixup_original_ver(input, seg, alpha=1.0): # _original_ver
    bs = input.size(0)
    randind = torch.randperm(bs).to(input.device)
    # beta = torch.distributions.beta.Beta(alpha, alpha)
    # lam = beta.sample([bs]).to(input.device)
    lam = np.random.beta(alpha, alpha)
    lam = torch.ones_like(randind).float() * lam
    lam = torch.max(lam, 1. - lam)
    lam_expanded = lam.view([-1] + [1] * (input.dim() - 1))
    input = lam_expanded * input + (1. - lam_expanded) * input[randind]
    # np.save(os.path.join("/data/arumota/TCL/test_mixup/mixup_input.npy"), input.cpu())
    # np.save(os.path.join("/data/arumota/TCL/test_mixup/randind.npy"), randind.cpu())
    # np.save(os.path.join("/data/arumota/TCL/test_mixup/lam.npy"), lam.unsqueeze(1).cpu())
    return input, randind, lam.unsqueeze(1)

def mixup_segmentation(input, seg, alpha=1.0):
    bs = input.size(0)
    randind = torch.randperm(bs).to(input.device)
    # beta = torch.distributions.beta.Beta(alpha, alpha)
    # lam = beta.sample([bs]).to(input.device)
    import numpy as np
    lam = np.random.beta(alpha, alpha)
    lam = torch.ones_like(randind).double() * lam
    lam = torch.max(lam, 1. - lam)
    lam_expanded = lam.view([-1] + [1] * (input.dim() - 1))

    input = lam_expanded * input + (1. - lam_expanded) * torch.mul(input[randind], seg[randind])
    # np.save(os.path.join("/data/arumota/2026_Uncertainty_SMUrF/test_mixup_dil/mixup_input.npy"), input.cpu())
    # np.save(os.path.join("/data/arumota/2026_Uncertainty_SMUrF/test_mixup_dil/randind.npy"), randind.cpu())
    # np.save(os.path.join("/data/arumota/2026_Uncertainty_SMUrF/test_mixup_dil/lam.npy"), lam.unsqueeze(1).cpu())
    return input, randind, lam.unsqueeze(1)


def mixup(input, seg, alpha=1.0): #_sobel_SPD
    bs = input.size(0)
    randind = torch.randperm(bs).to(input.device)
    # beta = torch.distributions.beta.Beta(alpha, alpha)
    # lam = beta.sample([bs]).to(input.device)
    import numpy as np
    lam = np.random.beta(alpha, alpha)
    lam = torch.ones_like(randind).double() * lam
    lam = torch.max(lam, 1. - lam)
    lam_expanded = lam.view([-1] + [1] * (input.dim() - 1))

    # Sobel filters
    sobel_x = torch.tensor([[1, 0, -1],
                            [2, 0, -2],
                            [1, 0, -1]], dtype=torch.double).view(1, 1, 3, 3).cuda()
    sobel_y = torch.tensor([[1, 2, 1],
                            [0, 0, 0],
                            [-1, -2, -1]], dtype=torch.double).view(1, 1, 3, 3).cuda()
    
    # Sobel opperation on the segmentation masks
    # mask_grad = torch.sqrt(F.conv2d(seg[randind], sobel_x, padding=1) ** 2 +
    #                        F.conv2d(seg[randind], sobel_y, padding=1) ** 2)

    sobel_input = torch.sqrt(F.conv2d(input[randind], sobel_x, padding=1) ** 2 +
                             F.conv2d(input[randind], sobel_y, padding=1) ** 2)

    input = lam_expanded * input + (1. - lam_expanded) * torch.mul(sobel_input, seg[randind])


    # Also we can have the convolution of the input with the sobel filters, to have the gradients of the input images,
    # and then do the mixup with those gradients instead of the original images. 

    # input = lam_expanded * input + (1. - lam_expanded) * torch.mul(input[randind], seg[randind])

    # input = torch.sqrt(F.conv2d(input.cuda(), sobel_x, padding=1) ** 2 +
    #                        F.conv2d(input.cuda(), sobel_y, padding=1) ** 2)

    # np.save(os.path.join("/data/arumota/2026_Uncertainty_SMUrF/test_mixup_sobel_seg/mixup_input.npy"), input.cpu())
    # np.save(os.path.join("/data/arumota/2026_Uncertainty_SMUrF/test_mixup_sobel_seg/randind.npy"), randind.cpu())
    # np.save(os.path.join("/data/arumota/2026_Uncertainty_SMUrF/test_mixup_sobel_seg/lam.npy"), lam.unsqueeze(1).cpu())
    return input, randind, lam.unsqueeze(1)


def mixup_sobel_ResNet(input, seg, alpha=1.0): #_sobel_ResNet
    bs = input.size(0)
    randind = torch.randperm(bs).to(input.device)
    # beta = torch.distributions.beta.Beta(alpha, alpha)
    # lam = beta.sample([bs]).to(input.device)
    import numpy as np
    lam = np.random.beta(alpha, alpha)
    lam = torch.ones_like(randind).double() * lam
    lam = torch.max(lam, 1. - lam)
    lam_expanded = lam.view([-1] + [1] * (input.dim() - 1))

    # Sobel filters
    sobel_x = torch.tensor([[1, 0, -1],
                            [2, 0, -2],
                            [1, 0, -1]], dtype=torch.double).view(1, 1, 3, 3).cuda()
    sobel_y = torch.tensor([[1, 2, 1],
                            [0, 0, 0],
                            [-1, -2, -1]], dtype=torch.double).view(1, 1, 3, 3).cuda()
    
    input_one = input[randind][:,0,:,:].unsqueeze(1)
    # print(f"The input one shape: {input_one.shape}")
    # print(f"The whole input shape: {input.shape}")
    sobel_input = torch.sqrt(F.conv2d(input_one, sobel_x, padding=1) ** 2 +
                             F.conv2d(input_one, sobel_y, padding=1) ** 2)
    # print(f"The sobel shape: {sobel_input.shape}")
    sobel_input_r = sobel_input.repeat(1, 3, 1, 1) 

    input = lam_expanded * input + (1. - lam_expanded) * torch.mul(sobel_input_r, seg[randind])
    


    # np.save(os.path.join("/data/arumota/2026_Uncertainty_SMUrF/test_mixup_sobel_seg/mixup_input.npy"), input.cpu())
    # np.save(os.path.join("/data/arumota/2026_Uncertainty_SMUrF/test_mixup_sobel_seg/randind.npy"), randind.cpu())
    # np.save(os.path.join("/data/arumota/2026_Uncertainty_SMUrF/test_mixup_sobel_seg/lam.npy"), lam.unsqueeze(1).cpu())
    return input, randind, lam.unsqueeze(1)


def mixup_morph_spd(input, seg, alpha=1.0): #_morph_spd
    from skimage import morphology
    bs = input.size(0)
    randind = torch.randperm(bs).to(input.device)
    # beta = torch.distributions.beta.Beta(alpha, alpha)
    # lam = beta.sample([bs]).to(input.device)
    import numpy as np
    lam = np.random.beta(alpha, alpha)
    lam = torch.ones_like(randind).double() * lam
    lam = torch.max(lam, 1. - lam)
    lam_expanded = lam.view([-1] + [1] * (input.dim() - 1))

    # Top-hat filters
    #Opening
    kernel = morphology.diamond(3)
    op_image = [morphology.opening(img.squeeze().detach().cpu().numpy(), kernel) for img in input[randind]]

    # Convert to tensor
    op_image = torch.stack([torch.tensor(img).cuda().double() for img in op_image]).unsqueeze(1)
    
    # Top-hat transform
    top_hat_img = input[randind] - op_image

    input = lam_expanded * input + (1. - lam_expanded) * top_hat_img#torch.mul(input[randind], seg[randind])


    # np.save(os.path.join("/data/arumota/2026_Uncertainty_SMUrF/test_mixup_top/mixup_input.npy"), input.cpu())
    # np.save(os.path.join("/data/arumota/2026_Uncertainty_SMUrF/test_mixup_top/randind.npy"), randind.cpu())
    # np.save(os.path.join("/data/arumota/2026_Uncertainty_SMUrF/test_mixup_top/lam.npy"), lam.unsqueeze(1).cpu())
    return input, randind, lam.unsqueeze(1)

def mixup_attention_spd(input, seg, alpha=1.0):
    bs = input.size(0)
    randind = torch.randperm(bs).to(input.device)
    # beta = torch.distributions.beta.Beta(alpha, alpha)
    # lam = beta.sample([bs]).to(input.device)
    import numpy as np
    lam = np.random.beta(alpha, alpha)
    lam = torch.ones_like(randind).double() * lam
    lam = torch.max(lam, 1. - lam)

    # Attention
    lam_expanded = lam.view([-1] + [1] * (input.dim() - 1))

    input = lam_expanded * input + (1. - lam_expanded) * torch.mul(input[randind], seg[randind])
    # np.save(os.path.join("/data/arumota/2026_Uncertainty_SMUrF/test_mixup_att/mixup_input.npy"), input.cpu())
    # np.save(os.path.join("/data/arumota/2026_Uncertainty_SMUrF/test_mixup_att/randind.npy"), randind.cpu())
    # np.save(os.path.join("/data/arumota/2026_Uncertainty_SMUrF/test_mixup_att/lam.npy"), lam.unsqueeze(1).cpu())
    return input, randind, lam.unsqueeze(1)


class Wrapper(nn.Module):
    @staticmethod
    def create_projector(in_dim, out_dim):
        return nn.Sequential(nn.Linear(in_dim, in_dim),
                             nn.BatchNorm1d(in_dim),
                             nn.ReLU(inplace=True),
                             nn.Linear(in_dim, out_dim),
                             nn.BatchNorm1d(out_dim),
                             )

    @staticmethod
    def create_classifier(in_dim, out_dim, dropout=0.25):
        return nn.Sequential(nn.Linear(in_dim, in_dim),
                             nn.BatchNorm1d(in_dim),
                             nn.ReLU(inplace=True),
                             nn.Dropout(p=dropout),
                             nn.Linear(in_dim, out_dim),
                             nn.BatchNorm1d(out_dim)
                             )

    def __init__(self,
                 encoder_type,
                 in_dim,
                 num_cluster,
                 fea_dim=128,
                 T=0.07,
                 mixup_alpha=1.0,
                 num_samples=0,
                 scale1=0.,
                 scale2=1.
                 ):
        super(Wrapper, self).__init__()

        self.T = T
        self.num_cluster = num_cluster
        self.warmup = False
        self.in_dim = in_dim
        self.fea_dim = fea_dim
        self.mixup_alpha = mixup_alpha
        self.scale1 = scale1
        self.scale2 = scale2
        self.num_samples = num_samples

        self.encoder_q = encoder_type()
        self.projector_q = self.create_projector(self.in_dim, self.fea_dim)
        self.classifier_q = self.create_classifier(self.in_dim, self.num_cluster)

        self.register_buffer('prototypes', torch.randn(self.num_cluster, fea_dim))
        self.prototypes = F.normalize(self.prototypes, dim=1)
        self.register_buffer('confidences', torch.zeros(self.num_samples))
        self.register_buffer('context_assignments', torch.zeros(self.num_samples, self.num_cluster))

    def inference(self, im_w, im_q, im_k, seg_w, seg_q, seg_k):
        pass

    def forward_contrastive_loss(self, q, k, indices):
        pass

    def forward_reg_loss(self, pred_logits):
        pred_softmax = F.softmax(pred_logits, dim=1)
        ent_loss = - (pred_softmax * F.log_softmax(pred_logits, dim=1)).sum(dim=1).mean()
        prob_mean = pred_softmax.mean(dim=0)
        ne_loss = (prob_mean * prob_mean.log()).sum()
        return ent_loss, ne_loss

    def forward_loss(self, im_w, im_q, im_k, seg_w, seg_q, seg_k, indices):
        pass

    def forward_cls_loss(self,
                         q_w, w_logits,
                         q_logits1, q_logits2, mix_logits,
                         q_mix, mix_randind, mix_lam, indices):

        with torch.no_grad():
            labels = self.pseudo_labels[indices]
            confidences = self.confidences[indices].unsqueeze(1)

            targets_onehot_noise = F.one_hot(labels, self.num_cluster).double().cuda()
            w_prob = F.softmax(w_logits.detach(), dim=1)
            q_prob1 = F.softmax(q_logits1.detach(), dim=1)
            q_prob2 = F.softmax(q_logits2.detach(), dim=1)

            # targets_mix_corrected = (w_prob + q_prob1 + q_prob2) / 3.

            def comb(p1, p2, lam):
                return (1 - lam) * p1 + lam * p2

            targets_corrected1 = comb(q_prob2, targets_onehot_noise, confidences * self.scale1)
            targets_corrected2 = comb(q_prob1, targets_onehot_noise, confidences * self.scale1)
            targets_mix_corrected = comb((q_prob1 + q_prob2) * 0.5, targets_onehot_noise, confidences * self.scale2)
            targets_mix_corrected = targets_mix_corrected.repeat((q_mix.size(0) // q_logits1.size(0), 1))
            targets_mix_corrected = comb(targets_mix_corrected[mix_randind], targets_mix_corrected, mix_lam)

            targets_mix_noise = targets_onehot_noise.repeat((q_mix.size(0) // q_logits1.size(0), 1))
            targets_mix_noise = comb(targets_mix_noise[mix_randind], targets_mix_noise, mix_lam)

        align_logits = q_mix.mm(self.prototypes.T) / self.T

        def tversky_loss_from_logits(logits, targets, alpha=0.7, beta=0.3, eps=1e-7, reduction="mean"):
            """
            logits:   (B, C)
            targets:  (B, C)  one-hot o soft (suma 1 por fila idealmente)
            """
            probs = F.softmax(logits, dim=1)

            # Suma sobre batch (y cualquier dim extra si existiera)
            dims = tuple(range(0, probs.ndim - 1))  # todo excepto canal C
            TP = torch.sum(probs * targets, dim=dims)
            FP = torch.sum(probs * (1 - targets), dim=dims)
            FN = torch.sum((1 - probs) * targets, dim=dims)

            tversky = (TP + eps) / (TP + alpha * FP + beta * FN + eps)
            loss_per_class = 1 - tversky  # (C,)

            if reduction == "mean":
                return loss_per_class.mean()
            elif reduction == "sum":
                return loss_per_class.sum()
            else:
                return loss_per_class
            
        def TV(logits, targets):
            # alpha>beta para castigar más los FP
            return tversky_loss_from_logits(logits, targets, alpha=0.7, beta=0.3)

        def CE(logits, targets):
            return - (targets * F.log_softmax(logits, dim=1)).sum(-1).mean()

        #Prueba uno... sumar TV luego del warmup. Prueba dos, solo usar la TV sin CE. 
        #Prueba tres, sumar TV y CE desde el inicio.
        if self.warmup:
            cls_loss1 = (F.cross_entropy(q_logits1, labels) + \
                        F.cross_entropy(q_logits2, labels))  
                        # (TV(q_logits1, labels) + TV(q_logits2, labels))
            cls_loss2 = (CE(mix_logits, targets_mix_noise)) #+ (TV(mix_logits, targets_mix_noise))
            align_loss = (CE(align_logits, targets_mix_noise)) #+ (TV(align_logits, targets_mix_noise))
        else:
            align_loss = (CE(align_logits, targets_mix_corrected)) #+ (TV(align_logits, targets_mix_corrected))
            cls_loss1 = (CE(q_logits1, targets_corrected1) + \
                        CE(q_logits2, targets_corrected2)) #+ \
                        # (TV(q_logits1, targets_corrected1) + TV(q_logits2, targets_corrected2))
            cls_loss2 = (CE(mix_logits, targets_mix_corrected)) #+ (TV(mix_logits, targets_mix_corrected))

        return cls_loss1, cls_loss2, align_loss

    def forward(self, im_w, im_q, im_k, seg_w, seg_q, seg_k, indices):
        outputs = self.forward_loss(im_w, im_q, im_k, seg_w, seg_q, seg_k, indices)

        return outputs


class SimCLRWrapper(Wrapper):
    def __init__(self,
                 encoder_type,
                 in_dim,
                 num_cluster,
                 fea_dim=128,
                 T=0.07,
                 mixup_alpha=1.0,
                 num_samples=0,
                 scale1=0.,
                 scale2=1.
                 ):
        super(SimCLRWrapper, self).__init__(encoder_type=encoder_type,
                                            in_dim=in_dim,
                                            num_cluster=num_cluster,
                                            fea_dim=fea_dim,
                                            mixup_alpha=mixup_alpha,
                                            num_samples=num_samples,
                                            scale1=scale1,
                                            scale2=scale2,
                                            T=T)
        from utils.infonce import InstanceLoss
        self.loss = InstanceLoss(T)

    def inference(self, im_w, im_q, im_k, seg_w, seg_q, seg_k):
        im_mix, mix_randind, mix_lam = mixup(torch.cat([im_w, im_q, im_k]), torch.cat([seg_w, seg_q, seg_k]), alpha=self.mixup_alpha)
        # compute query features
        x_q = self.encoder_q(torch.cat([im_w, im_mix, im_q, im_k]))  # queries: NxC
        q = self.projector_q(x_q)  # queries: NxC
        q_logits = self.classifier_q(x_q)  # queries: NxC

        q = nn.functional.normalize(q, dim=1)  # already normalized
        q_w, q_m, q1, q2 = q.split([im_w.size(0), im_mix.size(0), im_q.size(0), im_k.size(0)])
        w_logits, m_logits, q_logits1, q_logits2 = q_logits.split([im_w.size(0),
                                                                   im_mix.size(0), im_q.size(0), im_k.size(0)])

        return q_w, w_logits, q1, q_logits1, q2, q_logits2, q_m, m_logits, mix_randind, mix_lam

    def forward_contrastive_loss(self, q1, q2, indices):
        import torch.distributed as dist
        if dist.is_initialized():
            from utils.gather_layer import GatherLayer
            q1 = torch.cat(GatherLayer.apply(q1), dim=0)
            q2 = torch.cat(GatherLayer.apply(q2), dim=0)
        contrastive_loss = self.loss(q1, q2)
        return contrastive_loss

    def forward_loss(self, im_w, im_q, im_k, seg_w, seg_q, seg_k, indices):
        q_w, w_logits, q1, q_logits1, q2, q_logits2, q_mix, logits_mix, mix_randind, mix_lam = \
            self.inference(im_w, im_q, im_k, seg_w, seg_q, seg_k)

        contrastive_loss = self.forward_contrastive_loss(q1, q2, indices)

        cls_loss1, cls_loss2, align_loss = self.forward_cls_loss(q_w,
                                                                 w_logits,
                                                                 q_logits1,
                                                                 q_logits2,
                                                                 logits_mix,
                                                                 q_mix,
                                                                 mix_randind,
                                                                 mix_lam,
                                                                 indices)

        ent_loss, ne_loss = self.forward_reg_loss(torch.cat([q_logits1, q_logits2, logits_mix]))

        return contrastive_loss, cls_loss1, cls_loss2, ent_loss, ne_loss, align_loss
