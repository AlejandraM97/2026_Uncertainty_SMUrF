import matplotlib.pyplot as plt
import torch
import argparse
import copy
import torch.nn.functional as F
import tqdm
import numpy as np
import torch.nn as nn
import torch.distributed as dist

from models.basic_template_nodules_SPD_MorphM_GuidedTest import TrainTask
from models.basic_template_nodules_SPD_MorphM_GuidedTest import LungNoduleDataset

# from models.basic_template_nodules_SPD_CL_Seg_Dilat import TrainTask
# from models.basic_template_nodules_SPD_CL_Seg_Dilat import LungNoduleDataset
# from models.basic_template_nodules_ResNet_CL_Seg_Dilat import TrainTask
# from models.basic_template_nodules_ResNet_CL_Seg_Dilat import LungNoduleDataset

from network import backbone_dict
from .tcl_wrapper import SimCLRWrapper
from utils.ops import convert_to_ddp, convert_to_cuda
from models import model_dict


import cv2
import albumentations as A
from albumentations.pytorch import ToTensorV2


@model_dict.register('tcl')

class TCL(TrainTask):
    torch.set_default_dtype(torch.double)
    def set_model(self):
        opt = self.opt
        encoder_type, dim_in = backbone_dict[opt.encoder_name]
        kwargs = {'encoder_type': encoder_type, 'in_dim': dim_in, 'fea_dim': opt.feat_dim, 'T': opt.temp,
                  'num_cluster': self.num_cluster, 'mixup_alpha': opt.mixup_alpha, 'num_samples': self.num_samples,
                  'scale1': opt.scale1, 'scale2': opt.scale2}
        if opt.arch == 'simclr':
            tcl = SimCLRWrapper(**kwargs)
        else:
            raise NotImplemented
        tcl.register_buffer('pseudo_labels', self.gt_labels.cpu())

        if opt.syncbn:
            tcl = torch.nn.SyncBatchNorm.convert_sync_batchnorm(tcl)

        params = list(tcl.parameters())
        optimizer = torch.optim.SGD(params=params, lr=opt.learning_rate, momentum=opt.momentum,
                                    weight_decay=opt.weight_decay)
        tcl = convert_to_ddp(tcl)
        self.logger.modules = [tcl, optimizer]
        self.tcl = tcl
        self.optimizer = optimizer

    @staticmethod
    def build_options():
        parser = argparse.ArgumentParser('Private arguments for training of different methods')

        parser.add_argument('--sep_gmm', action='store_true')

        parser.add_argument('--temp', type=np.double, help='temp for contrastive loss')
        parser.add_argument('--scale1', type=np.double)
        parser.add_argument('--scale2', type=np.double)

        parser.add_argument('--cls_loss_weight', type=np.double, default=1.0, help='cls_loss_weight')
        parser.add_argument('--align_loss_weight', type=np.double, default=1.0, help='align_loss_weight')
        parser.add_argument('--ent_loss_weight', type=np.double, default=1.0, help='ent_loss_weight')
        parser.add_argument('--ne_loss_weight', type=np.double, default=1.0, help='ne_loss_weight')
        parser.add_argument('--mixup_alpha', type=np.double, default=1.0, help='cls_loss_weight')

        parser.add_argument('--arch', type=str, default='simclr', help='simclr')

        return parser

    def train(self, inputs, indices, n_iter):
        opt = self.opt

        is_warmup = not (self.cur_epoch >= opt.warmup_epochs)
        self.tcl.module.warmup = is_warmup

        (images, segs), _ = inputs
        self.tcl.train()

        im_w, im_q, im_k = images
        seg_w, seg_q, seg_k = segs
        # print(f"im_w.shape: {im_w.shape}, im_q.shape: {im_q.shape}, im_k.shape: {im_k.shape}")
        # print(f"seg_w.shape: {seg_w.shape}, seg_q.shape: {seg_q.shape}, seg_k.shape: {seg_k.shape}")

        # compute loss
        contrastive_loss, cls_loss1, cls_loss2, ent_loss, ne_loss, align_loss = self.tcl(im_w, im_q, im_k, seg_w, seg_q, seg_k, indices)

        # SGD
        self.optimizer.zero_grad()
        loss = contrastive_loss + \
               opt.cls_loss_weight * (cls_loss1 + cls_loss2) + \
               opt.ent_loss_weight * ent_loss + \
               opt.ne_loss_weight * ne_loss + \
               opt.align_loss_weight * align_loss
        # 1. Class loss
        # 2. Mixup class loss, 
        # 3. Regularization term (ent_loss_, ne_loss),
        # 4. Align loss (mixup)
        loss.backward()
        self.optimizer.step()
        self.logger.msg([contrastive_loss, cls_loss1, cls_loss2, ent_loss, ne_loss, align_loss], n_iter)
        # self.logger.checkpoints(self.cur_epoch)

    def extract_features(self, model, loader):
        opt = self.opt
        features = torch.zeros(len(loader.dataset), opt.feat_dim).cuda()
        all_labels = torch.zeros(len(loader.dataset)).cuda()
        cluster_labels = torch.zeros(len(loader.dataset), self.num_cluster).cuda()

        model.eval()
        encoder = model.module.encoder_q
        classifier = model.module.classifier_q
        projector = model.module.projector_q

        local_features = []
        local_labels = []
        local_cluster_labels = []
        for inputs in tqdm.tqdm(loader, disable=not self.verbose):
            images, labels = convert_to_cuda(inputs)

            # print("ESTOY DENTRO DE extract_features")
            # # images, labels = batch
            # print(">> batch images type:", type(images))
            # print(">> batch images len:", len(images))
            # print(">> shape vista 0:", images[0].shape, images[1].shape)
            # print(">> labels:", labels.shape)

            local_labels.append(labels)
            x = encoder(images.double())
            local_cluster_labels.append(F.softmax(classifier(x), dim=1))
            local_features.append(F.normalize(projector(x), dim=1))
        local_features = torch.cat(local_features, dim=0)
        local_labels = torch.cat(local_labels, dim=0)
        local_cluster_labels = torch.cat(local_cluster_labels, dim=0)

        indices = torch.Tensor(list(iter(loader.sampler))).long().cuda()

        features.index_add_(0, indices, local_features)
        all_labels.index_add_(0, indices, local_labels.double())
        cluster_labels.index_add_(0, indices, local_cluster_labels.double())

        if dist.is_initialized():
            dist.all_reduce(features, op=dist.ReduceOp.SUM)
            dist.all_reduce(all_labels, op=dist.ReduceOp.SUM)
            dist.all_reduce(cluster_labels, op=dist.ReduceOp.SUM)

            mask = torch.norm(features, dim=1) > 1.5
            all_labels[mask] = all_labels[mask] / dist.get_world_size()
            cluster_labels[mask] = cluster_labels[mask] / dist.get_world_size()
            features = F.normalize(features, dim=1)
        labels = all_labels.long()
        return features, cluster_labels, labels

    def hist(self, assignments, is_clean, labels, n_iter, sample_type='context_assignments_hist'):
        fig, ax = plt.subplots()
        ax.hist(assignments[is_clean, labels[is_clean]].cpu().numpy(), label='clean', bins=100, alpha=0.5)
        ax.hist(assignments[~is_clean, labels[~is_clean]].cpu().numpy(), label='noisy', bins=100, alpha=0.5)
        ax.legend()
        import io
        from PIL import Image
        buf = io.BytesIO()
        fig.savefig(buf)
        buf.seek(0)
        img = Image.open(buf)
        self.logger.save_image(img, n_iter, sample_type=sample_type)
        plt.close()

    @torch.no_grad()
    def psedo_labeling(self, n_iter):
        opt = self.opt
        assert not opt.whole_dataset

        self.logger.msg_str('Generating the psedo-labels')

        labels = self.gt_labels
        confidence, context_assignments, features, cluster_labels, = self.correct_labels(self.tcl, labels)
        self.tcl.module.confidences.copy_(confidence.double())

        self.evaluate(self.tcl, features, confidence, cluster_labels, labels, context_assignments, n_iter)

    def evaluate(self, model, features, confidence, cluster_labels, labels, context_assignments, n_iter):
        opt = self.opt
        clean_labels = torch.Tensor(
            LungNoduleDataset(opt.data_folder, transform=None, train=True, type_dataset='clean').get_labels_array(split='train')).cuda().long()
            # self.create_dataset(opt.data_folder, opt.dataset, train=True, transform=None)[0].targets).cuda().long()
        # Clean 585 y labels 147...
        # print(f'Clean labels: {clean_labels.shape}, labels: {labels.shape}')

        is_clean = clean_labels.cpu().numpy() == labels.cpu().numpy() # Acá sé cuales son los nódulos que de verdad son clean, y los que de verdad son noisy
        # self.hist(context_assignments, is_clean, labels, n_iter)
        train_acc = (torch.argmax(cluster_labels, dim=1) == clean_labels).double().mean()  # Quiero saber qué porcentaje de nódulos clasifica bien el modelo... si los comparo contra las etiquetas limpias?
        test_features, test_cluster_labels, test_labels = self.extract_features(model, self.test_loader)
        test_acc = (test_labels == torch.argmax(test_cluster_labels, dim=1)).double().mean() # Que tan bien generaliza el modelo a datos de test?

        from utils.knn_monitor import knn_predict
        knn_labels = knn_predict(test_features, features, clean_labels,
                                 classes=self.num_cluster, knn_k=200, knn_t=0.1)[:, 0]  # Esto no debería ser más bajito?
        self.logger.msg_str(torch.unique(torch.argmax(test_cluster_labels, dim=1), return_counts=True))  # Qué tan separables son las clases?

        knn_acc = (test_labels == knn_labels).double().mean()

        estimated_noise_ratio = (confidence > 0.5).double().mean().item() #Según mi detector de ruido (confidence), ¿qué porcentaje de muestras está por encima del umbral?
        if opt.scale1 is None:
            self.tcl.module.scale1 = estimated_noise_ratio
        if opt.scale2 is None:
            self.tcl.module.scale2 = estimated_noise_ratio

        noise_accuracy = ((confidence > 0.5) == (clean_labels == labels)).double().mean() #¿Con qué exactitud el modelo acierta al decidir si una muestra está limpia o está ruidosa, comparado con mi gold (clean_labels vs labels)?
        from sklearn.metrics import roc_auc_score
        context_noise_auc = roc_auc_score(is_clean, confidence.cpu().numpy())

        import os
        noise = '0.1'
        test_noise_it = '0.6'

        np.save(os.path.join("/Data/arumota/2026_Uncertainty_SMUrF/test_labels_" + "TR" + noise + "_TES" + str(test_noise_it), str(n_iter) + "_clean_labels.npy"), clean_labels.cpu())
        np.save(os.path.join("/Data/arumota/2026_Uncertainty_SMUrF/test_labels_" + "TR" + noise + "_TES" + str(test_noise_it), str(n_iter) + "_confidence.npy"), confidence.cpu())
        np.save(os.path.join("/Data/arumota/2026_Uncertainty_SMUrF/test_labels_" + "TR" + noise + "_TES" + str(test_noise_it), str(n_iter) + "_test_labels.npy"), test_labels.cpu())
        np.save(os.path.join("/Data/arumota/2026_Uncertainty_SMUrF/test_labels_" + "TR" + noise + "_TES" + str(test_noise_it), str(n_iter) + "_test_cluster_labels.npy"), test_cluster_labels.cpu())
        np.save(os.path.join("/Data/arumota/2026_Uncertainty_SMUrF/test_labels_" + "TR" + noise + "_TES" + str(test_noise_it), str(n_iter) + "_cluster_labels.npy"), cluster_labels.cpu())
        np.save(os.path.join("/Data/arumota/2026_Uncertainty_SMUrF/test_labels_" + "TR" + noise + "_TES" + str(test_noise_it), str(n_iter) + "_test_cluster_labels_argmax.npy"), torch.argmax(test_cluster_labels, dim=1).double().mean().cpu())
        np.save(os.path.join("/Data/arumota/2026_Uncertainty_SMUrF/test_labels_" + "TR" + noise + "_TES" + str(test_noise_it), str(n_iter) + "test_features.npy"), test_features.cpu())

        self.logger.msg([estimated_noise_ratio, noise_accuracy,
                         context_noise_auc, train_acc, test_acc, knn_acc], n_iter)

    def correct_labels(self, model, labels):
        opt = self.opt

        features, cluster_labels, _ = self.extract_features(model, self.memory_loader)
        confidence, context_assignments, centers = self.noise_detect(cluster_labels, labels, features)

        model.module.prototypes.copy_(centers)
        model.module.context_assignments.copy_(context_assignments.double())

        return confidence, context_assignments, features, cluster_labels

    def noise_detect(self, cluster_labels, labels, features):
        opt = self.opt

        centers = F.normalize(cluster_labels.T.mm(features), dim=1)
        context_assignments_logits = features.mm(centers.T) / opt.temp
        context_assignments = F.softmax(context_assignments_logits, dim=1)
        losses = - context_assignments[torch.arange(labels.size(0)), labels]
        losses = losses.cpu().numpy()[:, np.newaxis]
        losses = (losses - losses.min()) / (losses.max() - losses.min())
        labels = labels.cpu().numpy()

        from sklearn.mixture import GaussianMixture
        confidence = np.zeros((losses.shape[0],))
        if opt.sep_gmm:
            for i in range(self.num_cluster):
                mask = labels == i
                c = losses[mask, :]
                gm = GaussianMixture(n_components=2, random_state=0).fit(c)
                pdf = gm.predict_proba(c)
                confidence[mask] = (pdf / pdf.sum(1)[:, np.newaxis])[:, np.argmin(gm.means_)]
        else:
            gm = GaussianMixture(n_components=2, random_state=0).fit(losses)
            pdf = gm.predict_proba(losses)
            confidence = (pdf / pdf.sum(1)[:, np.newaxis])[:, np.argmin(gm.means_)]
        confidence = torch.from_numpy(confidence).double().cuda()
        return confidence, context_assignments, centers

    def test(self, n_iter):
        pass

    def train_transform(self, normalize):
        '''
        simclr transform
        :param normalize:
        :return:
        '''
        import torchvision.transforms as transforms
        from utils import TwoCropTransform

        def zscore_tensor(t: torch.Tensor):
            mean, std = t.mean(), t.std()
            if std < 1e-6:
                return t - mean
            return (t - mean) / (t.std() + 1e-6)

        opt = self.opt
        train_transform = [
            A.RandomResizedCrop(size=(32, 32), scale=(0.85, 1.0), ratio=(0.95, 1.05),
                                interpolation=cv2.INTER_LINEAR),
            A.HorizontalFlip(p=0.5),
            A.Rotate(limit=8, interpolation=cv2.INTER_LINEAR, border_mode=cv2.BORDER_CONSTANT, p=0.5),
            A.Affine(scale=(0.95, 1.105),
                    translate_percent=(0.03, 0.03),
                    shear=(-2, 2),
                    interpolation=cv2.INTER_LINEAR,
                    mask_interpolation=cv2.INTER_NEAREST,
                    mode=cv2.BORDER_CONSTANT,
                    p=0.5),
            A.GaussianBlur(blur_limit=3, p=0.3),
            ToTensorV2(),
            # zscore_tensor
        ]

        weak_transform = [
            A.HorizontalFlip(p=0.5),
            A.Rotate(limit=5, interpolation=cv2.INTER_LINEAR, border_mode=cv2.BORDER_CONSTANT, p=0.5),
            ToTensorV2(),
            # zscore_tensor
        ]

        train_transform = A.Compose(train_transform)
        weak_transform = A.Compose(weak_transform)

        # def ThreeCropTransform(img):
        #     two = TwoCropTransform(train_transform)(img)   # devuelve tuple (t1, t2)
        #     return (weak_transform(img),) + tuple(two)     # devuelve tuple de 3 tensores
        #     # return [weak_transform(img), ] + TwoCropTransform(train_transform)(img)

        # def ThreeCropTransform(image, mask):
        #     two = TwoCropTransform(train_transform)(image, mask)
        #     return (weak_transform(image, mask),) + tuple(two)
        # return ThreeCropTransform

        def ThreeCropTransform(image, mask):
            im_w = weak_transform(image=image, mask=mask)
            (im_q, seg_q), (im_k, seg_k) = TwoCropTransform(train_transform)(image, mask)

            return [im_w["image"], im_q, im_k], [im_w["mask"], seg_q, seg_k]

        
