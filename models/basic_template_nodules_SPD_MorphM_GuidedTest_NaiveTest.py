from __future__ import print_function

import os
import os.path as osp
import argparse
import warnings

from networkx import radius
import torch
import torchvision.datasets
from torchvision import transforms
import numpy as np
import torch.distributed as dist
import tqdm

from skimage.transform import resize
import pandas as pd
from sklearn import metrics
from sklearn.model_selection import train_test_split
from torch.utils.data import Dataset

from PIL import Image

from utils import TwoCropTransform, extract_features
from utils.ops import convert_to_cuda, is_root_worker, dataset_with_indices
from utils.grad_scaler import NativeScalerWithGradNormCount
from utils.loggerx import LoggerX
import torch_clustering
import torch.nn.functional as F



import cv2
import albumentations as A
import scipy.ndimage as ndi
from albumentations.pytorch import ToTensorV2


class LungNoduleDataset(Dataset):
    torch.set_default_dtype(torch.double)
    def __init__(self, data_folder, transform=None, train=True, type_dataset='clean',
                 noise_ratio: float = 0.0, noise_seed: int = 0,
                 guided_test: bool = False, r_test: float = 0.0,
                 test_noise_seed: int = 0):
        """
        noise_ratio: float en [0,1]. Si >0 y type_dataset=='noisy', entonces ese
                     porcentaje de las muestras de TRAIN tendrá etiquetas 'ruidosas'
                     generadas por la lógica R1..R4.
        noise_seed: semilla para seleccionar qué filas serán ruidosas (reproducible).
        """

        print(f'The data folder is: {data_folder}')
        csv_path = os.path.join(data_folder, "dataset_LIDC_all_best_matches_2612_with_masks.csv")
        self.data = pd.read_csv(csv_path)
        self.type_dataset = type_dataset
        self.mode = 'train' if train else 'eval'
        self.transform = transform
        self.guided_test = bool(guided_test)
        self.r_test = float(r_test)
        self.test_noise_seed = int(test_noise_seed)

        self.data = self.data[self.data["label_type"].isin(["Clean label", "Clean agreement"])]#, "Noisy agreement"])]

        self.data = self.data[
            ~(
                (self.data['label_type'] == 'Clean label') &
                (self.data['agreement'] == 0) 
            )
        ].reset_index(drop=True)
        self.data = self.data[
            ~(
                (self.data['label_type'] == 'Clean label') &
                (self.data['radiologist'] < 3.0) 
            )
        ].reset_index(drop=True)


        self.data = self.data[
            ~(
                (self.data['MMV'] == 3.0) &
                (self.data['MMV'] == 3)
            )
        ].reset_index(drop=True)

        # self.data['split'] = self.data['label_type'].apply(lambda x: 'train' if x in ['Clean agreement', 'Noisy agreement'] else 'test')
        self.data['split'] = self.data['label_type'].apply(lambda x: 'train' if x in ['Clean agreement'] else 'test')

        #Dependiendo del label_type devolver los conteos en el split
        print(f"Dataset label_type counts by split:\n{self.data.groupby('split')['label_type'].value_counts()}")

        # Aplicar remapeo R? sólo en el DataFrame completo (antes de filtrar por split)
        # para que las columnas R1..R4 tengan los valores esperados si existen
        # for r in ["R1", "R2", "R3", "R4"]:
        for r in ["R1", "R2", "R3", "R4", "MMV", "malignancy_agg"]:
            if r in self.data.columns:
                # mapear solo los valores existentes (evita convertir NaN)
                self.data[r] = self.data[r].replace({1.0: 0, 2.0: 0, 3.0: -1, 4.0: 1, 5.0: 1})

        if train:
            self.data = self.data[self.data['split'] == 'train'].reset_index(drop=True)
        else:
            self.data = self.data[self.data['split'] == 'test'].reset_index(drop=True)

        #Devolver el agreement del test
        print(f"Number of malignancies on test: \n {self.data.groupby('split')['malignancy_agg'].value_counts()}")
        # print(f"Number of data on the test:\n {self.data.groupby('malignancy_agg').count()['folder']}")
        # self.clean_label = self.data['R2'].astype(int).tolist()
        self.clean_label = self.data["MMV"].astype(int).tolist()
        self.lidc_label = list(self.clean_label)
        self.guided_label = list(self.clean_label)
        self.is_guided_label_noisy = [False] * len(self.data)
        self.noisy_test_indices = set()

        # Parámetros de ruido
        self.noise_ratio = float(noise_ratio)
        self.noise_seed = int(noise_seed)

        # Precompute noisy indices (solo tiene sentido para split train)
        self.noisy_indices = set()
        if (self.type_dataset == 'noisy') and (len(self.data) > 0):
            # seleccionar entre los índices del dataframe actual (que ya está filtrado a 'train' si train==True)
            n = len(self.data)
            k = int(np.floor(self.noise_ratio * n))
            # print(f"#######################################################")
            print(f"Adding noise to {k}/{n} samples ({100*self.noise_ratio:.1f}%)")
            # print(f"n: {n}, k: {k}")
            # print("EL TRANSFORM ESSS", self.transform)
            k = max(0, min(int(round(k)), n))

            # print(f"n: {n}, k: {k}")

            if k > 0:
                rng = np.random.RandomState(self.noise_seed)
                chosen = rng.choice(np.arange(n), size=k, replace=False)
                self.noisy_indices = set(int(x) for x in chosen)

        if (self.mode == 'eval') and self.guided_test and (self.r_test > 0.0):
            n_noisy_test = int(np.floor(self.r_test * len(self.data)))
            n_noisy_test = max(0, min(n_noisy_test, len(self.data)))
            rng = np.random.RandomState(self.test_noise_seed)
            chosen = rng.choice(np.arange(len(self.data)), size=n_noisy_test, replace=False) if n_noisy_test > 0 else np.array([], dtype=int)
            self.noisy_test_indices = set(int(x) for x in chosen)
            for i in self.noisy_test_indices:
                self.guided_label[i] = 1 - int(self.clean_label[i])
                self.is_guided_label_noisy[i] = True

            print("Guided test enabled")
            print(f"Test samples: {len(self.data)}")
            print(f"Synthetic guided-label noise ratio: {self.r_test}")
            print(f"Synthetic noisy guided labels: {len(self.noisy_test_indices)}/{len(self.data)}")
            print(f"Guided test seed: {self.test_noise_seed}")

    def __len__(self):
        return len(self.data)

    @staticmethod
    def load_npy_file(file_path: str) -> np.ndarray:
        try:
            return np.load(file_path)
        except Exception as e:
            print(f"⚠️ Error loading {file_path}: {e}")
            return None

    @staticmethod
    def normalize_image(image: np.ndarray) -> np.ndarray:
        image = image.astype(np.double)
        min_val, max_val = image.min(), image.max()
        if max_val > min_val:
            return (image - min_val) / (max_val - min_val)
        return image - min_val

    @staticmethod
    def resize_image(image: np.ndarray, shape=(32, 32)) -> np.ndarray:
        # shape esperado (H, W, C)
        # resized = resize(image, shape, mode='reflect', anti_aliasing=True)}
        resized = resize(image, shape, anti_aliasing=True)
        return resized

    @staticmethod
    def prepare_data(file_path: str) -> np.ndarray:
        npy_data = LungNoduleDataset.load_npy_file(file_path)

        # Normalizar a 0..1 np.double
        npy_data = LungNoduleDataset.normalize_image(npy_data)

        # Resize a (H,W,C)
        npy_data = LungNoduleDataset.resize_image(npy_data, shape=(32, 32))

        return npy_data.astype(np.double)  # convertir a double para ToPILImage
    
    @staticmethod
    def segm_prepare_data(file_path: str) -> np.ndarray:
        def make_disk(radius):
            yy, xx = np.ogrid[-radius:radius+1, -radius:radius+1]
            return (xx*xx + yy*yy) <= radius*radius

        def dilate_2d(mask_2d, radius=2):
            se = make_disk(radius)
            dil = ndi.binary_dilation(mask_2d, structure=se)
            return dil
        npy_data = LungNoduleDataset.load_npy_file(file_path)

        # Normalizar a 0..1 np.double
        npy_data = npy_data.astype(np.double)

        # Resize a (H,W,C)
        npy_data = LungNoduleDataset.resize_image(npy_data, shape=(32, 32))

        def make_disk(radius):
            yy, xx = np.ogrid[-radius:radius+1, -radius:radius+1]
            return (xx*xx + yy*yy) <= radius*radius

        def dilate_2d(mask_2d, radius=2):
            se = make_disk(radius)
            dil = ndi.binary_dilation(mask_2d, structure=se)
            return dil
        
        npy_data = dilate_2d(npy_data, radius=0)

        return npy_data.astype(np.double)  # convertir a double para ToPILImage

    def get_labels_array(self, split=None):
        """
        Devuelve np.array de etiquetas (MMV) reproducible y consistente con __getitem__.
        Si split == 'train' o dataset fue construido con train=True, considera noisy_indices.
        """

        sel = self.data if split == 'train' else self.data[self.data['split'] == split]

        labels = []
        for i, row in sel.reset_index(drop=True).iterrows():
            # si este índice fue marcado como ruidoso -> aplicar la regla de ruido determinística
            if (self.type_dataset == 'noisy') and (i in self.noisy_indices):
                # recoger R1..R4 si existen y val != -1
                r_values = []
                for r in ["R1", "R2", "R3", "R4"]:
                    if r in sel.columns:
                        v = row.get(r)
                        if (v is not None) and (not pd.isna(v)) and (v != -1):
                            r_values.append(int(v))
                if len(r_values) == 0:
                    # label_val = int(row['R2']) if 'R2' in sel.columns else int(row['MMV'])
                    label_val = int(row['MMV'])
                else:
                    # mmv = int(row['R2']) if 'R2' in sel.columns else int(row['MMV'])
                    mmv = int(row['MMV'])
                    # si todos los R son iguales y coinciden con mmv -> forzar la etiqueta opuesta
                    if (mmv in r_values) and all(x == mmv for x in r_values):
                        label_val = 1 - mmv
                    else:
                        # determinismo: usar RNG con semilla combinada (seed + i) para elegir entre r_values
                        rng = np.random.RandomState(self.noise_seed + i)
                        label_val = int(rng.choice(r_values))
            else:
                # label_val = int(row['R2']) if 'R2' in sel.columns else int(row['MMV'])
                label_val = int(row['MMV'])
            labels.append(label_val)
        return np.array(labels, dtype=int)

    def __getitem__(self, idx):
        img_path = self.data.iloc[idx]['best_match']
        seg_path = self.data.iloc[idx]['seg']

        image = self.prepare_data(img_path)
        segm = self.segm_prepare_data(seg_path)

        image_pil = Image.fromarray((image * 255).astype(np.uint8))
        segm = (segm > 0.5).astype(np.uint8)  
        seg_pil = Image.fromarray(segm * 255)  

        # decidir etiqueta con la misma lógica (si idx está entre noisy_indices -> aplicar ruido)
        if (self.data.iloc[idx]['split'] == 'train') and (self.type_dataset == "noisy") and (idx in self.noisy_indices):
            # construir r_values
            r_values = []
            for r in ["R1", "R2", "R3", "R4"]:
                if r in self.data.columns:
                    val = self.data.iloc[idx][r]
                    if val != -1:
                        r_values.append(int(val))
            if len(r_values) == 0:
                # Si no hay valores válidos, usar MMV
                label_val = int(self.data.iloc[idx]['MMV'])
            else:
                mmv = int(self.data.iloc[idx]['R2']) if 'R2' in self.data.columns else int(self.data.iloc[idx]['MMV'])
                # mmv = int(self.data.iloc[idx]['MMV'])
                if (mmv in r_values) and all(x == mmv for x in r_values):
                    label_val = 1 - mmv
                else:
                    rng = np.random.RandomState(self.noise_seed + idx)
                    label_val = int(rng.choice(r_values))
        else:
            label_val = int(self.data.iloc[idx]['R2']) if 'R2' in self.data.columns else int(self.data.iloc[idx]['MMV'])
            # label_val = int(self.data.iloc[idx]['MMV'])

        label = torch.tensor(label_val, dtype=torch.long)
        single = transforms.ToTensor()(image_pil)

        if self.mode == 'eval' and self.guided_test:
            clean_target = torch.tensor(int(self.clean_label[idx]), dtype=torch.long)
            guided_target = torch.tensor(int(self.guided_label[idx]), dtype=torch.long)
            guided_is_noisy = bool(self.is_guided_label_noisy[idx])

            if self.transform:
                out = self.transform(image=image, mask=segm)
                im = out["image"][0]
                m = out["mask"]
                im = im.unsqueeze(0)
                m = m.unsqueeze(0)
                return im, clean_target, guided_target, guided_is_noisy, idx

            return single, clean_target, guided_target, guided_is_noisy, idx

        # decidir si estamos en modo train (self.data ya está filtrado si fue instanciado con train=True)
        mode = getattr(self, 'mode', None)
        if mode is None:
            is_train = (self.data.iloc[idx]['split'] == 'train') or getattr(self, 'train', False)
        else:
            is_train = (mode == 'train')

        # aplica transform
        if self.transform:
            # views = self.transform(image_pil)
            # seg_views = self.transform(seg_pil)
            views, seg_views = self.transform(image = image, mask = segm)
            seg_views = [s.unsqueeze(0) if torch.is_tensor(s) and s.dim() == 2 else s for s in seg_views]

            # print("VIEWSSS:", views.shape)
            # En SMUrF se esperan 3 vistas durante entrenamiento: [weak, aug1, aug2]
            if is_train:
                if not (isinstance(views, (list, tuple)) and len(views) == 3):
                    raise ValueError("En modo train, el transform debe devolver una lista/tupla de 3 tensores: [im_w, im_q, im_k].")
                return (views, seg_views), label

            # En eval/memory devolvemos una única vista (la 'weak' / primera)
            out = self.transform(image=image, mask=segm)
            im = out["image"][0]
            m  = out["mask"]
            im = im.unsqueeze(0); m = m.unsqueeze(0)
            # print("EVAL IMAGE SHAPE:", im.shape, m.shape)
            return im, label

        # fallback sin transform
        seg_single = transforms.ToTensor()(seg_pil)
        
        if is_train:
            return ([single, single, single], [seg_single, seg_single, seg_single]), label
        return (single, seg_single), label



class TrainTask(object):
    torch.set_default_dtype(torch.double)
    single_view = False
    l2_normalize = True

    def __init__(self, opt):
        self.opt = opt

        self.verbose = is_root_worker()
        total_batch_size = opt.batch_size * opt.acc_grd_step
        if dist.is_initialized():
            total_batch_size *= dist.get_world_size()
        opt.learning_rate = opt.learning_rate * (total_batch_size / 256)
        if opt.resume_epoch > 0:
            opt.run_name = opt.resume_name
        self.cur_epoch = 1
        self.logger = LoggerX(save_root=osp.join('./ckpt', opt.run_name),
                              enable_wandb=opt.wandb,
                              config=opt,
                              project=opt.project_name,
                              entity=opt.entity,
                              name=opt.run_name)
        self.feature_extractor = None
        self.set_loader()
        self.set_model()
        self.scaler = NativeScalerWithGradNormCount(amp=opt.amp)
        self.logger.append(self.scaler, name='scaler')

    @staticmethod
    def build_default_options():
        parser = argparse.ArgumentParser('Default arguments for training of different methods')

        parser.add_argument('--save_freq', type=int, default=50, help='save frequency')
        parser.add_argument('--test_freq', type=int, default=50, help='test frequency')
        parser.add_argument('--wandb', help='wandb', action='store_true')
        parser.add_argument('--project_name', help='wandb project_name', type=str, default='TLC_SOA')
        parser.add_argument('--entity', help='wandb project_name', type=str, default='arumota_bivl2ab')
        parser.add_argument('--run_name', type=str, help='each run name')

        parser.add_argument('--num_workers', type=int, default=1, help='num of workers to use')
        parser.add_argument('--resume_epoch', type=int, default=0, help='number of training epochs')
        parser.add_argument('--resume_name', type=str)
        parser.add_argument('--local_rank', default=0, type=int)
        parser.add_argument('--seed', default=0, type=int)
        parser.add_argument('--eval_metric', nargs='+', type=str,
                            default=['nmi', 'acc', 'ari'], help='evaluation metric NMI ACC ARI')

        # optimization
        parser.add_argument('--weight_decay', type=np.double, default=1e-4, help='weight decay')
        parser.add_argument('--momentum', type=np.double, default=0.9, help='momentum')
        parser.add_argument('--amp', help='amp', action='store_true')
        # parser.add_argument('--encoder_name', type=str, help='the type of encoder', default='bigresnet18')
        parser.add_argument('--encoder_name', type=str, help='the type of encoder', default='spd_head_module')
        parser.add_argument('--batch_size', type=int, default=64, help='batch_size')
        parser.add_argument('--epochs', type=int, default=1000, help='number of training epochs')

        # learning rate
        parser.add_argument('--learning_rate', type=np.double, default=0.05, help='base learning rate')
        parser.add_argument('--learning_eta_min', type=np.double, default=0.01, help='base learning rate')
        parser.add_argument('--lr_decay_gamma', type=np.double, default=0.1)
        parser.add_argument('--lr_decay_milestone', nargs='+', type=int, default=[60, 80])
        parser.add_argument('--step_lr', help='step_lr', action='store_true')

        parser.add_argument('--acc_grd_step', help='acc_grd_step', type=int, default=1)
        parser.add_argument('--warmup_epochs', type=int, default=100, help='warmup epochs')
        parser.add_argument('--dist', help='use  for clustering', action='store_true')
        parser.add_argument('--num_devices', type=int, default=-1, help='warmup epochs')

        # dataset
        parser.add_argument('--whole_dataset', action='store_true', help='use whole dataset')
        parser.add_argument('--pin_memory', action='store_true', help='pin_memory for dataloader')
        parser.add_argument('--dataset', type=str, default='LIDC', help='dataset')
        parser.add_argument('--data_folder', type=str, default='/Data/Datasets/Lungs/CSVs',
                            help='path to custom dataset')
        parser.add_argument('--label_file', type=str, default=None, help='path to label file (numpy format)')
        parser.add_argument('--img_size', type=int, default=32, help='parameter for RandomResizedCrop')
        parser.add_argument('--num_cluster', type=int, help='num_cluster')
        parser.add_argument('--test_resized_crop', action='store_true', help='imagenet test transform')
        parser.add_argument('--resized_crop_scale', type=np.double, help='randomresizedcrop scale', default=0.08)
        parser.add_argument('--guided_test', action='store_true', help='enable guided-label test pipeline')
        parser.add_argument('--guided_test_only', action='store_true',
                            help='load a saved checkpoint, run only the guided test, and exit')
        parser.add_argument('--train_noise', type=np.double, default=0.1,
                            help='synthetic label-noise ratio used in the training split')
        parser.add_argument('--r_test', type=np.double, default=0.6, help='ratio of guided labels corrupted during test')
        parser.add_argument('--test_noise_seed', type=int, default=42, help='seed for guided test corruption')
        parser.add_argument('--theta_d', type=np.double, default=0.7, help='decision threshold for accepting guided labels')
        parser.add_argument('--guidance_weight', type=np.double, default=0.3, help='weighted guided fusion coefficient')
        parser.add_argument('--guided_decision_mode', type=str, default='weighted', choices=['strict', 'weighted'], help='final guided decision mode')
        parser.add_argument('--guided_export_root', type=str,
                            default='/Data/arumota/2026_Uncertainty_SMUrF',
                            help='root directory used to save guided-test CSV folders')

        parser.add_argument('--model_name', type=str, help='the type of method', default='supcon')
        parser.add_argument('--use_gaussian_blur', help='use_gaussian_blur', action='store_true')
        parser.add_argument('--save_checkpoints', help='save_checkpoints', action='store_true')

        # SSL setting
        parser.add_argument('--feat_dim', type=int, default=2048, help='projection feat_dim')
        parser.add_argument('--data_resample', help='data_resample', action='store_true')
        parser.add_argument('--reassign', type=int, help='reassign kmeans', default=1)

        return parser

    @staticmethod
    def build_options():
        pass

    def build_dataloader(self,
                     dataset_name,
                     transform,
                     batch_size,
                     drop_last=False,
                     shuffle=False,
                     sampler=False,   # renombrado para evitar colisión
                     train=False,
                     memory=False,
                     data_resample=False,
                     label_file=None,
                     guided_test_override=None):

        opt = self.opt
        data_root = opt.data_folder

        if guided_test_override is None:
            guided_test = bool(getattr(opt, 'guided_test', False)) and (not train) and (not memory)
        else:
            guided_test = bool(guided_test_override) and (not train) and (not memory)

        train_noise = float(getattr(opt, 'train_noise', 0.1))
        r_test = float(getattr(opt, 'r_test', 0.0))
        test_noise_seed = int(getattr(opt, 'test_noise_seed', 0))

        if not 0.0 <= train_noise <= 1.0:
            raise ValueError(f'train_noise must be in [0, 1], got {train_noise}')
        if not 0.0 <= r_test <= 1.0:
            raise ValueError(f'r_test must be in [0, 1], got {r_test}')

        if(train == True):
            dataset = LungNoduleDataset(data_root, transform=transform, train=train,
                                        type_dataset='noisy', noise_ratio=0.0, noise_seed=42,
                                        guided_test=False, r_test=0.0, test_noise_seed=0)
            # dataset = LungNoduleDataset(data_root, transform=transform, train=train,
            #                 type_dataset='noisy', noise_ratio=train_noise, noise_seed=42,
            #                 guided_test=False, r_test=0.0, test_noise_seed=0)

        else:
            dataset = LungNoduleDataset(data_root, transform=transform, train=train, type_dataset='clean',
                                        guided_test=guided_test, r_test=r_test, test_noise_seed=test_noise_seed)
        
        if memory:
            dataset.mode = 'memory'
        else:
            dataset.mode = 'train' if train else 'eval'

        if guided_test:
            print('Guided test enabled')
            print(f'Test samples: {len(dataset)}')
            print(f'Synthetic guided-label noise ratio: {r_test}')
            print(f'Synthetic noisy guided labels: {len(dataset.noisy_test_indices)}/{len(dataset)}')
            print(f'Guided test seed: {test_noise_seed}')
        

        # si quieres las labels que correspondan al dataloader construído:
        if memory:
            # en tu caso llamas build_dataloader(..., train=True, memory=True)
            # entonces las etiquetas correspondientes deberían ser las del split 'train'
            labels = dataset.get_labels_array(split='train')
        else:
            labels = dataset.get_labels_array(split='train' if train else 'test')

        # Igual que en el template original: en el loader de TRAIN (pero no en memory) necesitamos devolver índices
        # para que SMUrF pueda mantener pseudo-labels por muestra.
        with_indices = train and (not memory)
        if with_indices:
            dataset = dataset_with_indices(dataset)

        # sampler_obj = None
        if sampler:
            if dist.is_initialized():
                from utils.sampler import RandomSampler
                if shuffle and data_resample:
                    num_iter = len(dataset) // (batch_size * dist.get_world_size())
                    sampler = RandomSampler(dataset=dataset, batch_size=batch_size, num_iter=num_iter,
                                                restore_iter=0, weights=None, replacement=True, seed=0, shuffle=True)
                else:
                    sampler = torch.utils.data.distributed.DistributedSampler(dataset, shuffle=shuffle)
            else:
                sampler = None

        prefetch_factor = 2
        persistent_workers = True
        
        dataloader = torch.utils.data.DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=(False if sampler is not None else shuffle),
            num_workers=opt.num_workers,
            pin_memory=opt.pin_memory,
            sampler=sampler,
            drop_last=drop_last,
            persistent_workers=persistent_workers,
            prefetch_factor=prefetch_factor
        )


        return dataloader, labels, sampler

    def train_transform(self, normalize):
        '''
        simclr transform
        :param normalize:
        :return:
        '''
        opt = self.opt

        def normalize_image(image: np.ndarray) -> np.ndarray:
            image = image.astype(np.double)
            min_val, max_val = image.min(), image.max()
            if max_val > min_val:
                image = (image - min_val) / (max_val - min_val)
            else:
                image = image - min_val
            return image

        def zscore_tensor(t: torch.Tensor):
            mean, std = t.mean(), t.std()
            if std < 1e-6:
                return t - mean
            return (t - mean) / (t.std() + 1e-6)

        def zscore_pil(img):
            """
            Aplica normalización Z-score a una imagen PIL.
            Convierte a double temporalmente, calcula media y std en escala [0,1],
            y devuelve una nueva PIL.Image normalizada.
            """
            # Convertir PIL → NumPy (double)
            arr = np.array(img).astype(np.double)

            mean, std = arr.mean(), arr.std()
            if std < 1e-6:
                arr = arr - mean
            else:
                arr = (arr - mean) / (std + 1e-6)

            # Escalar de nuevo a [0,255] y convertir a uint8 para regresar a PIL
            arr = ((arr - arr.min()) / (arr.max() - arr.min() + 1e-6) * 255).astype(np.uint8)
            
            # Volver a PIL
            from PIL import Image
            return Image.fromarray(arr)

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

        train_transform = A.Compose(train_transform)
        if not self.single_view:
            train_transform = TwoCropTransform(train_transform)
            print("Using TwoCropTransform for training augmentation.")
            print("TRAIN TRANSFORM:", train_transform)
        return train_transform

    def test_transform(self, normalize):
        opt = self.opt

        def resize(image):
            size = (opt.img_size, opt.img_size)
            if image.size == size:
                return image
            return image.resize(size)

        def normalize_image(image: np.ndarray) -> np.ndarray:
            # image = image.astype(np.double)
            min_val, max_val = image.min(), image.max()
            if max_val > min_val:
                image = (image - min_val) / (max_val - min_val)
            else:
                image = image - min_val
            return image

        def zscore_tensor(t: torch.Tensor):
            mean, std = t.mean(), t.std()
            if std < 1e-6:
                return t - mean
            return (t - mean) / (t.std() + 1e-6)

        def zscore_pil(img):
            """
            Aplica normalización Z-score a una imagen PIL.
            Convierte a double temporalmente, calcula media y std en escala [0,1],
            y devuelve una nueva PIL.Image normalizada.
            """
            # Convertir PIL → NumPy (double)
            arr = np.array(img).astype(np.double)

            mean, std = arr.mean(), arr.std()
            if std < 1e-6:
                arr = arr - mean
            else:
                arr = (arr - mean) / (std + 1e-6)

            # Escalar de nuevo a [0,255] y convertir a uint8 para regresar a PIL
            arr = ((arr - arr.min()) / (arr.max() - arr.min() + 1e-6) * 255).astype(np.uint8)
            
            # Volver a PIL
            from PIL import Image
            return Image.fromarray(arr)

        test_transform = []
        # if opt.test_resized_crop:
        #     test_transform += [transforms.Resize(32), transforms.CenterCrop(224)]
        test_transform += [
            # resize,
            # transforms.Lambda(lambda img: normalize_image(img))
            # normalize_image
            # zscore_pil,
            # transforms.RandomResizedCrop(size=opt.img_size, scale=(opt.resized_crop_scale, 1.)),
            # transforms.RandomHorizontalFlip(),
            # transforms.RandomRotation(8),
            ToTensorV2(),
            # zscore_tensor
        ]        

        test_transform = A.Compose(test_transform)
        return test_transform

    @staticmethod
    def normalize(dataset_name):
        normalize_params = {
            'mnist': [(0.1307,), (0.3081,)],
            'cifar10': [(0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)],
            'cifar20': [(0.5071, 0.4867, 0.4408), (0.2675, 0.2565, 0.2761)],
            'cifar100': [(0.5071, 0.4867, 0.4408), (0.2675, 0.2565, 0.2761)],
            'imagenet': [(0.485, 0.456, 0.406), (0.229, 0.224, 0.225)],
            # 'LIDC': [(0.485, 0.456, 0.406), (0.229, 0.224, 0.225)],
        }
        if dataset_name not in normalize_params.keys():
            mean, std = normalize_params['imagenet']
            print(f'Dataset {dataset_name} does not exist in normalize_params,'
                  f' use default normalizations: mean {str(mean)}, std {str(std)}.')
        else:
            mean, std = normalize_params[dataset_name]

        normalize = transforms.Normalize(mean=mean, std=std, inplace=True)
        return normalize

    def set_loader(self):
        opt = self.opt

        # normalize = self.normalize(opt.dataset)
        normalize = opt.dataset

        train_transform = self.train_transform(normalize)
        self.logger.msg_str(f'set train transform... \n {str(train_transform)}')

        train_loader, labels, sampler = self.build_dataloader(
            dataset_name=opt.dataset,
            transform=train_transform,
            batch_size=opt.batch_size,
            shuffle=True,
            drop_last=True,
            sampler=True,
            train=True,
            memory=False,
            data_resample=opt.data_resample,
            label_file=opt.label_file)

        # Test train loader
        print("DEBUG build_dataloader train: dataset length:", len(train_loader))
        print("DEBUG build_dataloader train: labels len:", len(labels))
        # it = iter(train_loader)
        # images, labels = next(it)
        # print("train images type:", type(images), "len:", len(images))
        # for i, v in enumerate(images):
        #     print("train view", i, "shape:", v.shape)
        # print("train labels:", labels.shape)


        if sampler is None:
            sampler = train_loader.sampler
        self.logger.msg_str(f'set train dataloader with {len(train_loader)} iterations...')

        test_transform = self.test_transform(normalize)
        self.logger.msg_str(f'set test transform... \n {str(test_transform)}')

        if 'imagenet' in opt.dataset:
            if not opt.test_resized_crop:
                warnings.warn('ImageNet should center crop during testing...')
        # Keep the original test loader strictly model-only. SMUrF.evaluate() expects
        # batches with the original two-item structure: (image, clean_label).
        test_loader = self.build_dataloader(opt.dataset,
                                            test_transform,
                                            train=False,
                                            sampler=True,
                                            shuffle=False,
                                            memory=False,
                                            drop_last=False,
                                            batch_size=opt.batch_size,
                                            guided_test_override=False)[0]

        # Build a second loader only for the guided-label test. This prevents the
        # guided metadata from changing SMUrF's pseudo-labeling/evaluation pipeline.
        guided_test_loader = None
        if bool(getattr(opt, 'guided_test', False)):
            guided_test_loader = self.build_dataloader(opt.dataset,
                                                       test_transform,
                                                       train=False,
                                                       sampler=True,
                                                       shuffle=False,
                                                       memory=False,
                                                       drop_last=False,
                                                       batch_size=opt.batch_size,
                                                       guided_test_override=True)[0]

        # Test test loader
        print("DEBUG build_dataloader test: dataset length:", len(test_loader))
        print("DEBUG build_dataloader test: labels len:", len(labels))
        # it = iter(test_loader)
        # images, labels = next(it)
        # print("test images type:", type(images), "len:", len(images))
        # for i, v in enumerate(images):
        #     print("test view", i, "shape:", v.shape)
        # print("test labels:", labels.shape)
        # self.logger.msg_str(f'set test dataloader with {len(test_loader)} iterations...')

        memory_loader = self.build_dataloader(opt.dataset,
                                              test_transform,
                                              train=True,
                                              batch_size=opt.batch_size,
                                              shuffle=False,
                                              drop_last=False,
                                              sampler=True,
                                              memory=True,
                                              label_file=opt.label_file)[0]

        # test memory loader (o test loader)
        print("DEBUG build_dataloader memory: dataset length:", len(memory_loader))
        print("DEBUG build_dataloader memory: labels len:", len(labels))
        # it2 = iter(memory_loader)
        # images2, labels2 = next(it2)
        # print("memory images type:", type(images2))
        # if isinstance(images2, (list, tuple)):
        #     print("memory first element shape:", images2[0].shape)
        # else:
        #     print("memory shape:", images2.shape)
        # print("memory labels:", labels2.shape)

        self.logger.msg_str(f'set memory dataloader with {len(memory_loader)} iterations...')

       

        self.test_loader = test_loader
        self.guided_test_loader = guided_test_loader
        self.memory_loader = memory_loader
        self.train_loader = train_loader
        self.sampler = sampler
        self.iter_per_epoch = len(train_loader)
        self.num_classes = len(np.unique(labels[labels >= 0]))
        print("El numero de clases esss:", self.num_classes, np.unique(labels[labels >= 0]))
        print("Los labels sonnnn:", labels)
        self.num_samples = len(labels)
        # self.gt_labels = torch.from_numpy(labels).cuda()
        if isinstance(labels, torch.Tensor):
            self.gt_labels = labels.cuda()
        else:
            self.gt_labels = torch.from_numpy(labels).cuda()
        self.num_cluster = self.num_classes if opt.num_cluster is None else opt.num_cluster
        opt.num_cluster = self.num_cluster
        self.psedo_labels = torch.zeros((self.num_samples,)).long().cuda()

        self.logger.msg_str('load {} images...'.format(self.num_samples))

    @staticmethod
    def _ratio_tag(value):
        value = float(value)
        return f'{value:g}'

    def _set_guided_test_modules(self):
        if not hasattr(self, 'tcl'):
            raise AttributeError(
                'The guided test expects the SMUrF/SMUrF wrapper in self.tcl.'
            )

        model = self.tcl.module if hasattr(self.tcl, 'module') else self.tcl

        if not hasattr(model, 'encoder_q') or not hasattr(model, 'classifier_q'):
            raise AttributeError(
                'The loaded SMUrF model must expose encoder_q and classifier_q.'
            )

        self.feature_extractor = model.encoder_q
        self.classifier = model.classifier_q

    def _run_guided_test(self, n_iter):
        self._set_guided_test_modules()
        # Call TrainTask.test directly so SMUrF.test() may remain unchanged.
        return TrainTask.test(self, n_iter)

    def fit(self):
        opt = self.opt
        if opt.resume_epoch > 0:
            self.logger.load_checkpoints(opt.resume_epoch)

        n_iter = self.iter_per_epoch * opt.resume_epoch + 1

        if bool(getattr(opt, 'guided_test_only', False)):
            if not bool(getattr(opt, 'guided_test', False)):
                raise ValueError('guided_test_only=True requires guided_test=True')
            if int(opt.resume_epoch) <= 0:
                raise ValueError(
                    'guided_test_only=True requires resume_epoch > 0 so a saved checkpoint can be loaded'
                )

            self.cur_epoch = int(opt.resume_epoch)
            print('\n' + '=' * 80)
            print('SMUrF GUIDED-TEST-ONLY MODE')
            print(f'Resume run:       {opt.resume_name}')
            print(f'Checkpoint epoch: {self.cur_epoch}')
            print(f'Train noise:      {float(getattr(opt, "train_noise", 0.1))}')
            print(f'Test noise:       {float(getattr(opt, "r_test", 0.0))}')
            print('=' * 80 + '\n')

            self._run_guided_test(n_iter)
            torch.cuda.empty_cache()
            return

        self.cur_epoch = int(opt.resume_epoch + 1)
        # training routine
        self.progress_bar = tqdm.tqdm(total=self.iter_per_epoch * opt.epochs, disable=not self.verbose, initial=n_iter)

        # if n_iter == 1:
        #     self.psedo_labeling(n_iter)
        #     self.test(n_iter)
        self.psedo_labeling(n_iter)
        while True:
            self.sampler.set_epoch(self.cur_epoch)
            for inputs in self.train_loader:
                inputs, indices = convert_to_cuda(inputs)
                self.adjust_learning_rate(n_iter)
                # print("DEBUG: in train, inputs type:", type(inputs), "shape:", inputs.shape, "indices shape:", indices.shape, "n_iter:", n_iter)
                self.train(inputs, indices, n_iter)
                self.progress_bar.refresh()
                self.progress_bar.update()
                n_iter += 1

            cur_epoch = self.cur_epoch
            self.logger.msg([cur_epoch, ], n_iter)

            apply_kmeans = (self.cur_epoch % opt.reassign) == 0
            if (self.cur_epoch % opt.test_freq == 0) or (self.cur_epoch % opt.save_freq == 0) or apply_kmeans:
                if opt.save_checkpoints:
                    self.logger.checkpoints(int(self.cur_epoch))

            if apply_kmeans:
                self.psedo_labeling(n_iter)

            if (self.cur_epoch % opt.test_freq == 0) or apply_kmeans:
                if bool(getattr(opt, 'guided_test', False)):
                    self._run_guided_test(n_iter)
                else:
                    self.test(n_iter)
                torch.cuda.empty_cache()

            self.cur_epoch += 1

            if self.cur_epoch > opt.epochs:
                break

    def set_model(opt):
        pass

    @torch.no_grad()
    def test(self, n_iter):
        opt = self.opt
        if opt.whole_dataset:
            return

        if bool(getattr(opt, 'guided_test', False)):
            encoder = getattr(self, 'feature_extractor', None)
            classifier = getattr(self, 'classifier', None)
            if encoder is None or classifier is None:
                raise AttributeError('guided_test requires both feature_extractor and classifier to be set on TrainTask')

            guided_loader = getattr(self, 'guided_test_loader', None)
            if guided_loader is None:
                raise AttributeError(
                    'guided_test=True requires self.guided_test_loader to be constructed in set_loader()'
                )

            train_noise = float(getattr(opt, 'train_noise', 0.1))
            r_test = float(getattr(opt, 'r_test', 0.0))
            export_root = str(getattr(
                opt,
                'guided_export_root',
                '/Data/arumota/2026_Uncertainty_SMUrF'
            ))
            export_dir = osp.join(
                export_root,
                f'test_labels_TR{self._ratio_tag(train_noise)}_TES{self._ratio_tag(r_test)}'
            )

            results = test_with_weighted_guidance(
                guided_loader,
                encoder,
                classifier,
                int(self.cur_epoch),
                opt,
                export_dir=export_dir
            )
            self.logger.msg([results['selected_final_acc']], n_iter)
            return

        test_features, test_labels = extract_features(self.feature_extractor, self.test_loader)
        if hasattr(self, 'mem_data') and self.mem_data['epoch'] == self.cur_epoch:
            mem_features, mem_labels = self.mem_data['features'], self.mem_data['labels']
        else:
            mem_features, mem_labels = extract_features(self.feature_extractor, self.memory_loader)
            if self.l2_normalize:
                mem_features.div_(torch.linalg.norm(mem_features, dim=1, ord=2, keepdim=True))
        if self.l2_normalize:
            test_features.div_(torch.linalg.norm(test_features, dim=1, ord=2, keepdim=True))

        from utils.knn_monitor import knn_monitor
        knn_acc = knn_monitor(
            mem_features,
            mem_labels,
            test_features,
            test_labels,
            knn_k=20,
            knn_t=0.07)
        self.logger.msg([knn_acc, ], n_iter)

    def train(self, inputs, indices, n_iter):
        pass

    def cosine_annealing_LR(self, n_iter):
        opt = self.opt

        epoch = n_iter / self.iter_per_epoch
        max_lr = opt.learning_rate
        min_lr = max_lr * opt.learning_eta_min
        # warmup
        if epoch < opt.warmup_epochs:
            # lr = (max_lr - min_lr) * epoch / opt.warmup_epochs + min_lr
            lr = opt.learning_rate * epoch / opt.warmup_epochs
        else:
            lr = min_lr + 0.5 * (max_lr - min_lr) * (1 + np.cos((epoch - opt.warmup_epochs) * np.pi / opt.epochs))
        return lr

    def step_LR(self, n_iter):
        opt = self.opt
        lr = opt.learning_rate
        epoch = n_iter / self.iter_per_epoch
        if epoch < opt.warmup_epochs:
            # lr = (max_lr - min_lr) * epoch / opt.warmup_epochs + min_lr
            lr = opt.learning_rate * epoch / opt.warmup_epochs
        else:
            for milestone in opt.lr_decay_milestone:
                lr *= opt.lr_decay_gamma if epoch >= milestone else 1.
        return lr

    def adjust_learning_rate(self, n_iter):
        opt = self.opt
        if opt.step_lr:
            lr = self.step_LR(n_iter)
        else:
            lr = self.cosine_annealing_LR(n_iter)

        for i in range(len(self.optimizer.param_groups)):
            self.optimizer.param_groups[i]['lr'] = lr
        self.logger.msg([lr, ], n_iter)

    def clustering(self, features, n_clusters):
        opt = self.opt

        kwargs = {
            'metric': 'cosine' if self.l2_normalize else 'euclidean',
            'distributed': True,
            'random_state': 0,
            'n_clusters': n_clusters,
            'verbose': True
        }
        clustering_model = torch_clustering.PyTorchKMeans(init='k-means++', max_iter=300, tol=1e-4, **kwargs)

        psedo_labels = clustering_model.fit_predict(features)
        cluster_centers = clustering_model.cluster_centers_
        return psedo_labels, cluster_centers

    @torch.no_grad()
    def psedo_labeling(self, n_iter):
        opt = self.opt

        torch.cuda.empty_cache()
        self.logger.msg_str('Generating the psedo-labels')

        mem_features, mem_labels = extract_features(self.feature_extractor, self.memory_loader)
        if self.l2_normalize:
            # mem_features = F.normalize(mem_features, dim=1)
            mem_features.div_(torch.linalg.norm(mem_features, dim=1, ord=2, keepdim=True))

        psedo_labels, cluster_centers = self.clustering(mem_features, self.num_cluster)
        dist.barrier()
        global_std = torch.std(mem_features, dim=0).mean()

        self.logger.msg_str(torch.unique(psedo_labels.cpu(), return_counts=True))
        self.logger.msg_str(torch.unique(mem_labels.long().cpu(), return_counts=True))

        results = torch_clustering.evaluate_clustering(mem_labels.cpu().numpy(),
                                                       psedo_labels.cpu().numpy(),
                                                       eval_metric=opt.eval_metric,
                                                       phase='ema_train')
        results['global_std'] = global_std
        self.logger.msg(results, n_iter)

        dist.broadcast(psedo_labels, src=0)
        dist.broadcast(cluster_centers, src=0)

        self.psedo_labels.copy_(psedo_labels)
        self.cluster_centers = cluster_centers
        self.mem_data = {
            'features': mem_features,
            'labels': mem_labels,
            'epoch': self.cur_epoch
        }

        if opt.data_resample:
            counts = torch.unique(psedo_labels.cpu(), return_counts=True)[1]
            weights = torch.zeros(psedo_labels.size()).double()
            for l in range(counts.size(0)):
                weights[psedo_labels == l] = psedo_labels.size(0) / counts[l]
            self.sampler.set_weights(weights)
            self.logger.msg_str(f'set the weights of train dataloader as {weights.cpu().numpy()}')

        torch.cuda.empty_cache()

    def collect_params(self, *models, exclude_bias_and_bn=True):
        param_list = []
        for model in models:
            for name, param in model.named_parameters():
                param_dict = {
                    'name': name,
                    'params': param,
                }
                if exclude_bias_and_bn and any(s in name for s in ['bn', 'bias']):
                    param_dict.update({'weight_decay': 0., 'lars_exclude': True})
                param_list.append(param_dict)
        return param_list


def _safe_auc(y_true, y_score):
    y_true_np = np.asarray(y_true)
    y_score_np = np.asarray(y_score)
    if len(np.unique(y_true_np)) < 2:
        return 0.5
    try:
        return metrics.roc_auc_score(y_true_np, y_score_np)
    except ValueError:
        return 0.5


def _safe_specificity(y_true, y_pred):
    cm = metrics.confusion_matrix(np.asarray(y_true), np.asarray(y_pred), labels=[0, 1])
    denom = cm[0, 0] + cm[0, 1]
    return float(cm[0, 0] / denom) if denom > 0 else 0.0


def test_with_weighted_guidance(testloader, encoder, classifier, epoch, opt, export_dir=None):
    encoder.eval()
    classifier.eval()

    theta_d = float(getattr(opt, 'theta_d', 0.5))
    guidance_weight = float(getattr(opt, 'guidance_weight', 0.5))
    guided_decision_mode = str(getattr(opt, 'guided_decision_mode', 'strict')).lower()
    r_test = float(getattr(opt, 'r_test', 0.0))

    if export_dir is None:
        train_noise = float(getattr(opt, 'train_noise', 0.1))
        export_root = str(getattr(
            opt,
            'guided_export_root',
            '/Data/arumota/2026_Uncertainty_SMUrF'
        ))
        export_dir = osp.join(
            export_root,
            f'test_labels_TR{train_noise:g}_TES{r_test:g}'
        )

    device = next(encoder.parameters()).device
    sample_rows = []

    with torch.no_grad():
        for batch in tqdm.tqdm(testloader, desc='Test with Weighted Guidance'):
            if len(batch) == 5:
                data, clean_label, guided_label, is_guided_label_noisy, sample_index = batch
            elif len(batch) == 4:
                data, clean_label, guided_label, is_guided_label_noisy = batch
                sample_index = torch.arange(clean_label.size(0), device=clean_label.device)
            else:
                raise ValueError('Guided test loader must return 4 or 5 items per batch')

            data = data.to(device)
            clean_label = clean_label.long().to(device)
            guided_label = guided_label.long().to(device)
            is_guided_label_noisy = torch.as_tensor(is_guided_label_noisy, device=device)
            sample_index = torch.as_tensor(sample_index, device=device)

            logits = classifier(encoder(data))
            probabilities = torch.softmax(logits, dim=1)
            model_prediction = probabilities.argmax(dim=1)
            malignant_probability = probabilities[:, 1]
            benign_probability = probabilities[:, 0]

            guided_class_confidence = probabilities.gather(1, guided_label.view(-1, 1)).squeeze(1)
            accept_guidance = guided_class_confidence > theta_d
            final_prediction_strict = torch.where(accept_guidance, guided_label, model_prediction)

            weighted_malignant_probability = (
                guidance_weight * guided_label.float() + (1.0 - guidance_weight) * malignant_probability
            ).clamp(0.0, 1.0)
            final_prediction_weighted = torch.floor(weighted_malignant_probability + 0.5).long()

            if guided_decision_mode == 'strict':
                final_prediction = final_prediction_strict
                selected_score = malignant_probability
            elif guided_decision_mode == 'weighted':
                final_prediction = final_prediction_weighted
                selected_score = weighted_malignant_probability
            else:
                raise ValueError(
                    f"Unsupported guided_decision_mode: {guided_decision_mode}. Expected 'strict' or 'weighted'."
                )

            for i in range(data.size(0)):
                sample_rows.append({
                    'sample_index': int(sample_index[i].item()),
                    'clean_label': int(clean_label[i].item()),
                    'guided_label': int(guided_label[i].item()),
                    'is_guided_label_noisy': bool(is_guided_label_noisy[i].item()) if torch.is_tensor(is_guided_label_noisy) else bool(is_guided_label_noisy[i]),
                    'model_probability_benign': float(benign_probability[i].item()),
                    'model_probability_malignant': float(malignant_probability[i].item()),
                    'model_prediction': int(model_prediction[i].item()),
                    'guided_class_confidence': float(guided_class_confidence[i].item()),
                    'theta_d': theta_d,
                    'accept_guidance': bool(accept_guidance[i].item()),
                    'guidance_weight': guidance_weight,
                    'weighted_malignant_probability': float(weighted_malignant_probability[i].item()),
                    'final_prediction_strict': int(final_prediction_strict[i].item()),
                    'final_prediction_weighted': int(final_prediction_weighted[i].item()),
                    'guided_decision_mode': guided_decision_mode,
                    'final_prediction': int(final_prediction[i].item()),
                    'selected_score': float(selected_score[i].item()),
                })

    df = pd.DataFrame(sample_rows)
    y_true = df['clean_label'].to_numpy()

    def _metrics_for(pred_col, score_col=None):
        y_pred = df[pred_col].to_numpy()
        precision, recall, _, _ = metrics.precision_recall_fscore_support(y_true, y_pred, average='weighted', zero_division=0.0)
        result = {
            'accuracy': float(metrics.accuracy_score(y_true, y_pred)),
            'precision': float(precision),
            'recall': float(recall),
            'f1': float(metrics.f1_score(y_true, y_pred, average='weighted', zero_division=0.0)),
            'specificity': float(_safe_specificity(y_true, y_pred)),
            'confusion_matrix': metrics.confusion_matrix(y_true, y_pred, labels=[0, 1]),
        }
        if score_col is not None:
            result['auc'] = float(_safe_auc(y_true, df[score_col].to_numpy()))
        return result

    model_metrics = _metrics_for('model_prediction', 'model_probability_malignant')
    strict_metrics = _metrics_for('final_prediction_strict', 'model_probability_malignant')
    weighted_metrics = _metrics_for('final_prediction_weighted', 'weighted_malignant_probability')
    selected_metrics = _metrics_for('final_prediction', 'selected_score')

    accept_mask = df['accept_guidance'].to_numpy(dtype=bool)
    relabel_mask = ~accept_mask
    accept_count = int(accept_mask.sum())
    relabel_count = int(relabel_mask.sum())
    total_samples = max(len(df), 1)

    accept_correct = int((df.loc[accept_mask, 'final_prediction_strict'] == df.loc[accept_mask, 'clean_label']).sum()) if accept_count > 0 else 0
    relabel_correct = int((df.loc[relabel_mask, 'final_prediction_strict'] == df.loc[relabel_mask, 'clean_label']).sum()) if relabel_count > 0 else 0

    guided_label_accuracy = float(metrics.accuracy_score(y_true, df['guided_label'].to_numpy()))
    model_guided_agreement = float(np.mean(df['model_prediction'].to_numpy() == df['guided_label'].to_numpy()))
    strict_weighted_agreement = float(np.mean(df['final_prediction_strict'].to_numpy() == df['final_prediction_weighted'].to_numpy()))
    noisy_guided_count = int(df['is_guided_label_noisy'].sum())

    print("\n" + "=" * 80)
    print("GUIDED-LABEL TEST METRICS SUMMARY")
    print("=" * 80)
    print(f"Test samples:                  {total_samples}")
    print(f"Synthetic guided-label noise:  {noisy_guided_count}/{total_samples} ({100.0 * noisy_guided_count / total_samples:.1f}%)")
    print(f"Guided-label accuracy:         {guided_label_accuracy:.4f}")
    print(f"Model-only accuracy:           {model_metrics['accuracy']:.4f}")
    print(f"Strict guided accuracy:        {strict_metrics['accuracy']:.4f}")
    print(f"Weighted guided accuracy:      {weighted_metrics['accuracy']:.4f}")
    print(f"Selected final accuracy:       {selected_metrics['accuracy']:.4f}")
    print(f"Accepted guided labels:        {accept_count} ({100.0 * accept_count / total_samples:.1f}%)")
    print(f"Relabeled samples:             {relabel_count} ({100.0 * relabel_count / total_samples:.1f}%)")
    print(f"Accuracy among accepted:       {accept_correct / accept_count:.4f}" if accept_count > 0 else "Accuracy among accepted:       n/a")
    print(f"Accuracy among relabeled:      {relabel_correct / relabel_count:.4f}" if relabel_count > 0 else "Accuracy among relabeled:      n/a")
    print(f"Model/guided agreement:        {model_guided_agreement:.4f}")
    print(f"Strict/weighted agreement:     {strict_weighted_agreement:.4f}")
    print(f"Model AUC:                     {model_metrics.get('auc', 0.5):.4f}")
    print(f"Weighted AUC:                  {weighted_metrics.get('auc', 0.5):.4f}")
    print("=" * 80 + "\n")

    os.makedirs(export_dir, exist_ok=True)
    csv_name = (
        f"guided_test_results_rtest_{r_test:.2f}_epoch{int(epoch)}"
        f"_theta_{theta_d:.2f}_weight_{guidance_weight:.2f}.csv"
    )
    csv_path = osp.join(export_dir, csv_name)
    df.to_csv(csv_path, index=False)

    print('\n[SMUrF Guided Test] CSV saved successfully:')
    print(osp.abspath(csv_path))

    return {
        'model_metrics': model_metrics,
        'strict_metrics': strict_metrics,
        'weighted_metrics': weighted_metrics,
        'selected_metrics': selected_metrics,
        'selected_final_acc': selected_metrics['accuracy'],
        'guided_label_accuracy': guided_label_accuracy,
        'accept_count': accept_count,
        'relabel_count': relabel_count,
        'accept_accuracy': accept_correct / accept_count if accept_count > 0 else 0.0,
        'relabel_accuracy': relabel_correct / relabel_count if relabel_count > 0 else 0.0,
        'model_guided_agreement': model_guided_agreement,
        'strict_weighted_agreement': strict_weighted_agreement,
        'noisy_guided_count': noisy_guided_count,
        'csv_path': csv_path,
        'sample_data': df,
    }
