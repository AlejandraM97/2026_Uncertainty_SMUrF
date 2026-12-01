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
from sklearn.mixture import GaussianMixture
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
                 test_noise_seed: int = 0, test_reader: str = None):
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
        self.test_reader = test_reader
        if test_reader is not None and test_reader not in ('R1', 'R2', 'R3', 'R4'):
            raise ValueError('test_reader must be R1, R2, R3, R4 or None')
        if self.guided_test and test_reader is not None and self.r_test != 0.0:
            raise ValueError('Radiologist-guided test requires r_test=0.0 (no added noise)')

        # self.data = self.data[self.data["label_type"].isin(["Clean label", "Clean agreement"])]#, "Noisy agreement"])]
        self.data = self.data[self.data["label_type"].isin(["Clean label", "Clean agreement", "Noisy agreement", "Noisy label"])]

        self.data = self.data[
            ~(
                (self.data['label_type'] == 'Clean label') &
                (self.data['agreement'] == 0) 
            )
        ].reset_index(drop=True)
        self.data = self.data[
            ~(
                # (self.data['label_type'] == 'Clean label') &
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

        # Keep the original test positions for comparison across readers.
        self.original_test_indices = np.arange(len(self.data))
        self.reader_n_available = len(self.data)
        if self.mode == 'eval' and self.guided_test and self.test_reader is not None:
            if self.test_reader not in self.data.columns:
                raise ValueError(f'Missing radiologist column: {self.test_reader}')
            # Preserve the original mapping: 1/2 -> 0, 4/5 -> 1, 3 -> -1.
            # No random labels and no MMV substitution for missing guidance.
            valid = self.data[self.test_reader].isin([0, 1]).to_numpy()
            self.reader_n_valid = int(valid.sum())
            print(f'{self.test_reader}: {self.reader_n_valid}/{self.reader_n_available} valid test labels; '
                  f'{self.reader_n_available - self.reader_n_valid} cases decided by model alone')

        #Devolver el agreement del test
        print(f"Number of malignancies on test: \n {self.data.groupby('split')['malignancy_agg'].value_counts()}")
        # print(f"Number of data on the test:\n {self.data.groupby('malignancy_agg').count()['folder']}")
        self.clean_label = self.data["MMV"].astype(int).tolist()
        self.lidc_label = list(self.clean_label)
        self.guided_label = list(self.clean_label)
        self.is_guided_label_noisy = [False] * len(self.data)
        self.noisy_test_indices = set()
        if self.mode == 'eval' and self.guided_test and self.test_reader is not None:
            # Missing and indeterminate reader labels are represented by -1.
            # They are never replaced with MMV for guidance.
            self.guided_label = self.data[self.test_reader].where(
                self.data[self.test_reader].isin([0, 1]), -1
            ).astype(int).tolist()
            # Existing flag now records valid reader/MMV disagreement.
            self.is_guided_label_noisy = [
                reader in (0, 1) and reader != reference
                for reader, reference in zip(self.guided_label, self.clean_label)
            ]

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
                    label_val = int(row['MMV'])
                else:
                    mmv = int(row['MMV'])
                    # si todos los R son iguales y coinciden con mmv -> forzar la etiqueta opuesta
                    if (mmv in r_values) and all(x == mmv for x in r_values):
                        label_val = 1 - mmv
                    else:
                        # determinismo: usar RNG con semilla combinada (seed + i) para elegir entre r_values
                        rng = np.random.RandomState(self.noise_seed + i)
                        label_val = int(rng.choice(r_values))
            else:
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
                label_val = int(self.data.iloc[idx]['MMV'])
            else:
                mmv = int(self.data.iloc[idx]['MMV'])
                if (mmv in r_values) and all(x == mmv for x in r_values):
                    label_val = 1 - mmv
                else:
                    rng = np.random.RandomState(self.noise_seed + idx)
                    label_val = int(rng.choice(r_values))
        else:
            label_val = int(self.data.iloc[idx]['MMV'])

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
        parser.add_argument('--r_test', type=np.double, default=0.4, help='ratio of guided labels corrupted during test')
        parser.add_argument('--test_reader', type=str, default=None, choices=['R1', 'R2', 'R3', 'R4'],
                            help='radiologist used as test guidance; requires r_test=0.0')
        parser.add_argument('--test_noise_seed', type=int, default=42, help='seed for guided test corruption')
        parser.add_argument('--theta_d', type=np.double, default=0.7, help='decision threshold for accepting guided labels')
        parser.add_argument('--guidance_weight', type=np.double, default=0.3, help='weighted guided fusion coefficient')
        parser.add_argument(
            '--gmm_clean_threshold',
            type=np.double,
            default=0.5,
            help='posterior P(clean|loss) threshold used by the hard GMM consensus'
        )
        parser.add_argument(
            '--gmm_reg_covar',
            type=np.double,
            default=1e-6,
            help='regularization added to the covariance of each train GMM component'
        )
        parser.add_argument(
            '--gmm_n_init',
            type=int,
            default=10,
            help='number of initializations used to fit each class-wise train GMM'
        )
        parser.add_argument(
            '--guided_decision_mode',
            type=str,
            default='weighted',
            choices=['strict', 'weighted', 'gmm_strict', 'gmm_adaptive'],
            help='final guided decision mode; all alternatives are still exported to CSV'
        )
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
                            type_dataset='noisy', noise_ratio=train_noise, noise_seed=42,
                            guided_test=False, r_test=0.0, test_noise_seed=0)

        else:
            dataset = LungNoduleDataset(data_root, transform=transform, train=train, type_dataset='clean',
                                        guided_test=guided_test, r_test=r_test, test_noise_seed=test_noise_seed,
                                        test_reader=getattr(opt, 'test_reader', None) if guided_test else None)
        
        if memory:
            dataset.mode = 'memory'
        else:
            dataset.mode = 'train' if train else 'eval'

        if guided_test:
            print('Guided test enabled')
            print(f'Guidance source: {dataset.test_reader or "synthetic/MMV"}')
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

        if (
            not hasattr(model, 'encoder_q')
            or not hasattr(model, 'classifier_q')
            or not hasattr(model, 'projector_q')
        ):
            raise AttributeError(
                'The loaded SMUrF model must expose encoder_q, '
                'classifier_q, and projector_q.'
            )

        self.feature_extractor = model.encoder_q
        self.classifier = model.classifier_q
        self.projector = model.projector_q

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
    def fit_and_export_train_gmm(self, export_dir, epoch):
        """
        Fit a class-wise two-component GMM using the TRAIN/MEMORY split at
        the current checkpoint.

        The scalar modeled by the GMM follows the same construction used by
        the TCL/SMUrF noise detector:

            context centers = soft_assignments.T @ normalized_features
            context probability = softmax(feature @ center.T / temperature)
            loss_i = -P(context = observed_train_label_i | x_i)

        The loss is min-max normalized using TRAIN statistics. For each
        observed class, the lower-mean Gaussian is defined as the clean
        component and the higher-mean Gaussian as the noisy component.
        """

        encoder = getattr(self, 'feature_extractor', None)
        classifier = getattr(self, 'classifier', None)

        if encoder is None or classifier is None:
            raise AttributeError(
                'fit_and_export_train_gmm requires feature_extractor and classifier.'
            )

        os.makedirs(export_dir, exist_ok=True)

        encoder.eval()
        classifier.eval()

        projector = getattr(self, 'projector', None)
        if projector is None:
            raise AttributeError(
                'fit_and_export_train_gmm requires projector_q so the '
                'GMM uses the same projected representation as TCL.noise_detect.'
            )

        projector.eval()

        local_projected_features = []
        local_soft_assignments = []
        local_observed_labels = []

        for inputs in tqdm.tqdm(
            self.memory_loader,
            desc='Extract train representations for GMM',
            disable=not self.verbose,
        ):
            images, batch_labels = convert_to_cuda(
                inputs
            )

            encoder_outputs = encoder(
                images.double()
            )
            classifier_logits = classifier(
                encoder_outputs
            )
            projected_features = F.normalize(
                projector(encoder_outputs),
                dim=1,
            )

            local_projected_features.append(
                projected_features
            )
            local_soft_assignments.append(
                torch.softmax(
                    classifier_logits,
                    dim=1,
                )
            )
            local_observed_labels.append(
                batch_labels.long()
            )

        projected_features = torch.cat(
            local_projected_features,
            dim=0,
        )
        train_soft_assignments = torch.cat(
            local_soft_assignments,
            dim=0,
        )
        memory_labels = torch.cat(
            local_observed_labels,
            dim=0,
        ).reshape(-1)

        # With one GPU this is already the complete memory split. The current
        # experiments use nproc_per_node=1. A clear error is preferable to
        # silently fitting a rank-local GMM in a multi-rank run.
        if (
            dist.is_initialized()
            and dist.get_world_size() > 1
        ):
            raise RuntimeError(
                'Train GMM export currently requires one distributed rank. '
                'Run guided_test_only with --nproc_per_node=1.'
            )

        device = projected_features.device

        if projected_features.ndim != 2:
            raise ValueError(
                'The GMM reliability model expects a 2-D projected feature '
                f'matrix, but received shape {tuple(projected_features.shape)}.'
            )

        if len(projected_features) != len(memory_labels):
            raise ValueError(
                'The number of train projected features and train labels '
                'does not match.'
            )

        if train_soft_assignments.shape[1] != int(self.num_cluster):
            raise ValueError(
                'Classifier output size and num_cluster differ: '
                f'{train_soft_assignments.shape[1]} vs {self.num_cluster}.'
            )

        centers = F.normalize(
            train_soft_assignments.T.mm(
                projected_features
            ),
            dim=1,
        )

        temperature = float(
            getattr(self.opt, 'temp', 1.0)
        )
        if temperature <= 0:
            raise ValueError(
                f'The GMM context temperature must be positive, got {temperature}.'
            )

        context_logits = (
            projected_features.mm(centers.T)
            / temperature
        )
        context_assignments = torch.softmax(
            context_logits,
            dim=1,
        )

        sample_indices = torch.arange(
            memory_labels.size(0),
            device=device,
        )
        raw_losses_tensor = -context_assignments[
            sample_indices,
            memory_labels,
        ]

        raw_losses = (
            raw_losses_tensor
            .detach()
            .cpu()
            .numpy()
            .astype(np.float64)
        )

        observed_labels = (
            memory_labels
            .detach()
            .cpu()
            .numpy()
            .astype(np.int64)
        )

        loss_min = float(raw_losses.min())
        loss_max = float(raw_losses.max())
        loss_range = max(loss_max - loss_min, 1e-12)

        normalized_losses = (
            raw_losses - loss_min
        ) / loss_range

        number_of_classes = int(self.num_cluster)
        means = np.full(
            (number_of_classes, 2),
            np.nan,
            dtype=np.float64,
        )
        variances = np.full_like(means, np.nan)
        weights = np.full_like(means, np.nan)
        clean_component = np.full(
            number_of_classes,
            -1,
            dtype=np.int64,
        )
        noisy_component = np.full(
            number_of_classes,
            -1,
            dtype=np.int64,
        )
        class_counts = np.zeros(
            number_of_classes,
            dtype=np.int64,
        )
        train_clean_probability = np.full(
            len(normalized_losses),
            np.nan,
            dtype=np.float64,
        )
        train_component_assignment = np.full(
            len(normalized_losses),
            -1,
            dtype=np.int64,
        )

        reg_covar = float(
            getattr(self.opt, 'gmm_reg_covar', 1e-6)
        )
        n_init = int(
            getattr(self.opt, 'gmm_n_init', 10)
        )

        for class_value in range(number_of_classes):
            class_mask = observed_labels == class_value
            class_losses = normalized_losses[
                class_mask
            ].reshape(-1, 1)
            class_counts[class_value] = int(
                class_mask.sum()
            )

            if len(class_losses) < 2:
                raise ValueError(
                    f'Class {class_value} contains fewer than two train samples; '
                    'a two-component GMM cannot be fitted.'
                )

            gm = GaussianMixture(
                n_components=2,
                covariance_type='full',
                random_state=0,
                reg_covar=reg_covar,
                n_init=n_init,
            )
            gm.fit(class_losses)

            class_means = gm.means_.reshape(-1)
            class_variances = (
                gm.covariances_
                .reshape(2, -1)[:, 0]
            )
            class_weights = gm.weights_.reshape(-1)

            clean_index = int(
                np.argmin(class_means)
            )
            noisy_index = int(
                np.argmax(class_means)
            )

            class_posteriors = gm.predict_proba(
                class_losses
            )

            means[class_value] = class_means
            variances[class_value] = class_variances
            weights[class_value] = class_weights
            clean_component[class_value] = clean_index
            noisy_component[class_value] = noisy_index
            train_clean_probability[class_mask] = (
                class_posteriors[:, clean_index]
            )
            train_component_assignment[class_mask] = (
                class_posteriors.argmax(axis=1)
            )

        parameter_path = osp.join(
            export_dir,
            f'gmm_train_parameters_epoch{int(epoch)}.npz'
        )

        parameter_payload = {
            'format_version': np.asarray([1], dtype=np.int64),
            'epoch': np.asarray([int(epoch)], dtype=np.int64),
            'means': means,
            'variances': variances,
            'stds': np.sqrt(variances),
            'weights': weights,
            'clean_component': clean_component,
            'noisy_component': noisy_component,
            'loss_min': np.asarray([loss_min], dtype=np.float64),
            'loss_max': np.asarray([loss_max], dtype=np.float64),
            'centers': (
                centers.detach().cpu().numpy().astype(np.float64)
            ),
            'temperature': np.asarray(
                [temperature],
                dtype=np.float64,
            ),
            'class_counts': class_counts,
            # Extra audit arrays used by the notebook.
            'train_raw_losses': raw_losses,
            'train_normalized_losses': normalized_losses,
            'train_observed_labels': observed_labels,
            'train_clean_probability': train_clean_probability,
            'train_component_assignment': train_component_assignment,
        }

        np.savez(
            parameter_path,
            **parameter_payload,
        )

        print('\n[SMUrF GMM] Train reliability parameters saved:')
        print(osp.abspath(parameter_path))
        print('[SMUrF GMM] means:\n', means)
        print('[SMUrF GMM] standard deviations:\n', np.sqrt(variances))
        print('[SMUrF GMM] weights:\n', weights)
        print('[SMUrF GMM] clean components:', clean_component)
        print('[SMUrF GMM] noisy components:', noisy_component)

        parameter_payload['parameter_path'] = parameter_path
        return parameter_payload

    @torch.no_grad()
    def test(self, n_iter):
        opt = self.opt
        if opt.whole_dataset:
            return

        if bool(getattr(opt, 'guided_test', False)):
            encoder = getattr(self, 'feature_extractor', None)
            classifier = getattr(self, 'classifier', None)
            projector = getattr(self, 'projector', None)
            if (
                encoder is None
                or classifier is None
                or projector is None
            ):
                raise AttributeError(
                    'guided_test requires feature_extractor, classifier, '
                    'and projector to be set on TrainTask'
                )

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
                (f'test_labels_TR{self._ratio_tag(train_noise)}_{opt.test_reader}'
                 if getattr(opt, 'test_reader', None) else
                 f'test_labels_TR{self._ratio_tag(train_noise)}_TES{self._ratio_tag(r_test)}')
            )

            gmm_parameters = self.fit_and_export_train_gmm(
                export_dir=export_dir,
                epoch=int(self.cur_epoch),
            )

            results = test_with_weighted_guidance(
                guided_loader,
                encoder,
                classifier,
                int(self.cur_epoch),
                opt,
                export_dir=export_dir,
                gmm_parameters=gmm_parameters,
                projector=projector,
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



def _gmm_test_reliability(
    projected_features,
    guided_label,
    model_prediction,
    malignant_probability,
    gmm_parameters,
    clean_threshold,
):
    """
    Apply the TRAIN-fitted class-wise GMM to a test batch.

    Each test sample is evaluated only under the GMM associated with its
    current guided class. The posterior probability of the lower-mean
    component is interpreted as P(clean | normalized disagreement loss).
    """

    if gmm_parameters is None:
        raise ValueError(
            'gmm_parameters are required for GMM-guided test consensus.'
        )

    device = projected_features.device
    dtype = projected_features.dtype

    centers = torch.as_tensor(
        gmm_parameters['centers'],
        device=device,
        dtype=dtype,
    )
    means = torch.as_tensor(
        gmm_parameters['means'],
        device=device,
        dtype=dtype,
    )
    variances = torch.as_tensor(
        gmm_parameters['variances'],
        device=device,
        dtype=dtype,
    ).clamp_min(1e-12)
    weights = torch.as_tensor(
        gmm_parameters['weights'],
        device=device,
        dtype=dtype,
    ).clamp_min(1e-12)
    clean_component = torch.as_tensor(
        gmm_parameters['clean_component'],
        device=device,
        dtype=torch.long,
    )
    noisy_component = torch.as_tensor(
        gmm_parameters['noisy_component'],
        device=device,
        dtype=torch.long,
    )

    temperature = float(
        np.asarray(
            gmm_parameters['temperature']
        ).reshape(-1)[0]
    )
    loss_min = float(
        np.asarray(
            gmm_parameters['loss_min']
        ).reshape(-1)[0]
    )
    loss_max = float(
        np.asarray(
            gmm_parameters['loss_max']
        ).reshape(-1)[0]
    )
    loss_range = max(loss_max - loss_min, 1e-12)

    normalized_features = F.normalize(
        projected_features,
        dim=1,
    )
    context_assignments = torch.softmax(
        normalized_features.mm(centers.T)
        / temperature,
        dim=1,
    )

    batch_indices = torch.arange(
        guided_label.size(0),
        device=device,
    )
    raw_loss = -context_assignments[
        batch_indices,
        guided_label,
    ]
    normalized_loss = (
        raw_loss - loss_min
    ) / loss_range

    sample_means = means[guided_label]
    sample_variances = variances[guided_label]
    sample_weights = weights[guided_label]

    value = normalized_loss.unsqueeze(1)
    log_component_density = (
        torch.log(sample_weights)
        - 0.5 * torch.log(
            2.0
            * torch.tensor(
                np.pi,
                device=device,
                dtype=dtype,
            )
            * sample_variances
        )
        - 0.5
        * (
            (value - sample_means) ** 2
            / sample_variances
        )
    )

    posterior = torch.softmax(
        log_component_density,
        dim=1,
    )

    sample_clean_component = clean_component[
        guided_label
    ]
    sample_noisy_component = noisy_component[
        guided_label
    ]

    gmm_clean_probability = posterior.gather(
        1,
        sample_clean_component.unsqueeze(1),
    ).squeeze(1)
    gmm_noise_probability = posterior.gather(
        1,
        sample_noisy_component.unsqueeze(1),
    ).squeeze(1)

    component_density = torch.exp(
        log_component_density
    )
    gmm_clean_density = component_density.gather(
        1,
        sample_clean_component.unsqueeze(1),
    ).squeeze(1)
    gmm_noisy_density = component_density.gather(
        1,
        sample_noisy_component.unsqueeze(1),
    ).squeeze(1)

    assigned_raw_component = posterior.argmax(
        dim=1
    )
    assigned_clean = (
        assigned_raw_component
        == sample_clean_component
    )

    # Hard/strict reliability consensus.
    retain_guidance = (
        gmm_clean_probability
        >= float(clean_threshold)
    )
    final_prediction_gmm_strict = torch.where(
        retain_guidance,
        guided_label,
        model_prediction,
    )

    # Adaptive probabilistic consensus.
    adaptive_malignant_probability = (
        gmm_clean_probability
        * guided_label.float()
        + (
            1.0 - gmm_clean_probability
        )
        * malignant_probability
    ).clamp(0.0, 1.0)

    final_prediction_gmm_adaptive = (
        adaptive_malignant_probability
        >= 0.5
    ).long()

    return {
        'gmm_raw_loss': raw_loss,
        'gmm_normalized_loss': normalized_loss,
        'gmm_loss_outside_train_range': (
            (normalized_loss < 0.0)
            | (normalized_loss > 1.0)
        ),
        'gmm_clean_probability': gmm_clean_probability,
        'gmm_noise_probability': gmm_noise_probability,
        'gmm_clean_density': gmm_clean_density,
        'gmm_noisy_density': gmm_noisy_density,
        'gmm_assigned_raw_component': assigned_raw_component,
        'gmm_assigned_clean_component': assigned_clean,
        'gmm_retain_guidance': retain_guidance,
        'final_prediction_gmm_strict': final_prediction_gmm_strict,
        'gmm_adaptive_weight': gmm_clean_probability,
        'gmm_adaptive_malignant_probability': adaptive_malignant_probability,
        'final_prediction_gmm_adaptive': final_prediction_gmm_adaptive,
    }


def test_with_weighted_guidance(
    testloader,
    encoder,
    classifier,
    epoch,
    opt,
    export_dir=None,
    gmm_parameters=None,
    projector=None,
):
    encoder.eval()
    classifier.eval()

    if projector is None:
        raise ValueError(
            'projector_q is required to apply the train-fitted GMM.'
        )
    projector.eval()

    theta_d = float(
        getattr(opt, 'theta_d', 0.5)
    )
    guidance_weight = float(
        getattr(opt, 'guidance_weight', 0.5)
    )
    gmm_clean_threshold = float(
        getattr(opt, 'gmm_clean_threshold', 0.5)
    )
    guided_decision_mode = str(
        getattr(
            opt,
            'guided_decision_mode',
            'weighted',
        )
    ).lower()
    r_test = float(
        getattr(opt, 'r_test', 0.0)
    )

    if not 0.0 <= gmm_clean_threshold <= 1.0:
        raise ValueError(
            'gmm_clean_threshold must be in [0, 1].'
        )

    if export_dir is None:
        train_noise = float(
            getattr(opt, 'train_noise', 0.1)
        )
        export_root = str(
            getattr(
                opt,
                'guided_export_root',
                '/Data/arumota/2026_Uncertainty_SMUrF',
            )
        )
        export_dir = osp.join(
            export_root,
            (f'test_labels_TR{train_noise:g}_{opt.test_reader}'
             if getattr(opt, 'test_reader', None) else
             f'test_labels_TR{train_noise:g}_TES{r_test:g}'),
        )

    if gmm_parameters is None:
        raise ValueError(
            'The guided GMM pipeline requires train-fitted GMM parameters.'
        )

    device = next(encoder.parameters()).device
    sample_rows = []

    with torch.no_grad():
        for batch in tqdm.tqdm(
            testloader,
            desc='Test with guided and GMM consensus',
        ):
            if len(batch) == 5:
                (
                    data,
                    clean_label,
                    guided_label,
                    is_guided_label_noisy,
                    sample_index,
                ) = batch
            elif len(batch) == 4:
                (
                    data,
                    clean_label,
                    guided_label,
                    is_guided_label_noisy,
                ) = batch
                sample_index = torch.arange(
                    clean_label.size(0),
                    device=clean_label.device,
                )
            else:
                raise ValueError(
                    'Guided test loader must return 4 or 5 items per batch.'
                )

            data = data.to(device)
            clean_label = clean_label.long().to(device)
            guided_label = guided_label.long().to(device)
            is_guided_label_noisy = torch.as_tensor(
                is_guided_label_noisy,
                device=device,
            )
            sample_index = torch.as_tensor(
                sample_index,
                device=device,
            )

            encoder_features = encoder(data)
            projected_features = F.normalize(
                projector(encoder_features),
                dim=1,
            )
            logits = classifier(
                encoder_features
            )
            probabilities = torch.softmax(
                logits,
                dim=1,
            )
            model_prediction = probabilities.argmax(
                dim=1
            )
            malignant_probability = probabilities[:, 1]
            benign_probability = probabilities[:, 0]

            # No reader decision for -1: use the model's predicted class only
            # as an internal safe index, never as a radiologist annotation.
            has_guidance = (guided_label >= 0)
            effective_guidance = torch.where(
                has_guidance, guided_label, model_prediction
            )
            # Original two guided rules are retained for backward compatibility.
            guided_class_confidence = probabilities.gather(
                1,
                effective_guidance.view(-1, 1),
            ).squeeze(1)
            accept_guidance = (
                (guided_class_confidence > theta_d) & has_guidance
            )
            final_prediction_strict = torch.where(
                accept_guidance,
                effective_guidance,
                model_prediction,
            )

            weighted_malignant_probability = (
                guidance_weight
                * effective_guidance.float()
                + (
                    1.0 - guidance_weight
                )
                * malignant_probability
            ).clamp(0.0, 1.0)
            final_prediction_weighted = (
                weighted_malignant_probability
                >= 0.5
            ).long()

            gmm_result = _gmm_test_reliability(
                projected_features=projected_features,
                guided_label=effective_guidance,
                model_prediction=model_prediction,
                malignant_probability=malignant_probability,
                gmm_parameters=gmm_parameters,
                clean_threshold=gmm_clean_threshold,
            )

            if guided_decision_mode == 'strict':
                final_prediction = (
                    final_prediction_strict
                )
                selected_score = (
                    malignant_probability
                )
            elif guided_decision_mode == 'weighted':
                final_prediction = (
                    final_prediction_weighted
                )
                selected_score = (
                    weighted_malignant_probability
                )
            elif guided_decision_mode == 'gmm_strict':
                final_prediction = gmm_result[
                    'final_prediction_gmm_strict'
                ]
                # Hard GMM strict has no unique continuous malignancy score.
                selected_score = (
                    malignant_probability
                )
            elif guided_decision_mode == 'gmm_adaptive':
                final_prediction = gmm_result[
                    'final_prediction_gmm_adaptive'
                ]
                selected_score = gmm_result[
                    'gmm_adaptive_malignant_probability'
                ]
            else:
                raise ValueError(
                    f'Unsupported guided_decision_mode: '
                    f'{guided_decision_mode}.'
                )

            # For an indeterminate reader, every decision method falls back
            # to the model. The GMM is not interpreted for that sample.
            final_prediction_weighted = torch.where(
                has_guidance, final_prediction_weighted, model_prediction
            )
            weighted_malignant_probability = torch.where(
                has_guidance, weighted_malignant_probability, malignant_probability
            )
            for name in ('final_prediction_gmm_strict', 'final_prediction_gmm_adaptive'):
                gmm_result[name] = torch.where(
                    has_guidance, gmm_result[name], model_prediction
                )
            gmm_result['gmm_adaptive_malignant_probability'] = torch.where(
                has_guidance, gmm_result['gmm_adaptive_malignant_probability'],
                malignant_probability
            )
            final_prediction = torch.where(
                has_guidance, final_prediction, model_prediction
            )
            selected_score = torch.where(
                has_guidance, selected_score, malignant_probability
            )

            for i in range(data.size(0)):
                assigned_component_name = (
                    'clean'
                    if bool(
                        gmm_result[
                            'gmm_assigned_clean_component'
                        ][i].item()
                    )
                    else 'noisy'
                )

                sample_rows.append(
                    {
                        'sample_index': int(
                            sample_index[i].item()
                        ),
                        'clean_label': int(
                            clean_label[i].item()
                        ),
                        'guided_label': int(
                            guided_label[i].item()
                        ),
                        'is_guided_label_noisy': bool(
                            is_guided_label_noisy[i].item()
                        ),
                        'model_probability_benign': float(
                            benign_probability[i].item()
                        ),
                        'model_probability_malignant': float(
                            malignant_probability[i].item()
                        ),
                        'model_prediction': int(
                            model_prediction[i].item()
                        ),
                        'guided_class_confidence': float(
                            guided_class_confidence[i].item()
                        ),
                        'theta_d': theta_d,
                        'accept_guidance': bool(
                            accept_guidance[i].item()
                        ),
                        'guidance_weight': guidance_weight,
                        'weighted_malignant_probability': float(
                            weighted_malignant_probability[i].item()
                        ),
                        'final_prediction_strict': int(
                            final_prediction_strict[i].item()
                        ),
                        'final_prediction_weighted': int(
                            final_prediction_weighted[i].item()
                        ),
                        # GMM reliability information.
                        'gmm_raw_loss': float(
                            gmm_result[
                                'gmm_raw_loss'
                            ][i].item()
                        ),
                        'gmm_normalized_loss': float(
                            gmm_result[
                                'gmm_normalized_loss'
                            ][i].item()
                        ),
                        'gmm_loss_outside_train_range': bool(
                            gmm_result[
                                'gmm_loss_outside_train_range'
                            ][i].item()
                        ),
                        'gmm_clean_probability': float(
                            gmm_result[
                                'gmm_clean_probability'
                            ][i].item()
                        ),
                        'gmm_noise_probability': float(
                            gmm_result[
                                'gmm_noise_probability'
                            ][i].item()
                        ),
                        'gmm_clean_density': float(
                            gmm_result[
                                'gmm_clean_density'
                            ][i].item()
                        ),
                        'gmm_noisy_density': float(
                            gmm_result[
                                'gmm_noisy_density'
                            ][i].item()
                        ),
                        'gmm_assigned_raw_component': int(
                            gmm_result[
                                'gmm_assigned_raw_component'
                            ][i].item()
                        ),
                        'gmm_assigned_component': (
                            assigned_component_name
                        ),
                        'gmm_clean_threshold': (
                            gmm_clean_threshold
                        ),
                        'gmm_retain_guidance': bool(
                            gmm_result[
                                'gmm_retain_guidance'
                            ][i].item()
                        ),
                        'final_prediction_gmm_strict': int(
                            gmm_result[
                                'final_prediction_gmm_strict'
                            ][i].item()
                        ),
                        'gmm_adaptive_weight': float(
                            gmm_result[
                                'gmm_adaptive_weight'
                            ][i].item()
                        ),
                        'gmm_adaptive_malignant_probability': float(
                            gmm_result[
                                'gmm_adaptive_malignant_probability'
                            ][i].item()
                        ),
                        'final_prediction_gmm_adaptive': int(
                            gmm_result[
                                'final_prediction_gmm_adaptive'
                            ][i].item()
                        ),
                        'guided_decision_mode': (
                            guided_decision_mode
                        ),
                        'final_prediction': int(
                            final_prediction[i].item()
                        ),
                        'selected_score': float(
                            selected_score[i].item()
                        ),
                    }
                )

    df = pd.DataFrame(sample_rows)
    if getattr(opt, 'test_reader', None):
        dataset = testloader.dataset
        df['test_reader'] = opt.test_reader
        df['original_test_index'] = [
            int(dataset.original_test_indices[i]) for i in df['sample_index']
        ]
        df['reader_n_available'] = dataset.reader_n_available
        df['reader_n_valid'] = dataset.reader_n_valid
        df['guidance_available'] = df['guided_label'].isin([0, 1])
        absent = ~df['guidance_available']
        # GMM attributes for -1 were computed using an internal safe index;
        # clear them so the CSV does not imply a radiologist-conditioned fit.
        gmm_cols = [c for c in df if c.startswith('gmm_')
                    and c != 'gmm_adaptive_malignant_probability']
        # df.loc[absent, gmm_cols + ['guided_class_confidence']] = np.nan
        for col in gmm_cols + ['guided_class_confidence']:
            if col == 'gmm_assigned_component':
                continue

            if pd.api.types.is_bool_dtype(df[col].dtype):
                df[col] = df[col].astype('boolean')
                df.loc[absent, col] = pd.NA

            elif pd.api.types.is_integer_dtype(df[col].dtype):
                df[col] = df[col].astype('Int64')
                df.loc[absent, col] = pd.NA

            else:
                df.loc[absent, col] = np.nan
        df.loc[absent, 'gmm_assigned_component'] = 'not_applicable'
        df.loc[absent, 'accept_guidance'] = False
        df.loc[absent, 'weighted_malignant_probability'] = df.loc[
            absent, 'model_probability_malignant'
        ]
        df.loc[absent, 'is_guided_label_noisy'] = False
        df['is_reader_disagreement'] = df['is_guided_label_noisy']
        df['synthetic_noise_added'] = False
    y_true = df['clean_label'].to_numpy(
        dtype=int
    )

    def _metrics_for(
        pred_col,
        score_col=None,
        valid_only=False,
    ):
        observed = df.loc[df['guidance_available']] if valid_only else df
        truth = observed['clean_label'].to_numpy(dtype=int)
        if not len(observed):
            return {'accuracy': np.nan, 'n': 0}
        y_pred = observed[pred_col].to_numpy(
            dtype=int
        )
        tn, fp, fn, tp = metrics.confusion_matrix(
            truth,
            y_pred,
            labels=[0, 1],
        ).ravel()

        result = {
            'accuracy': float(
                metrics.accuracy_score(
                    truth,
                    y_pred,
                )
            ),
            'balanced_accuracy': float(
                metrics.balanced_accuracy_score(
                    truth,
                    y_pred,
                )
            ),
            'precision': float(
                metrics.precision_score(
                    truth,
                    y_pred,
                    zero_division=0,
                )
            ),
            'sensitivity': float(
                metrics.recall_score(
                    truth,
                    y_pred,
                    zero_division=0,
                )
            ),
            'specificity': float(
                tn / (tn + fp)
            ) if (tn + fp) > 0 else np.nan,
            'npv': float(
                tn / (tn + fn)
            ) if (tn + fn) > 0 else np.nan,
            'f1': float(
                metrics.f1_score(
                    truth,
                    y_pred,
                    zero_division=0,
                )
            ),
            'mcc': float(
                metrics.matthews_corrcoef(
                    truth,
                    y_pred,
                )
            ),
            'cohen_kappa': float(
                metrics.cohen_kappa_score(
                    truth,
                    y_pred,
                )
            ),
            'tp': int(tp),
            'tn': int(tn),
            'fp': int(fp),
            'fn': int(fn),
            'confusion_matrix': metrics.confusion_matrix(
                truth,
                y_pred,
                labels=[0, 1],
            ),
        }

        if score_col is not None:
            score = df[score_col].to_numpy(
                dtype=float
            )
            result['auc'] = float(
                _safe_auc(
                    truth,
                    score,
                )
            )
            result['pr_auc'] = float(
                metrics.average_precision_score(
                    truth,
                    score,
                )
            )
            result['brier_score'] = float(
                metrics.brier_score_loss(
                    truth,
                    score,
                )
            )

        return result

    guided_metrics = _metrics_for(
        'guided_label',
        None,
        valid_only=bool(getattr(opt, 'test_reader', None)),
    )
    model_metrics = _metrics_for(
        'model_prediction',
        'model_probability_malignant',
    )
    strict_metrics = _metrics_for(
        'final_prediction_strict',
        None,
    )
    weighted_metrics = _metrics_for(
        'final_prediction_weighted',
        'weighted_malignant_probability',
    )
    gmm_strict_metrics = _metrics_for(
        'final_prediction_gmm_strict',
        None,
    )
    gmm_adaptive_metrics = _metrics_for(
        'final_prediction_gmm_adaptive',
        'gmm_adaptive_malignant_probability',
    )
    selected_metrics = _metrics_for(
        'final_prediction',
        (
            'gmm_adaptive_malignant_probability'
            if guided_decision_mode == 'gmm_adaptive'
            else 'selected_score'
        ),
    )

    guided_label_accuracy = float(
        guided_metrics['accuracy']
    )
    noisy_guided_count = int(
        df['is_guided_label_noisy'].sum()
    )
    total_samples = max(
        len(df),
        1,
    )

    guidance_count = int(df['guidance_available'].sum()) if getattr(opt, 'test_reader', None) else total_samples
    gmm_retained_count = int(df['gmm_retain_guidance'].sum())
    gmm_overridden_count = guidance_count - gmm_retained_count

    print('\n' + '=' * 80)
    print('GUIDED-LABEL AND GMM CONSENSUS SUMMARY')
    print('=' * 80)
    print(
        f'Test samples:                    {total_samples}'
    )
    print(
        ('Reader/MMV disagreement:       ' if getattr(opt, 'test_reader', None)
         else 'Synthetic guided-label noise:    ') +
        f'{noisy_guided_count}/{total_samples} '
        f'({100.0 * noisy_guided_count / total_samples:.1f}%)'
    )
    if getattr(opt, 'test_reader', None):
        print(f'Reader guidance available:       {guidance_count}/{total_samples}')
        print(f'Model-only for reader 3/missing: {total_samples - guidance_count}/{total_samples}')
    print(
        f'Initial guided-label accuracy:   '
        f'{guided_label_accuracy:.4f}'
    )
    print(
        f'Model-only accuracy:             '
        f'{model_metrics["accuracy"]:.4f}'
    )
    print(
        f'GMM strict accuracy:             '
        f'{gmm_strict_metrics["accuracy"]:.4f}'
    )
    print(
        f'GMM adaptive accuracy:           '
        f'{gmm_adaptive_metrics["accuracy"]:.4f}'
    )
    print(
        f'GMM guidance retained:           '
        f'{gmm_retained_count}/{guidance_count}'
    )
    print(
        f'GMM guidance overridden:         '
        f'{gmm_overridden_count}/{guidance_count}'
    )
    print(
        f'GMM losses outside train range:  '
        f'{int(df["gmm_loss_outside_train_range"].sum())}'
    )
    print(
        f'Model AUC:                       '
        f'{model_metrics.get("auc", np.nan):.4f}'
    )
    print(
        f'GMM adaptive AUC:                '
        f'{gmm_adaptive_metrics.get("auc", np.nan):.4f}'
    )
    print('=' * 80 + '\n')

    os.makedirs(
        export_dir,
        exist_ok=True,
    )
    csv_name = (
        (f'guided_test_results_{opt.test_reader}_rtest_{r_test:.2f}'
         if getattr(opt, 'test_reader', None) else
         f'guided_test_results_rtest_{r_test:.2f}') +
        f'_epoch{int(epoch)}'
        f'_theta_{theta_d:.2f}'
        f'_weight_{guidance_weight:.2f}.csv'
    )
    csv_path = osp.join(
        export_dir,
        csv_name,
    )
    df.to_csv(
        csv_path,
        index=False,
    )

    print('\n[SMUrF Guided Test] CSV saved successfully:')
    print(osp.abspath(csv_path))

    return {
        'guided_metrics': guided_metrics,
        'model_metrics': model_metrics,
        'strict_metrics': strict_metrics,
        'weighted_metrics': weighted_metrics,
        'gmm_strict_metrics': gmm_strict_metrics,
        'gmm_adaptive_metrics': gmm_adaptive_metrics,
        'selected_metrics': selected_metrics,
        'selected_final_acc': selected_metrics['accuracy'],
        'guided_label_accuracy': guided_label_accuracy,
        'gmm_retained_count': gmm_retained_count,
        'gmm_overridden_count': gmm_overridden_count,
        'noisy_guided_count': noisy_guided_count,
        'gmm_parameter_path': gmm_parameters.get(
            'parameter_path'
        ),
        'csv_path': csv_path,
        'sample_data': df,
    }
