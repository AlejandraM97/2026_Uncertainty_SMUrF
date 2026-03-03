# -*- coding: UTF-8 -*-
'''
@Project : ProPos 
@File    : main.py
@Author  : Zhizhong Huang from Fudan University
@Homepage: https://hzzone.github.io/
@Date    : 2022/10/19 9:24 PM 
'''

import os
os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
os.environ["CUDA_VISIBLE_DEVICES"] = "0"

import torch
import torch.distributed as dist
import numpy as np
import random
from PIL import ImageFile
import sys
import yaml
import os.path as osp
from datetime import datetime

ImageFile.LOAD_TRUNCATED_IMAGES = True

from models.basic_template_nodules_SPD_CL_Seg_Dilat import TrainTask
# from models.basic_template_nodules_ResNet_CL_Seg_Dilat import TrainTask


from models import model_dict

if __name__ == '__main__':
    config_path = sys.argv[1]
    with open(config_path) as f:
        if hasattr(yaml, 'FullLoader'):
            configs = yaml.load(f.read(), Loader=yaml.FullLoader)
        else:
            configs = yaml.load(f.read())
    MODEL = model_dict[configs['model_name']]
    default_parser = TrainTask.build_default_options()
    default_opt, unknown_opt = default_parser.parse_known_args('')
    private_parser = MODEL.build_options()
    opt = private_parser.parse_args(unknown_opt, namespace=default_opt)

    if opt.run_name is None:
        opt.run_name = osp.basename(config_path)[:-4]
    opt.run_name = '{}-{}'.format(datetime.now().strftime("%Y_%m_%d_%H_%M_%S"), opt.run_name)
    for k in configs:
        setattr(opt, k, configs[k])
    if opt.dist:
        dist.init_process_group(backend='nccl', init_method='env://')
        torch.cuda.set_device(dist.get_rank())
    print("DEBUG:",
      "CUDA_VISIBLE_DEVICES=", os.getenv("CUDA_VISIBLE_DEVICES"),
      "LOCAL_WORLD_SIZE=", os.getenv("LOCAL_WORLD_SIZE"),
      "LOCAL_RANK=", os.getenv("LOCAL_RANK"),
      "device_count=", torch.cuda.device_count(),
      "CUDA available:", torch.cuda.is_available())
    if opt.num_devices > 0:
        # if you use torchrun to launch the training, LOCAL_WORLD_SIZE is automatically passed in
        # how many processes torchrun started on this node
        local_world_size = int(os.environ.get("LOCAL_WORLD_SIZE", 0)) or torch.cuda.device_count()
        opt.num_devices = local_world_size

        # map process → GPU
        local_rank = int(os.environ.get("LOCAL_RANK", 0))
        if torch.cuda.is_available() and torch.cuda.device_count() > 0:
            torch.cuda.set_device(local_rank)
        # assert opt.num_devices == torch.cuda.device_count()  # total batch size
    seed = opt.seed
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = True
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    model = MODEL(opt)
    model.fit()
