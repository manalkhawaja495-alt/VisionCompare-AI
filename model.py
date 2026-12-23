"""Shared inference pipeline. Both models receive exactly the same tensor."""
from pathlib import Path
from functools import lru_cache
from time import perf_counter
from threading import Lock
import os
import torch
import timm
from PIL import Image, ImageOps
from safetensors.torch import load_file
from timm.data import create_transform, ImageNetInfo

ROOT = Path(__file__).resolve().parent
WEIGHTS = ROOT / 'weights'
# Both checkpoints have the same published input data configuration.
MODELS = (
    {'id':'swiftformer','name':'SwiftFormer-S','architecture':'swiftformer_s.dist_in1k','paper_top1':78.5,'paper_params_m':6.1,'paper_gmacs':1.0,'repo':'timm/swiftformer_s.dist_in1k'},
    {'id':'repvit','name':'RepViT-M0.9','architecture':'repvit_m0_9.dist_300e_in1k','paper_top1':78.7,'paper_params_m':5.1,'paper_gmacs':0.8,'repo':'timm/repvit_m0_9.dist_300e_in1k'},
)
CONFIG = dict(input_size=(3,224,224),interpolation='bicubic',mean=(0.485,0.456,0.406),std=(0.229,0.224,0.225),crop_pct=0.95,crop_mode='center')
TRANSFORM = create_transform(**CONFIG, is_training=False)
LABELS = [ImageNetInfo().index_to_description(i).split(',')[0] for i in range(1000)]
LOCK = Lock()
torch.set_num_threads(max(1,int(os.environ.get('VISION_THREADS','2'))))

def preprocess(image):
    return TRANSFORM(ImageOps.exif_transpose(image).convert('RGB')).unsqueeze(0)

@lru_cache(maxsize=2)
def load_model(key):
    spec = next(x for x in MODELS if x['id']==key)
    filename = WEIGHTS / f'{key}.safetensors'
    if filename.exists():
        model = timm.create_model(spec['architecture'],pretrained=False)
        model.load_state_dict(load_file(str(filename)),strict=True)
    else:
        model = timm.create_model(spec['architecture'],pretrained=True)
    model.eval()
    return model

def stats(key):
    model=load_model(key)
    spec=next(x for x in MODELS if x['id']==key)
    filename=WEIGHTS/f'{key}.safetensors'
    return dict(spec,parameters=sum(p.numel() for p in model.parameters()),checkpoint_mib=round(filename.stat().st_size/2**20,3) if filename.exists() else None)

@torch.inference_mode()
def predict_tensor(key, tensor):
    m=load_model(key)
    start=perf_counter(); logits=m(tensor); elapsed=(perf_counter()-start)*1000
    probs=torch.softmax(logits,dim=1)[0]
    values,indices=probs.topk(5)
    top=[{'index':int(i),'label':LABELS[int(i)],'confidence':round(float(v)*100,4)} for v,i in zip(values,indices)]
    return {**stats(key),'latency_ms':round(elapsed,3),'top5':top,'label':top[0]['label'],'confidence':top[0]['confidence']}

@torch.inference_mode()
def warmup():
    x=torch.zeros(1,3,224,224)
    for spec in MODELS:
        m=load_model(spec['id'])
        for _ in range(3): m(x)

def compare(image):
    x=preprocess(image)
    with LOCK:
        return {'models':[predict_tensor(s['id'],x) for s in MODELS], 'input_size':[224,224],'device':'CPU','timing':'Model forward pass; excludes preprocessing and upload'}
