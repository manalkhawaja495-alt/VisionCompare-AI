"""Publish to YOUR account after local authentication. No tokens are stored here.
Creates two public model repositories and a public Docker Space.
"""
from pathlib import Path
from argparse import ArgumentParser
from huggingface_hub import HfApi
from model import MODELS, ROOT
import json

p=ArgumentParser();p.add_argument('--space-name',default='visioncompare-ai');p.add_argument('--confirm-public',action='store_true',help='Confirm publishing these repositories publicly');args=p.parse_args()
if not args.confirm_public: p.error('Read the README and use --confirm-public only when you are ready to publish publicly.')
api=HfApi();username=api.whoami()['name']; links={}
for spec in MODELS:
    key=spec['id']; repo=f'{username}/visioncompare-{key}'
    api.create_repo(repo_id=repo,repo_type='model',private=False,exist_ok=True)
    card=f'''---\nlibrary_name: timm\npipeline_tag: image-classification\nlicense: apache-2.0\n---\n# {spec['name']} : VisionCompare AI\n\nUnmodified pretrained checkpoint from [{spec['repo']}](https://huggingface.co/{spec['repo']}). This academic project reuses the authors’ pretrained ImageNet-1K model; no new training is claimed. See the original repository and paper for architecture details and license.\n\nInput: RGB, 224 x 224. Outputs: 1,000 ImageNet classes.\n\nLoad using `timm.create_model('hf_hub:{repo}', pretrained=True)`. The source model's config is retained.\n'''
    api.upload_file(path_or_fileobj=str(ROOT/'weights'/f'{key}.safetensors'),path_in_repo='model.safetensors',repo_id=repo,repo_type='model')
    api.upload_file(path_or_fileobj=str(ROOT/'weights'/'config'/f'{key}.json'),path_in_repo='config.json',repo_id=repo,repo_type='model')
    api.upload_file(path_or_fileobj=str(ROOT/'weights'/f'{key.upper()}-LICENSE.txt'),path_in_repo='LICENSE',repo_id=repo,repo_type='model')
    api.upload_file(path_or_fileobj=card.encode(),path_in_repo='README.md',repo_id=repo,repo_type='model')
    links[key]=f'https://huggingface.co/{repo}'
space=f'{username}/{args.space_name}'
api.create_repo(repo_id=space,repo_type='space',space_sdk='docker',private=False,exist_ok=True)
api.upload_folder(repo_id=space,repo_type='space',folder_path=ROOT,allow_patterns=['README.md','Dockerfile','.dockerignore','requirements.txt','app.py','model.py','weights/**','frontend/**','results/benchmark.json'])
links['space']=f'https://huggingface.co/spaces/{space}'
links['instructions']='Open the Space and wait for Running. Use the direct app URL shown by the Space menu; append /docs or /api/health to check the API.'
(ROOT/'docs'/'published_links.json').write_text(json.dumps(links,indent=2));print(json.dumps(links,indent=2))
