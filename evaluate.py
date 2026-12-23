"""Reproducible CPU evaluation on labeled ImageNetV2 matched-frequency archive.
The evaluation selects files before inference, never based on predictions.
"""
import argparse, csv, json, random, tarfile, platform, statistics, hashlib
from pathlib import Path, PurePosixPath
from io import BytesIO
from PIL import Image
from model import MODELS,ROOT,preprocess,predict_tensor,warmup,stats,torch,timm,CONFIG


def main():
    p=argparse.ArgumentParser(); p.add_argument('--archive',required=True,type=Path); p.add_argument('--samples',type=int,default=300); p.add_argument('--seed',type=int,default=42); p.add_argument('--output',type=Path,default=ROOT/'results'); p.add_argument('--sample-examples',action='store_true'); args=p.parse_args()
    if args.samples<1: p.error('--samples must be positive')
    args.output.mkdir(parents=True,exist_ok=True)
    # Gather member names, select a fixed uniform subset, then extract only chosen files in a second sequential pass.
    candidates=[]
    with tarfile.open(args.archive,'r|*') as tar:
        for m in tar:
            part=PurePosixPath(m.name)
            if m.isfile() and part.suffix.lower() in {'.jpg','.jpeg','.png','.webp'} and part.parent.name.isdigit() and 0<=int(part.parent.name)<1000:
                candidates.append((m.name,int(part.parent.name)))
    if len(candidates)<args.samples: raise RuntimeError(f'Only {len(candidates)} valid labeled images found')
    selected=dict(random.Random(args.seed).sample(sorted(candidates),args.samples)); print(f'Found {len(candidates)} images; selected {len(selected)}',flush=True)
    rows=[]; warmup(); examples=0
    with tarfile.open(args.archive,'r|*') as tar:
        for m in tar:
            if m.name not in selected: continue
            with Image.open(BytesIO(tar.extractfile(m).read())) as im:
                x=preprocess(im)
                if args.sample_examples and examples<3:
                    img=im.convert('RGB'); img.thumbnail((800,800)); img.save(ROOT/'frontend'/'samples'/f'example-{examples+1}.jpg',quality=88); examples+=1
            row={'file':m.name,'target':selected[m.name]}
            # Alternate order to reduce warm-cache/order bias.
            specs=MODELS if len(rows)%2==0 else MODELS[::-1]
            for spec in specs:
                k=spec['id']; result=predict_tensor(k,x); top=result['top5']
                row.update({f'{k}_prediction':top[0]['index'],f'{k}_label':top[0]['label'],f'{k}_confidence':top[0]['confidence'],f'{k}_top1_correct':int(top[0]['index']==row['target']),f'{k}_top5_correct':int(any(t['index']==row['target'] for t in top)),f'{k}_ms':result['latency_ms']})
            rows.append(row)
            if len(rows)%50==0: print(f'{len(rows)}/{len(selected)}',flush=True)
    if len(rows)!=len(selected): raise RuntimeError('Missing selected files')
    results=[]
    for spec in MODELS:
        k=spec['id']; lat=[r[f'{k}_ms'] for r in rows]; s=stats(k)
        s.update(top1=round(100*sum(r[f'{k}_top1_correct'] for r in rows)/len(rows),2),top5=round(100*sum(r[f'{k}_top5_correct'] for r in rows)/len(rows),2),mean_ms=round(statistics.mean(lat),3),median_ms=round(statistics.median(lat),3),p95_ms=round(sorted(lat)[max(0,__import__('math').ceil(.95*len(lat))-1)],3))
        results.append(s)
    agreement=sum(r['swiftformer_prediction']==r['repvit_prediction'] for r in rows)
    cpu=platform.processor() or platform.machine()
    if Path('/proc/cpuinfo').exists():
        cpu=next((x.split(':',1)[1].strip() for x in Path('/proc/cpuinfo').read_text().splitlines() if x.startswith('model name')),cpu)
    summary=dict(status='measured',dataset='ImageNetV2 matched-frequency',source='https://huggingface.co/datasets/vaishaal/ImageNetV2',archive_images=len(candidates),samples=len(rows),unique_classes=len(set(selected.values())),seed=args.seed,device='CPU',cpu=cpu,threads=torch.get_num_threads(),torch_version=torch.__version__,timm_version=timm.__version__,preprocessing=CONFIG,timing='Forward pass only; batch size 1; three warmups; alternating order',agreement=round(100*agreement/len(rows),2),models=results)
    (args.output/'benchmark.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
    with (args.output/'predictions.csv').open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    print(json.dumps(summary,indent=2))

if __name__=='__main__': main()
