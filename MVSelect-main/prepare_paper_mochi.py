#!/usr/bin/env python3
"""Download MOCHI once, preserving original 3/4-image trials and dataset revision.
Run in a separate download environment; the GPU training environment is unchanged.
"""
from pathlib import Path
import argparse,hashlib,json,sys

def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def prepare(dataset,out,revision):
    out=Path(out);out.mkdir(parents=True,exist_ok=True);(out/'images').mkdir(exist_ok=True)
    rows=[];image_records={};ids=set()
    for index,trial in enumerate(dataset):
        images=trial['images'];oddity=int(trial['oddity_index'])
        if len(images) not in (3,4) or not 0<=oddity<len(images):raise ValueError(f'Unsupported trial {index}: {len(images)} images, oddity {oddity}')
        key=(str(trial['dataset']),str(trial['condition']),str(trial['trial']))
        if key in ids:raise ValueError('Duplicate trial key '+str(key))
        ids.add(key);paths=[]
        for im in images:
            im=im.convert('RGB');digest=hashlib.sha256(str(im.size).encode()+im.tobytes()).hexdigest()
            rel='images/'+digest+'.png';path=out/rel
            if not path.exists():im.save(path)
            image_records[rel]=dict(path=rel,sha256=sha(path),rgb_content_sha256=digest,width=im.width,height=im.height)
            paths.append(rel)
        rows.append(dict(index=index,dataset=key[0],condition=key[1],trial=key[2],oddity_index=oddity,n_images=len(images),images=paths,human_avg_as_supplied=trial.get('human_avg'),human_RT_as_supplied=trial.get('RT_avg')))
    with (out/'trials.jsonl').open('w') as f:
        for row in rows:f.write(json.dumps(row)+'\n')
    (out/'images.json').write_text(json.dumps(list(image_records.values()),indent=2)+'\n')
    report=dict(completed=True,dataset='tzler/MOCHI',revision=revision,n_trials=len(rows),n_unique_images=len(image_records),n_three_image_trials=sum(r['n_images']==3 for r in rows),n_four_image_trials=sum(r['n_images']==4 for r in rows),trials_sha256=sha(out/'trials.jsonl'),images_manifest_sha256=sha(out/'images.json'),new_training=False,original_image_order_preserved=True,human_scores='Retained as supplied; not treated as raw accuracy without benchmark normalization audit.')
    (out/'download_receipt.json').write_text(json.dumps(report,indent=2)+'\n');return report

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    from datasets import load_dataset
    from huggingface_hub import HfApi
    out=a.output;out.mkdir(parents=True,exist_ok=True);plan=out/'download_plan.json'
    if plan.exists():revision=json.loads(plan.read_text())['revision']
    else:
        revision=HfApi().dataset_info('tzler/MOCHI').sha
        plan.write_text(json.dumps(dict(dataset='tzler/MOCHI',revision=revision,split='train'),indent=2)+'\n')
    # This benchmark labels its only split "train"; it is used solely for evaluation here.
    dataset=load_dataset('tzler/MOCHI',revision=revision,split='train')
    print(json.dumps(prepare(dataset,out,revision),indent=2))
    print('Prepared '+str(out/'download_receipt.json')+'. Keep the image folder on the shared server.')
if __name__=='__main__':main()
