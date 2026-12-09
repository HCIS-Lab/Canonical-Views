"""Summarize prediction agreement from the existing endpoint replacement evaluation."""
import csv,gzip
from collections import Counter,defaultdict
from pathlib import Path
import numpy as np
import sys

def report(folder,dest):
    saved=defaultdict(Counter)
    with gzip.open(folder/'replacement_probabilities.csv.gz','rt') as f:
        for row in csv.DictReader(f):
            key=(row['run'],row['object_id'])
            saved[key][int(row['full_correct']),int(row['replacement_correct'])]+=1
    run_names=sorted({r for r,_ in saved})
    summary=defaultdict(Counter)
    assert len(run_names)==5 and len(saved)==800
    files=sorted((folder/'logits').glob('run*_*.npz'))
    assert len(files)==800
    for file in files:
        tag,obj=file.stem.split('_',1);run=run_names[int(tag[3:])]
        with np.load(file,allow_pickle=False) as scores:
            choices=scores['input_indices'].reshape(10,26,5)
            overlap=(choices[:,1:,:,None]==choices[:,0,None,None,:]).any(axis=3).sum(axis=2)
            assert np.all(overlap==4)
            pred=scores['logits'].argmax(axis=1).reshape(10,26)
            before=np.broadcast_to(pred[:,0:1],(10,25)); after=pred[:,1:]
            c=int(scores['class_idx'])
            correct=Counter(zip((before==c).flatten().astype(int).tolist(),(after==c).flatten().astype(int).tolist()))
            assert correct==saved[run,obj],(run,obj)
            summary[run].update(pairs=after.size,same=int((before==after).sum()),correct_to_wrong=correct[1,0],wrong_to_correct=correct[0,1])
    with dest.open('w') as f:
        wr=csv.writer(f);wr.writerow(['Run','Replacement pairs','Same predicted category','Correct to incorrect','Incorrect to correct','Same prediction (%)'])
        for run,v in sorted(summary.items()):
            assert v['pairs']==40000
            wr.writerow([run,v['pairs'],v['same'],v['correct_to_wrong'],v['wrong_to_correct'],100*v['same']/v['pairs']])
if __name__=='__main__':report(Path(sys.argv[1]),Path(sys.argv[2]))
