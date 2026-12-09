"""Count straight-on choices in the five original multiview histories.
Run with the figure workbook, test-instance CSV, rendered image manifest (.csv.gz),
directory of selection histories, and destination CSV, in that order.
"""
from collections import Counter
import csv
import gzip
import json
from pathlib import Path
import sys
from openpyxl import load_workbook

def epochs(path):
    with gzip.open(path, "rb") as stream:
        lines = []
        for line in stream:
            if line.startswith(b'    "') and line[5:6].isdigit():
                assert not lines
                lines.append(line)
            elif lines:
                lines.append(line)
                if line.rstrip() in (b'    },', b'    }'):
                    entry = json.loads(b'{' + b''.join(lines).strip().rstrip(b',') + b'}')
                    epoch, classes = next(iter(entry.items()))
                    yield int(epoch), classes
                    lines.clear()
        assert not lines

def main(book, instances, manifest, histories, dest):
    workbook = load_workbook(book, read_only=True, data_only=True)
    families = ['Expanded','Expanded-like','Foreshortened','Foreshortened-like','Remainder']
    runs = {(row[1], row[2]): dict(zip(families,row[4:])) for row in
            list(workbook['Run selections'].values)[1:] if row[0] == 'Multiview'}
    reference = {(row[0],row[1]): row[2] for row in
                 list(workbook['Straight-on counts'].values)[1:]}
    with instances.open() as f:
        objects = {r['object_id']:int(r['class_idx']) for r in csv.DictReader(f)}
    lookup = {}
    with gzip.open(manifest,'rt') as f:
        for r in csv.DictReader(f):
            if r['split']=='test' and r['object_id'] in objects and float(r['roll_deg'])==0:
                name=Path(r['relative_path']).name
                lookup[name]=(r['object_id'],objects[r['object_id']],int(r['planar_flag']))
    assert len(objects)==160 and len(lookup)==18240 and sum(t[2] for t in lookup.values())==960
    records=[]
    for run in sorted({key[0] for key in runs}):
        file=histories/(run.removesuffix('_meta')+'_selection.json.gz')
        for epoch,classes in epochs(file):
            assert set(map(int,classes))==set(range(32))
            types=Counter(); by_object=Counter(); straight=0
            for class_index, groups in classes.items():
                for family,images in groups.items():
                    types[family]+=len(images)
                    for name,freq in Counter(images).items():
                        obj,cls,flag=lookup[name]
                        assert cls==int(class_index)
                        by_object[obj]+=freq
                        straight+=freq*flag
            assert set(by_object)==set(objects) and set(by_object.values())=={570}
            assert types==Counter(runs[run,epoch]),(run,epoch,types,runs[run,epoch])
            if (run,epoch) in reference:
                assert straight==reference[run,epoch]
            records.append((run,epoch,straight,sum(types.values())))
        print('Verified',file.name,flush=True)
    assert len(records)==500 and {(r,e) for r,e,*_ in records}==set(runs)
    with dest.open('w') as f:
        w=csv.writer(f);w.writerow(['Run ID','Epoch','Straight-on','Total choices']);w.writerows(records)
if __name__=='__main__':
    main(*(Path(s) for s in sys.argv[1:]))
