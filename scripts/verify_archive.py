"""Verify published evidence without the private dataset or generated timelines."""
import csv
import hashlib
import json
from pathlib import Path
import math


def verify(root=Path('results/cic')):
    expected=json.loads((root/'sha256.json').read_text())
    for name,digest in expected.items():
        assert hashlib.sha256((root/name).read_bytes()).hexdigest()==digest,name
    def rows(name):
        with (root/name).open(encoding='utf8',newline='') as f:
            return list(csv.DictReader(f))
    main=rows('main.csv')
    assert len(main)==18
    for r in main:
        tp,fp,fn,tn=(int(r[k]) for k in ['tp','fp','fn','tn'])
        assert tp+fp+fn+tn==239
        assert tp+fn==41 and tn+fp==198
        assert math.isclose(float(r['f1']),2*tp/(2*tp+fp+fn))
        assert math.isclose(float(r['fpr']),fp/(fp+tn))
    assert len(rows('ablation.csv'))==18
    loc=rows('localization.csv')
    assert len(loc)==48
    for r in loc:
        assert math.isclose(float(r['end_to_end']),float(r['hits'])/int(r['attacks']))
        assert int(r['attacks'])==41
    split=rows('split.csv')
    assert len(split)==730
    assert [sum(r['split']==k for r in split) for k in ['fit','calibration','test']]==[389,98,243]
    assert not any(int(r['label']) for r in split if r['split']!='test')
    print('Archive verified:',len(expected),'hashes, 18 main rows, 18 ablations, 48 localization rows')


if __name__=='__main__':verify()
