"""Copy aggregate tables and plots, never raw source IP alert payloads."""
from pathlib import Path
import json
import shutil
import hashlib
import importlib.metadata


def publish():
    source, target = Path('outputs/cic'), Path('results/cic')
    target.mkdir(parents=True, exist_ok=True)
    files = ['main.csv','ablation.csv','warning.csv','events.csv','localization.csv','cases.csv','cost.csv','split.csv',
             'roc_pr.png','ablation.png','warning.png','localization.png','case_2.png','case_3.png']
    manifest = {}
    for name in files:
        shutil.copyfile(source/name,target/name)
        manifest[name] = hashlib.sha256((target/name).read_bytes()).hexdigest()
    meta = json.loads((source/'metrics.json').read_text(encoding='utf8'))['meta']
    meta['config']['root'] = '<CIC-IDS-2017 TrafficLabelling directory>'
    meta['dependency_versions'] = {name:importlib.metadata.version(name) for name in
        ['numpy','pandas','scikit-learn','scipy','matplotlib','pyyaml']}
    (target/'metadata.json').write_text(json.dumps(meta,indent=2),encoding='utf8')
    (target/'sha256.json').write_text(json.dumps(manifest,indent=2),encoding='utf8')


if __name__=='__main__':
    publish()
