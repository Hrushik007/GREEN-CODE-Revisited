#!/usr/bin/env python3
import argparse
import hashlib
import json
import os
import shutil
import sys
import urllib.request
import zipfile

HF_USER = 'Hrushik-Hegde'
DATA_REPO = f'https://huggingface.co/datasets/{HF_USER}/GREEN-CODE-Revisited-data/resolve/main'
ROOT = os.environ.get('GC_ROOT') or os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))


def group(e):
    f = e['file']
    if f.startswith('models_train_once__'):
        return 'models'
    if f.startswith(('rq3_train_once__ckpt__', 'rq5_qwen__ckpt__')) or f == 'train_once_small_components.zip':
        return 'components'
    if f == 'greencode_agents.zip':
        return 'agents'
    if f.startswith('outputs_'):
        return 'outputs'
    if f.startswith('rq1_rq2_diagnostics__out__') or f == 'traces_diagnostics.zip':
        return 'traces'
    return 'other'


def url(e):
    if e['dest'].startswith('models_train_once/'):
        _, model, f = e['dest'].split('/', 2)
        return f'https://huggingface.co/{HF_USER}/{model}/resolve/main/{f}'
    return f'{DATA_REPO}/{e["file"] if e["kind"] == "zip" else e["dest"]}'


def sha256(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for c in iter(lambda: f.read(1 << 24), b''):
            h.update(c)
    return h.hexdigest()


def download(url, path, size):
    tmp = path + '.part'
    with urllib.request.urlopen(url) as r, open(tmp, 'wb') as out:
        done = 0
        while True:
            c = r.read(1 << 22)
            if not c:
                break
            out.write(c); done += len(c)
            print(f'\r  {done / 1e6:9.1f} / {size / 1e6:.1f} MB', end='', flush=True)
    print()
    os.replace(tmp, path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--from-dir', help='use files already downloaded into this folder (Hugging Face paths or flat names)')
    ap.add_argument('--only', nargs='*', choices=['models', 'components', 'agents', 'outputs', 'traces'])
    ap.add_argument('--list', action='store_true')
    ap.add_argument('--keep-downloads', action='store_true', help='keep zips in .artifacts_cache after extraction')
    a = ap.parse_args()
    manifest = json.load(open(f'{ROOT}/artifacts_manifest.json'))
    todo = [e for e in manifest if not a.only or group(e) in a.only]
    if a.list:
        for g in ('models', 'components', 'agents', 'outputs', 'traces'):
            es = [e for e in manifest if group(e) == g]
            print(f'{g:11s} {len(es):3d} files {sum(e["size"] for e in es) / 1e9:7.2f} GB')
        return
    cache = f'{ROOT}/.artifacts_cache'; os.makedirs(cache, exist_ok=True)
    restored = []
    for i, e in enumerate(todo, 1):
        p = f'{cache}/{e["file"]}'
        print(f'[{i}/{len(todo)}] {e["file"]}')
        if a.from_dir:
            src = [os.path.join(a.from_dir, x) for x in (e['dest'], e['file'], e['dest'].split('/')[-1]) if x]
            shutil.copy(next(x for x in src if os.path.isfile(x)), p)
        elif not (os.path.exists(p) and os.path.getsize(p) == e['size'] and sha256(p) == e['sha256']):
            download(url(e), p, e['size'])
        if sha256(p) != e['sha256']:
            sys.exit(f'checksum mismatch: {e["file"]}')
        if e['kind'] == 'zip':
            with zipfile.ZipFile(p) as z:
                z.extractall(ROOT); restored += z.namelist()
            if not a.keep_downloads:
                os.remove(p)
        else:
            d = f'{ROOT}/{e["dest"]}'; os.makedirs(os.path.dirname(d), exist_ok=True)
            shutil.move(p, d); restored.append(e['dest'])
    if os.path.isdir(f'{ROOT}/.git'):
        ex = f'{ROOT}/.git/info/exclude'; os.makedirs(os.path.dirname(ex), exist_ok=True)
        have = set(open(ex).read().split('\n')) if os.path.exists(ex) else set()
        tracked = set(os.popen(f'git -C "{ROOT}" ls-files').read().split('\n'))
        new = sorted({'/' + r for r in restored if r not in tracked} - have)
        with open(ex, 'a') as f:
            f.write('\n'.join(new) + ('\n' if new else ''))
    print(f'restored {len(restored)} files into {ROOT}')


if __name__ == '__main__':
    main()
