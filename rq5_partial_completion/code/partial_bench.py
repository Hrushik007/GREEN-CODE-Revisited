import os as _gc_os
GC_ROOT = _gc_os.environ.get('GC_ROOT') or _gc_os.path.abspath(_gc_os.path.join(_gc_os.path.dirname(_gc_os.path.abspath(__file__)), '../..'))
import json, os, re, resource, subprocess, tempfile

import numpy as np

PARTIAL_ROOT = f'{GC_ROOT}/rq5_partial_completion'
TOOLS = f'{GC_ROOT}/tools'
PY = __import__('sys').executable
NODE = f'{TOOLS}/node/node-v20.18.1-linux-x64/bin/node'
JDK = f'{TOOLS}/jdk/jdk-21.0.13.1+2/bin'
LANGS = ['python', 'js', 'java']
EXCLUDE = {'JavaScript/162'}
CB_LANG = {'python': 'python', 'js': 'javascript', 'java': 'java'}
STOP_RE = {'python': re.compile(r'\n(?=\S)'), 'js': re.compile(r'\n\}'), 'java': re.compile(r'\n    \}')}
KEEP = {'python': False, 'js': True, 'java': True}


def truncate(text, lang):
    s = '\n' + text
    m = STOP_RE[lang].search(s)
    if not m:
        return text
    end = m.end() if KEEP[lang] else m.start()
    return s[1:max(end, 1)] if end > 0 else ''


def stopped(text, lang):
    return STOP_RE[lang].search('\n' + text) is not None


def _body_lines(canon, lang):
    body = truncate(canon, lang).rstrip('\n') + '\n'
    lines = body.splitlines(keepends=True)
    closing = 1 if lang in ('js', 'java') else 0
    return lines, closing


def items(lang, cuts=2, lo=0.1, hi=0.6):
    E = [json.loads(x) for x in open(f'{PARTIAL_ROOT}/data/humanevalx/{lang}.jsonl')]
    out = []
    for i, e in enumerate(E):
        lines, closing = _body_lines(e['canonical_solution'], lang)
        n = len(lines) - closing
        tot = sum(len(l) for l in lines)
        cum = np.cumsum([len(l) for l in lines])
        valid = [k for k in range(1, n) if lo <= cum[k - 1] / tot <= hi and lines[k].strip()]
        if not valid:
            cand = [k for k in range(1, n) if lines[k].strip()]
            valid = [min(cand, key=lambda k: abs(cum[k - 1] / tot - (lo + hi) / 2))] if cand else []
        if not valid or e['task_id'] in EXCLUDE:
            continue
        rng = np.random.default_rng(1000 + i)
        ks = sorted(rng.choice(valid, size=min(cuts, len(valid)), replace=False).tolist())
        for c, k in enumerate(ks):
            out.append(dict(id=f"{e['task_id']}#{c}", task=e['task_id'], lang=lang, k=k, n_lines=n,
                            frac=float(cum[k - 1] / tot) if k else 0.0,
                            prompt=e['prompt'] + ''.join(lines[:k]), ref=''.join(lines[k:]).rstrip('\n'),
                            test=e['test']))
    return out


def program(it, completion):
    head = it['prompt'] + completion
    if it['lang'] == 'java':
        return head + '\n}\n\n' + it['test'] + '\n'
    return head + '\n\n' + it['test'] + '\n'


def _limits():
    resource.setrlimit(resource.RLIMIT_AS, (4 << 30, 4 << 30)); resource.setrlimit(resource.RLIMIT_CPU, (15, 15))
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))


def _limits_jvm():
    resource.setrlimit(resource.RLIMIT_CPU, (60, 60)); resource.setrlimit(resource.RLIMIT_CORE, (0, 0))


def _run(cmd, d, lim, to):
    try:
        return subprocess.run(['unshare', '-rn'] + cmd, cwd=d, capture_output=True, timeout=to, preexec_fn=lim,
                              env={'PATH': '/usr/bin:/bin', 'HOME': d})
    except subprocess.TimeoutExpired:
        return None


def run_program(src, lang):
    with tempfile.TemporaryDirectory() as d:
        if lang == 'python':
            open(f'{d}/prog.py', 'w').write(src)
            r = _run([PY, '-I', 'prog.py'], d, _limits, 15)
            return r is not None and r.returncode == 0
        if lang == 'js':
            open(f'{d}/prog.js', 'w').write(src)
            r = _run([NODE, 'prog.js'], d, _limits, 15)
            return r is not None and r.returncode == 0 and b'Assertion failed' not in r.stderr
        open(f'{d}/Main.java', 'w').write(src)
        r = _run([f'{JDK}/javac', '-J-Xmx512m', '-nowarn', 'Main.java'], d, _limits_jvm, 60)
        if r is None or r.returncode != 0:
            return False
        r = _run([f'{JDK}/java', '-ea', '-Xmx1g', '-XX:+UseSerialGC', '-cp', '.', 'Main'], d, _limits_jvm, 30)
        return r is not None and r.returncode == 0


def norm_ws(s):
    return ' '.join(s.split())


def text_metrics(preds, refs, lang):
    import evaluate
    from rapidfuzz.distance import Levenshtein
    from rouge_score import rouge_scorer
    m = {}
    m['rougeL'] = float(evaluate.load('rouge').compute(predictions=preds, references=refs)['rougeL'])
    nonempty = any(p.strip() for p in preds)
    m['bleu'] = float(evaluate.load('bleu').compute(predictions=preds, references=[[r] for r in refs])['bleu']) if nonempty else 0.0
    m['chrf'] = float(evaluate.load('chrf').compute(predictions=preds, references=[[r] for r in refs])['score'])
    try:
        from codebleu import calc_codebleu
        m['codebleu'] = float(calc_codebleu(refs, preds, lang=CB_LANG[lang], weights=(0.25,) * 4)['codebleu'])
    except Exception:
        m['codebleu'] = float('nan')
    m['em_per_sample'] = [float(norm_ws(p) == norm_ws(r)) for p, r in zip(preds, refs)]
    m['es_per_sample'] = [float(Levenshtein.normalized_similarity(p.strip(), r.strip())) for p, r in zip(preds, refs)]
    first = lambda s: next((l.strip() for l in s.splitlines() if l.strip()), '')
    m['line_em_per_sample'] = [float(first(p) == first(r)) for p, r in zip(preds, refs)]
    sc = rouge_scorer.RougeScorer(['rougeL'])
    m['rougeL_per_sample'] = [sc.score(r, p)['rougeL'].fmeasure for p, r in zip(preds, refs)]
    for k in ['em', 'es', 'line_em']:
        m[k] = float(np.mean(m[f'{k}_per_sample']))
    return m


if __name__ == '__main__':
    from concurrent.futures import ThreadPoolExecutor
    for lang in LANGS:
        its = items(lang)
        assert all(truncate(it['ref'] + '\n' + ('def x():' if lang == 'python' else '}\n}'), lang).rstrip('\n') == it['ref']
                   or truncate(it['ref'], lang) == it['ref'] for it in its)
        with ThreadPoolExecutor(8) as ex:
            ok = list(ex.map(lambda it: run_program(program(it, truncate(it['ref'], lang)), lang), its))
            bad = list(ex.map(lambda it: run_program(program(it, truncate(
                {'python': '    return None', 'js': '  return null;\n}', 'java': '        return null;\n    }'}[lang], lang)), lang), its))
        fr = [it['frac'] for it in its]
        print(f'{lang}: {len(its)} items ({len({i["task"] for i in its})} problems), given fraction '
              f'{np.mean(fr):.2f} [{min(fr):.2f},{max(fr):.2f}], whole-body items {sum(it["k"] == 0 for it in its)}; '
              f'reference passes {sum(ok)}/{len(its)}, broken continuation passes {sum(bad)}/{len(its)}', flush=True)
        if not all(ok):
            print('  failing:', [it['id'] for it, o in zip(its, ok) if not o][:20])
