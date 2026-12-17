import numpy as np, datasets
from qcommon import QDIR, tokenizer
tok = tokenizer()
ds = datasets.load_dataset('code_search_net', 'java', split='train')
codes = list(ds.select(range(80000))['whole_func_string'])
ids = tok(codes)['input_ids']
arr = np.concatenate([np.array(x + [tok.eos_token_id], np.int32) for x in ids])
np.save(f'{QDIR}/data/java_train_tokens.npy', arr)
print('train tokens', len(arr), 'functions', len(codes))
