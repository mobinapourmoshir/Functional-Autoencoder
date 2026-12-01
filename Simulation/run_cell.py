import sys, json, time
import numpy as np
import sim_core as sc
spec = json.load(open(sys.argv[1]))
sim_kw = spec['sim']
fae_kw = spec['fae']
K = spec['K']
B = spec['B']
seeds = spec['seeds']
chunk = spec.get('chunk', 25)
t0 = time.time()
rows = []
for i in range(0, len(seeds), chunk):
    ss = seeds[i:i + chunk]
    ds = [sc.simulate(sc.SimCfg(seed=s, **sim_kw)) for s in ss]
    rr = sc.evaluate_cell(ds, K, B, sc.FaeCfg(**fae_kw))
    for r, s in zip(rr, ss):
        r['seed'] = s
        r['rep'] = seeds.index(s)
    rows += rr
out = dict(spec=spec, rows=rows, seconds=time.time() - t0)
json.dump(out, open(sys.argv[2], 'w'))
print('done', sys.argv[2], round(time.time() - t0, 1))
