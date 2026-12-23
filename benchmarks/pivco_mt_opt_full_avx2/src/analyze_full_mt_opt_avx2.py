#!/usr/bin/env python3
# XP: summarize full optimized-PivCo x86_avx2 run. Reads raw jsonl only; writes out/.
import json, csv, os, statistics as st, collections, hashlib

W = '/home/leyang/projects/actCpuOffload-pivco'
R = W + '/benchmarks/pivco_mt_opt_full_avx2'
RAW = R + '/raw'
OUT = R + '/out'
PRE = W + '/benchmarks/pivco_vs_adacode'                       # pre-optimization full run, isa avx512_zen45
PREAVX2 = '/home/leyang/projects/actCpuOffload-pivco-avx2-snap/results/pivco_avx2_xp/raw'  # pre-opt x86_avx2 sample
MODELS = ['Qwen3-1.7B', 'opt-1.3b', 'granite-3.1-1b-a400m-base']
EXPECT = {'Qwen3-1.7B': 3168, 'opt-1.3b': 1744, 'granite-3.1-1b-a400m-base': 2912}
CODECS = [('pivco', 'pivco_bf16'), ('contig', 'adacode_contiguous_opt'), ('zero', 'adacode_zero_aware')]
os.makedirs(OUT, exist_ok=True)

def sha(p):
    return hashlib.sha256(open(p, 'rb').read()).hexdigest()

def size_label(b):
    names = {8192: '8KiB', 32768: '32KiB', 65536: '64KiB', 524288: '512KiB', 1048576: '1MiB',
             2097152: '2MiB', 4194304: '4MiB', 6291456: '6MiB', 8388608: '8MiB'}
    return names.get(b, str(b) + 'B')

checks = {'raw_sha256': {}, 'pre_sha256': {}, 'lines': {}, 'isa_pivco_prims': {}, 'isa_other': {}, 'protocol': {}}
rows = []
for m in MODELS:
    p = os.path.join(RAW, m + '.mt_opt_avx2.jsonl')
    checks['raw_sha256'][m] = sha(p)
    new = [json.loads(l) for l in open(p) if l.strip()]
    checks['lines'][m] = len(new)
    pre_p = os.path.join(PRE, m + '.jsonl')
    checks['pre_sha256'][m] = sha(pre_p)
    pre = {(r['bin_file'], r['tensor_index']): r for r in (json.loads(l) for l in open(pre_p) if l.strip())}
    checks['isa_pivco_prims'][m] = dict(collections.Counter(r['isa_pivco_prims'] for r in new))
    checks['isa_other'][m] = {str(k): v for k, v in collections.Counter((r['isa_bf16_simd'], r['isa_adacode_simd']) for r in new).items()}
    checks['protocol'][m] = {str(k): v for k, v in collections.Counter((r['warmup'], r['repeats'], tuple(r['threads_fixed']), r['timing_agg']) for r in new).items()}
    dup = len(new) - len({(r['bin_file'], r['tensor_index']) for r in new})
    checks.setdefault('duplicates', {})[m] = dup
    for r in new:
        key = (r['bin_file'], r['tensor_index'])
        z = pre.get(key)
        row = {'model': m, 'operator': r['operator'], 'bin_file': r['bin_file'], 'tensor_index': r['tensor_index'],
               'orig_bytes': r['orig_bytes'], 'size': size_label(r['orig_bytes']), 'dtype': r['dtype'],
               'isa_bf16_simd': r['isa_bf16_simd'], 'isa_pivco_prims': r['isa_pivco_prims'], 'isa_adacode_simd': r['isa_adacode_simd'],
               'pre_found': z is not None}
        idt = r.get('identity_1t_4t', {})
        for short, ck in CODECS:
            n = r[ck]
            row[short + '_comp_bytes'] = n['comp_bytes']
            row[short + '_reuse_comp_bytes'] = n['reuse_comp_bytes']
            row[short + '_roundtrip_ok'] = n['roundtrip_ok']
            row[short + '_reuse_roundtrip_ok'] = n['reuse_roundtrip_ok']
            row[short + '_reuse_measured'] = n['reuse_measured']
            row[short + '_reuse_prior_applied'] = n['reuse_prior_applied']
            row[short + '_reuse_src'] = n['reuse_prior_source_tensor_index']
            for mode in ['online', 'reuse']:
                for d in ['enc', 'dec']:
                    for t in ['1t', '4t']:
                        k = mode + '_' + d + '_ns_' + t
                        row[k + '_' + short] = n[k]
            idc = idt.get(ck, {})
            row[short + '_ident_all_ok'] = idc.get('all_ok')
            for f in ['online_enc_1t4t_identical', 'online_dec_1t4t_identical', 'online_dec4_roundtrip_ok',
                      'reuse_enc_1t4t_identical', 'reuse_dec_1t4t_identical', 'reuse_dec4_roundtrip_ok']:
                row[short + '_' + f] = idc.get(f)
            if z is not None:
                row['pre_' + short + '_comp_bytes'] = z[ck]['comp_bytes']
                row['pre_' + short + '_reuse_comp_bytes'] = z[ck]['reuse_comp_bytes']
                row['pre_' + short + '_reuse_prior_applied'] = z[ck]['reuse_prior_applied']
                row['pre_' + short + '_reuse_measured'] = z[ck]['reuse_measured']
                for mode in ['online', 'reuse']:
                    for d in ['enc', 'dec']:
                        for t in ['1t', '4t']:
                            k = mode + '_' + d + '_ns_' + t
                            row['pre_' + k + '_' + short] = z[ck][k]
        rows.append(row)

checks['lines_expected'] = EXPECT
checks['lines_ok'] = all(checks['lines'][m] == EXPECT[m] for m in MODELS)
checks['total_rows'] = len(rows)
checks['isa_all_x86_avx2'] = all(set(checks['isa_pivco_prims'][m]) == {'x86_avx2'} for m in MODELS)
checks['pre_missing'] = sum(not r['pre_found'] for r in rows)
checks['non_bf16_rows'] = sum(r['dtype'] != 'bfloat16' for r in rows)

# correctness
corr = {}
for short, _ in CODECS:
    corr[short] = {
        'roundtrip_fail': sum(not r[short + '_roundtrip_ok'] for r in rows),
        'reuse_roundtrip_fail': sum(r[short + '_reuse_measured'] and not r[short + '_reuse_roundtrip_ok'] for r in rows),
        'ident_1t4t_fail': sum(r[short + '_ident_all_ok'] is not True for r in rows),
        'ident_missing': sum(r[short + '_ident_all_ok'] is None for r in rows),
    }
checks['correctness'] = corr

# compressed bytes vs pre-optimization full run (zen45)
cm = {}
for short, _ in CODECS:
    pr = [r for r in rows if r['pre_found']]
    cm[short] = {
        'n': len(pr),
        'comp_bytes_match': sum(r[short + '_comp_bytes'] == r['pre_' + short + '_comp_bytes'] for r in pr),
        'reuse_comp_bytes_match': sum((not r[short + '_reuse_measured']) or r[short + '_reuse_comp_bytes'] == r['pre_' + short + '_reuse_comp_bytes'] for r in pr),
        'reuse_measured_mismatch': sum(r[short + '_reuse_measured'] != r['pre_' + short + '_reuse_measured'] for r in pr),
        'reuse_prior_applied_mismatch': sum(r[short + '_reuse_prior_applied'] != r['pre_' + short + '_reuse_prior_applied'] for r in pr),
        'sum_comp_bytes_new': sum(r[short + '_comp_bytes'] for r in pr),
        'sum_comp_bytes_pre': sum(r['pre_' + short + '_comp_bytes'] for r in pr),
    }
checks['compressed_vs_preopt_zen45_full'] = cm

# compressed bytes vs pre-optimization x86_avx2 sample
idx = {(r['model'], r['bin_file'], r['tensor_index']): r for r in rows}
sm = {'n': 0}
for short, _ in CODECS:
    sm[short] = {'comp_match': 0, 'reuse_match': 0}
for m in MODELS:
    p = os.path.join(PREAVX2, m + '.avx2.jsonl')
    if not os.path.exists(p):
        continue
    for l in open(p):
        if not l.strip():
            continue
        s = json.loads(l)
        sm['n'] += 1
        r = idx.get((m, s['bin_file'], s['tensor_index']))
        if r is None:
            sm['missing'] = sm.get('missing', 0) + 1
            continue
        for short, ck in CODECS:
            sm[short]['comp_match'] += r[short + '_comp_bytes'] == s[ck]['comp_bytes']
            sm[short]['reuse_match'] += (not s[ck]['reuse_measured']) or r[short + '_reuse_comp_bytes'] == s[ck]['reuse_comp_bytes']
checks['compressed_vs_preopt_avx2_sample'] = sm

# reuse class by PivCo
def rclass(r):
    if not r['pivco_reuse_measured']:
        return 'first_excluded'
    return 'true_reuse' if r['pivco_reuse_prior_applied'] else 'refit'
rc = collections.defaultdict(collections.Counter)
for r in rows:
    r['reuse_class'] = rclass(r)
    for sc in [r['model'], 'ALL']:
        rc[sc][r['reuse_class']] += 1
checks['pivco_reuse_split'] = {k: dict(v) for k, v in rc.items()}
# first tensor of each file should be the only non-measured
bad_first = sum(1 for r in rows if (not r['pivco_reuse_measured']) and r['tensor_index'] != 0)
checks['nonmeasured_with_nonzero_index'] = bad_first

# compression
def rate(c, o):
    return (1 - c / o) * 100 if o else 0.0
comp = []
for sc in MODELS + ['ALL']:
    rs = [r for r in rows if sc == 'ALL' or r['model'] == sc]
    o = sum(r['orig_bytes'] for r in rs)
    d = {'scope': sc, 'n': len(rs), 'orig_bytes': o}
    for short, _ in CODECS:
        d[short + '_online_comp_bytes'] = sum(r[short + '_comp_bytes'] for r in rs)
        d[short + '_online_rate_pct'] = rate(d[short + '_online_comp_bytes'], o)
        mm = [r for r in rs if r[short + '_reuse_measured']]
        om = sum(r['orig_bytes'] for r in mm)
        d[short + '_reuse_n'] = len(mm)
        d[short + '_reuse_rate_pct'] = rate(sum(r[short + '_reuse_comp_bytes'] for r in mm), om)
    best = sum(min(r['contig_comp_bytes'], r['zero_comp_bytes']) for r in rs)
    d['adacode_better_online_comp_bytes'] = best
    d['adacode_better_online_rate_pct'] = rate(best, o)
    mm = [r for r in rs if r['contig_reuse_measured'] and r['zero_reuse_measured']]
    om = sum(r['orig_bytes'] for r in mm)
    d['adacode_better_reuse_rate_pct'] = rate(sum(min(r['contig_reuse_comp_bytes'], r['zero_reuse_comp_bytes']) for r in mm), om)
    d['better_mode_contig_wins'] = sum(r['contig_comp_bytes'] < r['zero_comp_bytes'] for r in rs)
    d['better_mode_zero_wins'] = sum(r['zero_comp_bytes'] < r['contig_comp_bytes'] for r in rs)
    d['better_mode_tie'] = sum(r['zero_comp_bytes'] == r['contig_comp_bytes'] for r in rs)
    d['pivco_smaller_than_better_ada'] = sum(r['pivco_comp_bytes'] < min(r['contig_comp_bytes'], r['zero_comp_bytes']) for r in rs)
    d['pivco_equal_better_ada'] = sum(r['pivco_comp_bytes'] == min(r['contig_comp_bytes'], r['zero_comp_bytes']) for r in rs)
    d['pivco_larger_than_better_ada'] = sum(r['pivco_comp_bytes'] > min(r['contig_comp_bytes'], r['zero_comp_bytes']) for r in rs)
    comp.append(d)
# per size
for sc in MODELS + ['ALL']:
    for sz in sorted({r['orig_bytes'] for r in rows}):
        rs = [r for r in rows if (sc == 'ALL' or r['model'] == sc) and r['orig_bytes'] == sz]
        if not rs:
            continue
        o = sum(r['orig_bytes'] for r in rs)
        comp.append({'scope': sc + '|size:' + size_label(sz), 'n': len(rs), 'orig_bytes': o,
                     'pivco_online_comp_bytes': sum(r['pivco_comp_bytes'] for r in rs),
                     'pivco_online_rate_pct': rate(sum(r['pivco_comp_bytes'] for r in rs), o),
                     'adacode_better_online_comp_bytes': sum(min(r['contig_comp_bytes'], r['zero_comp_bytes']) for r in rs),
                     'adacode_better_online_rate_pct': rate(sum(min(r['contig_comp_bytes'], r['zero_comp_bytes']) for r in rs), o)})

# throughput
SERIES = [('pivco_opt_x86_avx2', '', 'pivco'),
          ('adacode_contiguous_opt', '', 'contig'),
          ('adacode_zero_aware', '', 'zero'),
          ('pivco_preopt_avx512_zen45', 'pre_', 'pivco'),
          ('adacode_contiguous_opt_preopt_run', 'pre_', 'contig'),
          ('adacode_zero_aware_preopt_run', 'pre_', 'zero')]
def groups(rs):
    meas = [r for r in rs if r['pivco_reuse_measured']]
    return {'online': rs, 'reuse_true': [r for r in meas if r['pivco_reuse_prior_applied']],
            'reuse_refit': [r for r in meas if not r['pivco_reuse_prior_applied']],
            'reuse_all_measured': meas}
scopes = [(m, None) for m in MODELS] + [('ALL', None)]
for m in MODELS + ['ALL']:
    for sz in sorted({r['orig_bytes'] for r in rows if m == 'ALL' or r['model'] == m}):
        scopes.append((m, sz))
summ = []
for sc, sz in scopes:
    rs = [r for r in rows if (sc == 'ALL' or r['model'] == sc) and (sz is None or r['orig_bytes'] == sz)]
    for g, gr in groups(rs).items():
        if not gr:
            continue
        mode = 'online' if g == 'online' else 'reuse'
        gr2 = [r for r in gr if r['pre_found']]
        for d in ['enc', 'dec']:
            for t in ['1t', '4t']:
                k = mode + '_' + d + '_ns_' + t
                for name, pre, short in SERIES:
                    use = gr2 if pre else gr
                    if not use:
                        continue
                    sb = sum(r['orig_bytes'] for r in use)
                    ns = sum(r[pre + k + '_' + short] for r in use)
                    tps = [r['orig_bytes'] / (r[pre + k + '_' + short] * 1e-9) / 1e6 for r in use]
                    summ.append({'scope': sc, 'size': 'all' if sz is None else size_label(sz), 'group': g,
                                 'direction': 'encode' if d == 'enc' else 'decode', 'threads': t, 'series': name,
                                 'n_tensors': len(use), 'sum_orig_bytes': sb, 'sum_median_ns': ns,
                                 'byte_weighted_MBps': sb / (ns * 1e-9) / 1e6,
                                 'median_per_tensor_MBps': st.median(tps)})

# better AdaCode throughput per tensor: AdaCode mode with smaller compressed size (online comp bytes; tie -> contiguous_opt)
for r in rows:
    r['better_ada'] = 'zero' if r['zero_comp_bytes'] < r['contig_comp_bytes'] else 'contig'
bsumm = []
for sc, sz in scopes:
    rs = [r for r in rows if (sc == 'ALL' or r['model'] == sc) and (sz is None or r['orig_bytes'] == sz)]
    for g, gr in groups(rs).items():
        if not gr:
            continue
        mode = 'online' if g == 'online' else 'reuse'
        for d in ['enc', 'dec']:
            for t in ['1t', '4t']:
                k = mode + '_' + d + '_ns_' + t
                sb = sum(r['orig_bytes'] for r in gr)
                for label, fn in [('pivco_opt_x86_avx2', lambda r: r[k + '_pivco']),
                                  ('adacode_better_per_tensor', lambda r: r[k + '_' + r['better_ada']])]:
                    ns = sum(fn(r) for r in gr)
                    tps = [r['orig_bytes'] / (fn(r) * 1e-9) / 1e6 for r in gr]
                    bsumm.append({'scope': sc, 'size': 'all' if sz is None else size_label(sz), 'group': g,
                                  'direction': 'encode' if d == 'enc' else 'decode', 'threads': t, 'series': label,
                                  'n_tensors': len(gr), 'sum_orig_bytes': sb, 'sum_median_ns': ns,
                                  'byte_weighted_MBps': sb / (ns * 1e-9) / 1e6,
                                  'median_per_tensor_MBps': st.median(tps)})

# win/tie/loss of PivCo vs better AdaCode per tensor (time)
wtl = []
for sc in MODELS + ['ALL']:
    rs0 = [r for r in rows if sc == 'ALL' or r['model'] == sc]
    for g, gr in groups(rs0).items():
        mode = 'online' if g == 'online' else 'reuse'
        for d in ['enc', 'dec']:
            for t in ['1t', '4t']:
                k = mode + '_' + d + '_ns_' + t
                w = sum(r[k + '_pivco'] < r[k + '_' + r['better_ada']] for r in gr)
                e = sum(r[k + '_pivco'] == r[k + '_' + r['better_ada']] for r in gr)
                wtl.append({'scope': sc, 'group': g, 'direction': 'encode' if d == 'enc' else 'decode', 'threads': t,
                            'n': len(gr), 'pivco_faster': w, 'tie': e, 'pivco_slower': len(gr) - w - e})

# 4T/1T time ratio by size
ratio = []
for sc in MODELS + ['ALL']:
    for sz in [None] + sorted({r['orig_bytes'] for r in rows}):
        rs = [r for r in rows if (sc == 'ALL' or r['model'] == sc) and (sz is None or r['orig_bytes'] == sz)]
        if not rs:
            continue
        for g, gr in groups(rs).items():
            if not gr:
                continue
            mode = 'online' if g == 'online' else 'reuse'
            for d in ['enc', 'dec']:
                for name, pre, short in SERIES:
                    use = [r for r in gr if r['pre_found']] if pre else gr
                    if not use:
                        continue
                    k1 = mode + '_' + d + '_ns_1t'
                    k4 = mode + '_' + d + '_ns_4t'
                    per = [r[pre + k4 + '_' + short] / r[pre + k1 + '_' + short] for r in use]
                    ratio.append({'scope': sc, 'size': 'all' if sz is None else size_label(sz), 'group': g,
                                  'direction': 'encode' if d == 'enc' else 'decode', 'series': name, 'n_tensors': len(use),
                                  'ratio_4t_over_1t_sum': sum(r[pre + k4 + '_' + short] for r in use) / sum(r[pre + k1 + '_' + short] for r in use),
                                  'ratio_4t_over_1t_median_per_tensor': st.median(per),
                                  'speedup_1t_over_4t_sum': sum(r[pre + k1 + '_' + short] for r in use) / sum(r[pre + k4 + '_' + short] for r in use)})

def dump(name, data):
    if not data:
        return
    keys = []
    for d in data:
        for k in d:
            if k not in keys:
                keys.append(k)
    with open(os.path.join(OUT, name), 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(data)

dump('tensor_level_full.csv', rows)
dump('compression_full.csv', comp)
dump('throughput_summary_full.csv', summ)
dump('throughput_vs_better_adacode_full.csv', bsumm)
dump('win_tie_loss_vs_better_adacode.csv', wtl)
dump('ratio_4t_1t_by_size.csv', ratio)
json.dump(checks, open(os.path.join(OUT, 'checks_full.json'), 'w'), indent=1, default=str)

# compact text summary
L = []
L.append('lines: ' + json.dumps(checks['lines']) + ' ok=' + str(checks['lines_ok']) + ' total=' + str(checks['total_rows']))
L.append('isa_pivco_prims: ' + json.dumps(checks['isa_pivco_prims']) + ' all_x86_avx2=' + str(checks['isa_all_x86_avx2']))
L.append('isa_other: ' + json.dumps(checks['isa_other']))
L.append('protocol: ' + json.dumps(checks['protocol']))
L.append('correctness: ' + json.dumps(corr))
L.append('compressed vs preopt zen45 full: ' + json.dumps(cm))
L.append('compressed vs preopt avx2 sample: ' + json.dumps(sm))
L.append('pivco reuse split: ' + json.dumps(checks['pivco_reuse_split']))
L.append('')
L.append('compression (rate % = (1 - comp/orig)*100):')
for c in comp:
    L.append('  ' + c['scope'] + ' n=' + str(c['n']) + ' pivco=' + format(c['pivco_online_rate_pct'], '.4f') +
             ' better_ada=' + format(c['adacode_better_online_rate_pct'], '.4f') +
             ('' if 'contig_online_rate_pct' not in c else ' contig=' + format(c['contig_online_rate_pct'], '.4f') + ' zero=' + format(c['zero_online_rate_pct'], '.4f') +
              ' pivco_reuse=' + format(c['pivco_reuse_rate_pct'], '.4f') + ' better_ada_reuse=' + format(c['adacode_better_reuse_rate_pct'], '.4f') +
              ' pivco<better:' + str(c['pivco_smaller_than_better_ada']) + ' =:' + str(c['pivco_equal_better_ada']) + ' >:' + str(c['pivco_larger_than_better_ada'])))
L.append('')
L.append('throughput MB/s (byte-weighted / per-tensor median):')
for s_ in summ:
    if s_['size'] == 'all':
        L.append('  ' + ' '.join([s_['scope'], s_['group'], s_['direction'], s_['threads'], s_['series'], 'n=' + str(s_['n_tensors']),
                                  format(s_['byte_weighted_MBps'], '.1f'), format(s_['median_per_tensor_MBps'], '.1f')]))
L.append('')
L.append('vs better AdaCode:')
for s_ in bsumm:
    if s_['size'] == 'all':
        L.append('  ' + ' '.join([s_['scope'], s_['group'], s_['direction'], s_['threads'], s_['series'], 'n=' + str(s_['n_tensors']),
                                  format(s_['byte_weighted_MBps'], '.1f'), format(s_['median_per_tensor_MBps'], '.1f')]))
L.append('')
L.append('4T/1T time ratio (sum / median per tensor):')
for s_ in ratio:
    if s_['series'] in ('pivco_opt_x86_avx2', 'pivco_preopt_avx512_zen45'):
        L.append('  ' + ' '.join([s_['scope'], s_['size'], s_['group'], s_['direction'], s_['series'], 'n=' + str(s_['n_tensors']),
                                  format(s_['ratio_4t_over_1t_sum'], '.3f'), format(s_['ratio_4t_over_1t_median_per_tensor'], '.3f')]))
open(os.path.join(OUT, 'SUMMARY_full.txt'), 'w').write('\n'.join(L) + '\n')
print('\n'.join(L))
