import json, os, glob, collections, statistics as st
# Usage: python3 analysis/analyze_all.py [results_dir] [out_json]
import sys
_HERE=os.path.dirname(os.path.abspath(__file__))
R=os.path.abspath(sys.argv[1] if len(sys.argv)>1 else os.path.join(_HERE,'..','results'))
OUT=sys.argv[2] if len(sys.argv)>2 else os.path.join(_HERE,'findings.json')
def load(p): return [json.loads(l) for l in open(p)]
out={}
for d in sorted(glob.glob(R+'/*__*/')):
    name=os.path.basename(d.rstrip('/'))
    cfg=json.load(open(d+'run_config.json'))
    runs={c:load(d+f'{c}__order0.jsonl') for c in ('none','prepmem')}
    res={}
    for c,L in runs.items():
        n=len(L)
        roles=collections.Counter()
        for r in L: roles.update(r['llm_calls_by_role'])
        ops=collections.Counter(); reused=collections.Counter(); actions=collections.Counter(); mk=collections.Counter()
        qprep=0; nprep=0; failed_steps=0; steps_tot=0
        for r in L:
            p=[s for s in r['steps'] if s['op']['op_type'] in ('derive','normalize')]
            if p: qprep+=1
            nprep+=len(p)
            for s in p:
                ops[s['op']['op_type']]+=1; steps_tot+=1
                if not s['ok']: failed_steps+=1
                if s.get('reused'): reused[s['op']['op_type']]+=1
            for dd in r['decisions']:
                actions[dd['action']]+=1; mk[str(dd.get('match_kind'))]+=1
        funcs=collections.Counter(s['function'] for r in L for s in r['steps'] if s['op']['op_type']!='filter')
        res[c]=dict(n=n, acc=sum(r['correct'] for r in L)/n,
            calls=sum(r['llm_calls'] for r in L)/n,
            roles={k:v/n for k,v in roles.items()},
            ptok=sum(r['prompt_tokens'] for r in L)/n, ctok=sum(r['completion_tokens'] for r in L)/n,
            lat=sum(r['llm_latency_s'] for r in L)/n,
            lat_total_h=sum(r['llm_latency_s'] for r in L)/3600,
            errors=sum(1 for r in L if r['error']), empty_pred=sum(1 for r in L if not r['predicted']),
            q_with_prep=qprep/n, prep_ops_per_q=nprep/n, ops=dict(ops), reused=dict(reused),
            actions=dict(actions), match_kind=dict(mk), failed_steps=failed_steps, steps_tot=steps_tot,
            funcs=dict(funcs.most_common(12)))
    # paired
    a={r['example_id']:r for r in runs['none']}; b={r['example_id']:r for r in runs['prepmem']}
    ids=[i for i in a if i in b]
    harm=[i for i in ids if a[i]['correct'] and not b[i]['correct']]
    help_=[i for i in ids if not a[i]['correct'] and b[i]['correct']]
    same_pred=sum(1 for i in ids if a[i]['predicted']==b[i]['predicted'])
    same_sql=sum(1 for i in ids if a[i]['sql']==b[i]['sql'])
    # per position (prepmem): calls by programmer by position
    pos=collections.defaultdict(list); posr=collections.defaultdict(lambda:[0,0])
    for r in runs['prepmem']:
        pos[r['position']].append(r['llm_calls_by_role'].get('programmer',0)+r['llm_calls_by_role'].get('executor_fix',0))
        for s in r['steps']:
            if s['op']['op_type']!='filter':
                posr[r['position']][1]+=1
                if s.get('reused'): posr[r['position']][0]+=1
    posn=collections.defaultdict(list)
    for r in runs['none']:
        posn[r['position']].append(r['llm_calls_by_role'].get('programmer',0)+r['llm_calls_by_role'].get('executor_fix',0))
    # prep-stage calls (programmer+executor_fix)
    def prep(L): return sum(r['llm_calls_by_role'].get('programmer',0)+r['llm_calls_by_role'].get('executor_fix',0) for r in L)
    # harmed/helped details
    det=[]
    for i in harm+help_:
        det.append(dict(id=i, kind='harm' if i in harm else 'help', q=a[i]['question'], gold=a[i]['gold'],
            none_pred=a[i]['predicted'], mem_pred=b[i]['predicted'], none_sql=a[i]['sql'], mem_sql=b[i]['sql'],
            mem_reused=[ (s['op']['intent'],s.get('action')) for s in b[i]['steps'] if s['op']['op_type']!='filter'],
            none_steps=[(s['op']['intent'],s['function']) for s in a[i]['steps'] if s['op']['op_type']!='filter'],
            mem_decisions=[(d['action'],d['match_kind'],d['reason'][:80]) for d in b[i]['decisions']]))
    out[name]=dict(model=cfg['model'], dataset=cfg['dataset'], n_tables=cfg.get('n_sample_tables'), res=res,
        paired=dict(n=len(ids), harm=len(harm), help=len(help_), same_pred=same_pred, same_sql=same_sql),
        prep_calls=dict(none=prep(runs['none']), prepmem=prep(runs['prepmem'])),
        pos_prepcalls={k:(round(st.mean(posn[k]),3), round(st.mean(pos[k]),3), len(pos[k])) for k in sorted(pos)},
        pos_reuse={k:posr[k] for k in sorted(posr)}, details=det)
json.dump(out, open(OUT,'w'), indent=1, default=str)
for k,v in out.items():
    print('=====',k, v['paired'], 'prepcalls',v['prep_calls'])
    for c in ('none','prepmem'):
        r=v['res'][c]; print(c, {x:(round(y,3) if isinstance(y,float) else y) for x,y in r.items() if x not in ('funcs',)})
    print('pos (none,prepmem prep calls,n):',v['pos_prepcalls'])
    print('pos reuse:',v['pos_reuse'])
