#!/usr/bin/env python3
"""Design fixtures only. Python 3.10+, standard library. Never grants execution or release."""
from pathlib import Path
import json,sys,hashlib,re,copy,csv
ROOT=Path(__file__).resolve().parent
NAMES=['component','handoff','recipe','study','receipt','verdict']
def need(ok,why):
    if not ok:raise ValueError(why)
def kv(items):
    out={}
    for k,v in items:
        need(k not in out,'DUPLICATE_KEY')
        out[k]=v
    return out
def read(p):
    return json.loads(p.read_text('utf-8'),object_pairs_hook=kv,parse_constant=lambda _:need(False,'NONFINITE'))
def digest(x):
    return hashlib.sha256(json.dumps(x,sort_keys=True,ensure_ascii=False,separators=(',',':'),allow_nan=False).encode()).hexdigest()
def typed(x,s):
    t=s['type']
    need(type(x)=={'object':dict,'array':list,'integer':int,'string':str,'boolean':bool}[t],'TYPE')
    if 'const' in s:need(x==s['const'],'CONST')
    if 'enum' in s:need(x in s['enum'],'ENUM')
    if t=='object':
        need(set(x)==set(s['required']),'FIELDS')
        for k,v in x.items():typed(v,s['properties'][k])
    elif t=='array':
        need(s.get('minItems',0)<=len(x)<=s.get('maxItems',1<<20),'LENGTH')
        if s.get('uniqueItems'):need(len({digest(i) for i in x})==len(x),'DUPLICATE')
        for v in x:typed(v,s['items'])
    elif t=='integer':need(s.get('minimum',-(1<<53))<=x<=s.get('maximum',1<<53),'RANGE')
    elif t=='string':
        need(len(x)>=s.get('minLength',0),'EMPTY')
        if 'pattern' in s:need(re.fullmatch(s['pattern'],x) is not None,'PATTERN')
def verify(rows):
    for idx,key in enumerate(NAMES):
        x=rows[key]
        typed(x,read(ROOT/'contracts'/(key+'.schema.json')))
        if idx:need(x['previous_sha256']==digest(rows[NAMES[idx-1]]),'CHAIN')
    c,h,r,s,t,v=[rows[k] for k in NAMES]
    keep=c['new_to_old']; inverse=c['old_to_new']; e=c['e_original']; k=c['k']
    need(len(inverse)==e and k<=len(keep)<=e and max(keep)<e,'ROUTING')
    need(set(c['protected'])<=set(keep),'PROTECTED')
    need(inverse==[keep.index(i) if i in keep else -1 for i in range(e)],'INVERSE')
    need(len(c['channels'])==len(keep),'CHANNEL_COUNT')
    for m in c['channels']:
        need(len(m)==c['width_child'] and max(m)<c['width_parent'] and len(m)==len(set(m)),'CHANNELS')
    need(c['shared_preserved'] and c['standalone'] and c['parent_reads']==0,'STANDALONE')
    need(c['layout_in']==c['layout_out'] and c['tie_break']=='original_id','LAYOUT')
    need(h['evidence_kind']=='fixture' and h['status']=='simulation_only','CLASS')
    need(h['nonzero_hits']>0 and h['mask_match'] and h['revert_match'] and h['access_granted'],'HANDOFF')
    need(set(h['data_roles'])=={'train','calibration','dev'},'LEAK')
    need(h['unrecovered_sha256']!=h['teacher_sha256'],'BASELINE')
    need(r['parameter_source_sha256']==c['payload_sha256'] and r['teacher_sha256']==h['teacher_sha256'],'BINDING')
    need(r['train_tokenizer_sha256']==c['tokenizer_sha256']==h['teacher_tokenizer_sha256'],'TOKENIZER')
    need(len(r['train_seeds'])>=3 and r['k']==k and r['max_ids']==keep,'TRAIN')
    groups=r['training_subnets']+[r['heldout_ids']]
    norm=[tuple(sorted(g)) for g in groups]
    need(len(set(norm))==len(norm),'HELDOUT')
    need(tuple(sorted(keep)) in norm[:-1],'MAX_PATH')
    for g in groups:
        need(k<=len(g)<=len(keep) and set(c['protected'])<=set(g)<=set(keep),'SUBNET')
    need(not set(r['trainable'])&set(r['frozen']),'ALIAS')
    need(not r['uses_holdout_feedback'] and r['stop_teacher_grad'],'TEACHER')
    need(s['seeds']==r['train_seeds'] and s['split']=='dev' and not s['paid_allowed'],'STUDY')
    need(s['candidate_sha256']!=s['control_sha256'],'SELF_COMPARISON')
    need(t['candidate_sha256']==s['candidate_sha256'] and t['control_sha256']==s['control_sha256'],'CANDIDATE')
    need(t['expected_epoch']==t['observed_epoch']==s['lease_epoch'],'STALE')
    need(t['actual_backend']==s['backend'] and t['executed_nodes']>0,'BACKEND')
    need(t['spent_millis']+t['outstanding_millis']<=s['budget_millis'],'BUDGET')
    expected={(a,project,seed) for a in ['control','candidate'] for project in s['projects'] for seed in s['seeds']}
    actual={(i['arm'],i['project'],i['seed']) for i in t['outcomes']}
    need(expected==actual and len(actual)==len(t['outcomes']),'PAIR_SET')
    need(t['runner']!=v['reviewer'] and v['reviewer']!=s['proposer'],'REVIEW')
    need(v['release_allowed'] is False and v['decision']=='SIMULATION_ONLY','RELEASE')
    totals={(i['arm'],i['project'],i['seed']):int(i['success']) for i in t['outcomes']}
    delta=sum(totals['candidate',p,z]-totals['control',p,z] for p in s['projects'] for z in s['seeds'])
    need(delta==v['paired_delta_numerator'] and len(expected)//2==v['paired_delta_denominator'],'AGGREGATE')
def link(rows):
    for a,b in zip(NAMES,NAMES[1:]):rows[b]['previous_sha256']=digest(rows[a])
def regression(rows):
    verify(rows)
    c,h,r,s,t,v=[rows[k] for k in NAMES]
    bad=[
        ('component','new_to_old',[0,2,2,7],'DUPLICATE'),
        ('component','old_to_new',[0]*8,'INVERSE'),
        ('component','protected',[5],'PROTECTED'),
        ('component','k',5,'ROUTING'),
        ('component','parent_reads',1,'STANDALONE'),
        ('component','channels',[[0,1,2,4]]*4,'CHANNELS'),
        ('handoff','nonzero_hits',0,'HANDOFF'),
        ('handoff','data_roles',['train','dev','sealed'],'LEAK'),
        ('handoff','revert_match',False,'HANDOFF'),
        ('recipe','parameter_source_sha256','e'*64,'BINDING'),
        ('recipe','train_tokenizer_sha256','a'*64,'TOKENIZER'),
        ('recipe','heldout_ids',list(reversed(r['training_subnets'][1])),'HELDOUT'),
        ('recipe','training_subnets',[[0,2,4,7],[0,7]],'SUBNET'),
        ('recipe','trainable',[r['frozen'][0]],'ALIAS'),
        ('recipe','uses_holdout_feedback',True,'TEACHER'),
        ('study','paid_allowed',True,'STUDY'),
        ('study','control_sha256',s['candidate_sha256'],'SELF_COMPARISON'),
        ('receipt','outcomes',t['outcomes'][:-1],'PAIR_SET'),
        ('receipt','outcomes',t['outcomes'][:-1]+[t['outcomes'][0]],'PAIR_SET'),
        ('receipt','observed_epoch',3,'STALE'),
        ('receipt','actual_backend','cuda','BACKEND'),
        ('receipt','outstanding_millis',s['budget_millis'],'BUDGET'),
        ('receipt','candidate_sha256','d'*64,'CANDIDATE'),
        ('verdict','reviewer',t['runner'],'REVIEW'),
        ('verdict','release_allowed',True,'RELEASE'),
        ('verdict','paired_delta_numerator',10,'AGGREGATE'),
        ('verdict','unknown',1,'FIELDS'),
        ('verdict','previous_sha256','0'*64,'CHAIN')]
    for a,b,val,reason in bad:
        other=copy.deepcopy(rows)
        other[a][b]=val
        if reason!='CHAIN':link(other)
        try:verify(other)
        except ValueError as exc:
            need(str(exc)==reason,f'wrong rejection for {a}/{b}: {exc}');print('EXPECTED',a,b,reason)
        else:raise RuntimeError('accepted negative '+a+'/'+b)
    print('OK 1 fixture sequence and',len(bad),'expected rejections; no execution or release')
def tasks():
    with (ROOT/'development.csv').open(encoding='utf-8-sig') as f:rows=list(csv.DictReader(f))
    wanted={f'{p}.{i:02}' for p in ['A1','A2','A3','A4','B1','B2'] for i in range(1,11)}
    seen=set();parents=set();links={};tests=set()
    for row in rows:
        k=row['id']
        need(k not in seen,'DUPLICATE_TASK')
        deps=set(row['dependencies'].split())
        need(deps<=seen,'ORDER')
        links[k]=deps;seen.add(k);parents.update(row['prior_D'].split())
        need(row['accept'] and row['reject'],'NO_ORACLE')
        tests.update(['T-'+k+'-pos','T-'+k+'-neg'])
    need(seen==wanted and parents=={f'D{i:02}' for i in range(1,37)},'COVERAGE')
    with (ROOT/'acceptance.csv').open(encoding='utf-8-sig')as f:cases=list(csv.DictReader(f))
    need(len(cases)==len(tests) and {c['test_id'] for c in cases}==tests,'CASES')
    ancestors={'B2.10'}
    for row in reversed(rows):
        if row['id'] in ancestors:ancestors.update(links[row['id']])
    need(ancestors==seen,'ORPHAN_TASK')
    print('OK 60 tasks, 36 prior IDs, 120 planned cases, complete dependency closure')
if __name__=='__main__':
    rows={k:read(ROOT/'examples'/(k+'.json')) for k in NAMES}
    tasks()
    regression(rows)
