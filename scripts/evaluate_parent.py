"""Evaluate exactly one qualified initial parent in a separate, partial diagnostic."""
import argparse
from pathlib import Path
from coalpha.state import read,freeze,file_hash
from coalpha.paper import evaluate
from coalpha.contracts import framework_identity,definition_hash
from coalpha.factor import Factor

def diagnostic(root,run_id):
    if not run_id or Path(run_id).name!=run_id or run_id in ('.','..'):
        raise ValueError('Invalid identifier')
    source=root/'.local/runs/deepseek_reproduction'/run_id
    identity=read(source/'identity.json')
    if identity['framework']!=framework_identity(root):
        raise ValueError('Use the matching source checkout')
    initial=read(source/'generations/initial.json')
    if len(initial['qualified'])!=1:
        raise ValueError('Requires a unique qualified initial candidate')
    factor_id=initial['qualified'][0]
    trial=read(source/'trials'/f'{factor_id}.json')
    spec=Factor.from_dict(trial)
    if (trial['status']!='EVALUATED' or trial['review_status']!='REVIEW_PASSED'
            or trial['task_hash']!=identity['task_hash'] or trial['factor_id']!=factor_id
            or definition_hash(spec.registered())!=trial['definition_hash']):
        raise ValueError('Initial definition or trial invalid')
    reviews=[read(p) for p in (source/'reviews').glob('*.json')]
    gates={r['role'] for r in reviews if r.get('verdict')=='PASS'
           and all(r.get(k)==trial[k] for k in ('candidate_id','source_hash','definition_hash','task_hash'))}
    if gates!={'code_quality_agent','judge_agent'}:
        raise ValueError('Missing bound reviews')
    dest=source.with_name(run_id+'-initial-only')
    freeze(dest/'identity.json',identity|{'parent_run_id':run_id})
    freeze(dest/'status.json',{'status':'INITIAL_PARENT_ONLY','trial_sha256':file_hash(source/'trials'/f'{factor_id}.json')})
    freeze(dest/'candidate_pool.json',[trial])
    cfg=identity['config']
    return evaluate(root,'deepseek_reproduction',cfg['dataset'],cfg['horizon'],dest.name,'Ridge',allow_partial=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run_id')
    result=diagnostic(Path(__file__).resolve().parents[1],parser.parse_args().run_id)
    print(result['measured'])
