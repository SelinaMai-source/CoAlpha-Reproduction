"""Preflight or explicitly run a pinned upstream application in its own environment."""
import argparse
import ast
import hashlib
import json
from pathlib import Path
import subprocess
import sys

MODULES={'AlphaAgent':['fire','qlib','openai','pandas','pydantic_settings','pandarallel','langchain','tiktoken','catboost'],'AutoAlpha':['rqdatac','rqfactor','pandas','tqdm']}

def prepare(root,method,python):
    item=json.loads((root/'configs/comparators.json').read_text())[method]
    clone=root/'.local/external'/method
    if not (clone/'.git').is_dir():
        raise ValueError('Missing private checkout under .local/external')
    def git(*args):
        return subprocess.check_output(['git',*args],cwd=clone,text=True).strip()
    if git('rev-parse','HEAD')!=item['pinned_commit'] or git('status','--porcelain','--untracked-files=no'):
        raise ValueError('Upstream revision or tracked files differ')
    entry=clone/item['source_entry']
    ast.parse(entry.read_text())
    flags=['--step_n','1'] if method=='AlphaAgent' else []
    probe="import importlib.util,json,sys; print(json.dumps([m for m in sys.argv[1:] if importlib.util.find_spec(m) is None]))"
    missing=json.loads(subprocess.check_output([python,'-I','-c',probe,*MODULES[method]],text=True,cwd=clone))
    result={'method':method,'upstream_commit':item['pinned_commit'],'entry':item['source_entry'],
            'entry_sha256':hashlib.sha256(entry.read_bytes()).hexdigest(),'arguments':flags,'missing_modules':missing,
            'status':'MISSING_DEPENDENCIES' if missing else 'ENTRY_READY','measured':False}
    return clone,[str(python),str(entry),*flags],result

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('method',choices=list(MODULES))
    parser.add_argument('--python',type=Path,required=True)
    parser.add_argument('--execute',action='store_true')
    parser.add_argument('--private-config',type=Path)
    args=parser.parse_args()
    root=Path(__file__).resolve().parents[1]
    clone,cmd,result=prepare(root,args.method,args.python.absolute())
    print(json.dumps(result,sort_keys=True),flush=True)
    if not args.execute:
        return
    if result['missing_modules'] or not args.private_config:
        parser.error('Supply a provisioned interpreter and an explicit private configuration')
    conf=json.loads(args.private_config.read_text())
    if conf.get('upstream_commit')!=result['upstream_commit'] or conf.get('method')!=args.method:
        parser.error('The private configuration must identify this pinned application')
    home=root/'.local/external-runtime'/args.method
    home.mkdir(mode=0o700,parents=True,exist_ok=True)
    env={'HOME':str(home),'PATH':str(args.python.absolute().parent)+':/usr/bin:/bin',
         'PYTHONDONTWRITEBYTECODE':'1','PYTHONPATH':str(clone),'USE_LOCAL':'True'}
    private=conf['environment']
    if not isinstance(private,dict) or set(env)&set(private):
        parser.error('Invalid environment or attempted runtime override')
    with (home/'process.log').open('wb') as output:
        run=subprocess.run(cmd,cwd=clone,env=env|private,stdout=output,stderr=subprocess.STDOUT,
                           timeout=conf.get('timeout_seconds',3600))
    sys.exit(run.returncode)

if __name__=='__main__':
    main()
