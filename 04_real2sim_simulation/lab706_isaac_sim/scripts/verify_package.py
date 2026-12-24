"""Standard-library-only integrity and package-relative path validation."""
import argparse,hashlib,json,sys
from pathlib import Path

def safe_path(root,relative):
    p=(root/relative).resolve()
    if Path(relative).is_absolute() or not p.is_relative_to(root):
        raise ValueError(f'Path escapes package: {relative}')
    return p

def verify(root):
    root=Path(root).resolve();m=json.loads((root/'manifest.json').read_text());checks=json.loads((root/'checksums.json').read_text())
    errors=[]
    for name,expected in checks['sha256'].items():
        p=safe_path(root,name)
        if not p.is_file():errors.append(f'Missing: {name}');continue
        if hashlib.sha256(p.read_bytes()).hexdigest()!=expected:errors.append(f'Changed: {name}')
    for key in ['entrypoint','objects','components','physics','initial_state','cameras','dimensions']:
        if not safe_path(root,m['files'][key]).is_file():errors.append(f'Missing configuration: {key}')
    state=json.loads(safe_path(root,m['files']['initial_state']).read_text());ids=[]
    for d in state['objects']:
        ids.append(d['id'])
        if len(d['position_m'])!=3 or len(d['orientation_wxyz'])!=4:errors.append(f'Invalid pose: {d["id"]}')
        if abs(sum(x*x for x in d['orientation_wxyz'])-1)>1e-5:errors.append(f'Invalid quaternion: {d["id"]}')
    if len(set(ids))!=len(ids):errors.append('Duplicate dynamic object IDs')
    if errors:raise ValueError('\n'.join(errors))
    return {'passed':True,'package_id':m['id'],'version':m['version'],'hashed_files_checked':len(checks['sha256']),'dynamic_initial_states':len(ids)}

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--package-root',type=Path,default=Path(__file__).resolve().parents[1]);args=p.parse_args()
    try:print(json.dumps(verify(args.package_root),ensure_ascii=False))
    except Exception as e:print(f'PACKAGE_VERIFICATION_FAILED: {e}',file=sys.stderr);sys.exit(1)
