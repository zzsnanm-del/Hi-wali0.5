import tarfile,json,sys,yaml
rows=[]
with tarfile.open(fileobj=sys.stdin.buffer,mode='r|*') as tar:
 for member in tar:
  name=member.name
  if not member.isfile() or member.size>100000 or not (name.startswith('tmp/launch_params_') or name.startswith('tmp/tmp')):continue
  if member.mtime<1792163340:continue
  data=tar.extractfile(member).read().decode(errors='replace')
  try:p=yaml.safe_load(data)
  except Exception:continue
  if not isinstance(p,dict):continue
  if 'amcl' in p:
   a=p['amcl']['ros__parameters'];rows.append({'path':name,'mtime':member.mtime,'amcl':{k:a.get(k) for k in ['max_beams','alpha4','update_min_a','update_min_d','min_particles','max_particles']}})
  else:
   a=p.get('/**',{}).get('ros__parameters',{})
   if 'max_clouds' in a:rows.append({'path':name,'mtime':member.mtime,'accumulator':a})
print(json.dumps(rows,indent=2))
