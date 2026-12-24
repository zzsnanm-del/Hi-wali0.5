import numpy as np,json
from pathlib import Path
import registration_core as c
r=Path('work/measured-distance-audit');c.data=np.load(r/'windows.npz');out=[]
for a,b in [('far_a','start_a'),('start_a','far_a'),('far_b','start_a'),('start_b','start_a'),('far_b','far_a')]:
 v=c.match(a,b,seeds=[1,2,3,4,5]);out.append(v);(r/'registration.json').write_text(json.dumps(out,indent=2));p=v['best'];print(a,b,np.round(p['xyz_m'],4),np.round(p['roll_pitch_yaw_deg'],3),round(p['symmetric_coverage'],3),flush=True)
