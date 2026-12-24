import numpy as np,json,matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from pathlib import Path
r=Path('work/frames10-audit');d=np.load(r/'trajectories.npz');t=d['t'];o=d['odom'];p=d['corrected'];m=d['map_odom'];b=(t>=125)&(t<140);e=t>=235;bp=p[b,:2].mean(0);bo=o[b,:2].mean(0);angle=np.mean(m[b,2]);R=np.array([[np.cos(angle),-np.sin(angle)],[np.sin(angle),np.cos(angle)]]);fixed=(o[:,:2]-bo)@R.T
fig,ax=plt.subplots(2,2,figsize=(12,9),layout='constrained');fig.suptitle('Go2 10-frame run: improved coverage, residual pose difference',fontsize=15)
a=ax[0,0];sel=t>=140;mp=(p[:,:2]-bp)*100;a.plot(fixed[sel,0]*100,fixed[sel,1]*100,color='darkorange',label='Odom, aligned once at baseline');a.plot(mp[sel,0],mp[sel,1],color='seagreen',label='Map robot pose');a.scatter(0,0,c='royalblue',s=40,label='Baseline, 125-140 s');a.scatter(*mp[e].mean(0),c='red',marker='x',s=70,label='Final, >=235 s');a.set(title='A  Motion relative to initial stationary position',xlabel='map x displacement (cm)',ylabel='map y displacement (cm)');a.axis('equal');a.grid(alpha=.2);a.legend(fontsize=8)
a=ax[0,1];x=np.arange(3);w=.34;ov=[10.5,8.8,np.linalg.norm(o[e,:2].mean(0)-bo)*100];mv=[4.1,47.5,np.linalg.norm(p[e,:2].mean(0)-bp)*100];a.bar(x-w/2,ov,w,label='Odom');a.bar(x+w/2,mv,w,label='Map pose')
for xx,v in zip(x-w/2,ov):a.text(xx,v+.7,f'{v:.1f}',ha='center')
for xx,v in zip(x+w/2,mv):a.text(xx,v+.7,f'{v:.1f}',ha='center')
a.set(xticks=x,xticklabels=['25-frame run','1-frame run','10-frame run'],ylim=(0,58),ylabel='position difference (cm)',title='B  Estimated start/end position difference');a.legend();a.grid(axis='y',alpha=.2)
a=ax[1,0];values=[29,3,24];a.bar(['25-frame run','1-frame run','10-frame run'],values,color=['seagreen','darkorange','steelblue'])
for i,v in enumerate(values):a.text(i,v+.5,str(v),ha='center')
a.set(title='C  Recorded scans: usable directions under 60-beam sampling',ylabel='median usable directions',ylim=(0,35));a.grid(axis='y',alpha=.2)
a=ax[1,1];sy=t>=140;wrap=lambda x:(x+np.pi)%(2*np.pi)-np.pi;ob=np.arctan2(np.sin(o[b,2]).mean(),np.cos(o[b,2]).mean());pb=np.arctan2(np.sin(p[b,2]).mean(),np.cos(p[b,2]).mean());
for values,color,label in [(wrap(o[sy,2]-ob),'darkorange','Odom heading vs baseline'),(wrap(p[sy,2]-pb),'seagreen','Map heading vs baseline')]:
 values=values.copy();values[1:][np.abs(np.diff(values))>np.pi]=np.nan;a.plot(t[sy],np.degrees(values),color=color,label=label)
last=d['am_t'][-1];a.axvline(last,color='red',linestyle='--',label=f'Last new AMCL pose: {last:.1f} s');a.axvspan(last,t[-1],color='gray',alpha=.12);a.set(title='D  Heading and AMCL pose publication',xlabel='seconds since recording began',ylabel='wrapped heading difference (degrees)');a.legend(fontsize=8,loc='lower right');a.grid(alpha=.2)
fig.savefig('outputs/Go2十帧测试与三组对比_2026-10-16.png',dpi=160)
# Save exactly the reported comparison, excluding pre-initialization transforms.
summary={'baseline_seconds':[125,140],'final_seconds':[235,float(t[-1])],'physical_return_confirmed_by_user':True,'user_observation':'Returned to the same position and heading; visual result improved.','closure':{}}
for key in ['odom','corrected']:
 a=d[key];delta=a[e,:2].mean(0)-a[b,:2].mean(0);yaw0=np.arctan2(np.sin(a[b,2]).mean(),np.cos(a[b,2]).mean());yaw1=np.arctan2(np.sin(a[e,2]).mean(),np.cos(a[e,2]).mean());summary['closure'][key]={'delta_xy_m':delta.tolist(),'distance_m':float(np.linalg.norm(delta)),'yaw_delta_deg':float(np.degrees(wrap(yaw1-yaw0)))}
(r/'comparison.json').write_text(json.dumps(summary,indent=2))
