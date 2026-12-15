import pathlib,zipfile,json
import pandas as pd,numpy as np
from scipy.spatial import Delaunay
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
P=pathlib.Path(__file__).resolve().parent
z=zipfile.ZipFile(P.parent/'New folder (2).zip'); names=sorted([n for n in z.namelist() if '_fields_' in n],key=lambda n:float(n.split('_fields_')[1].split(' ')[0]));frames=[pd.read_csv(z.open(n),skiprows=5).set_index('id') for n in names]
ids=frames[0].index
for d in frames[1:]:ids=ids.intersection(d.index)
ids=ids.sort_values();ref=frames[0].loc[ids,['x','y','z']].to_numpy();tri=Delaunay(ref[:,:2]).simplices
stats=[]
for k,d in enumerate(frames):
 f=d.loc[ids];p=np.percentile(f.epsilon_y,[5,50,95]);stats.append(dict(frame=k,export_time_s=float(names[k].split('_fields_')[1].split(' ')[0]),points=len(d),common_points=len(ids),axial_p05_pct=p[0],axial_median_pct=p[1],axial_p95_pct=p[2],spread_pct_points=p[2]-p[0],median_axial_displacement_mm=float(np.median(f.displacement_y))))
pd.DataFrame(stats).to_csv(P/'nist_field_statistics.csv',index=False)
fig,axes=plt.subplots(1,3,figsize=(8,4),layout='constrained');vals=[frames[k].loc[ids].epsilon_y.to_numpy() for k in (4,12,35)];vmax=max(v.max() for v in vals);vmin=min(v.min() for v in vals)
for ax,k,v in zip(axes,(4,12,35),vals):
 sc=ax.scatter(ref[:,0],ref[:,1],c=v,s=4,vmin=vmin,vmax=vmax,cmap='viridis');ax.set_aspect('equal');ax.set_title(f'Export frame {k}');ax.set_xlabel('X (mm)')
axes[0].set_ylabel('Y (mm)');fig.colorbar(sc,ax=axes,label='Exported axial strain (%)');fig.savefig(P/'nist_replayed_fields.png',dpi=220);plt.close(fig)
out=dict(frames=len(frames),common_points=len(ids),unfiltered_triangles=len(tri),coordinate_range=np.ptp(ref,axis=0).tolist(),frame4=stats[4],frame35=stats[35],note='DIC export time labels are not synchronized physical trigger times; no load-frame or mapping CSV supplied.')
(P/'nist_audit.json').write_text(json.dumps(out,indent=2));print(json.dumps(out,indent=2))
