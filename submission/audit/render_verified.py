"""Render verified triangular fields and archived hexahedral fields; no color-bin remapping."""
from pathlib import Path
import numpy as np,matplotlib;matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from matplotlib.cm import ScalarMappable
from matplotlib.ticker import MaxNLocator
from PIL import Image
import sys,json
P=Path(__file__).resolve().parent;G=P.parents[1]/'graphics';sys.path.insert(0,str(G))
import render3d as r3
r3.O=P;r3.R=P/'vtk_rendering';r3.R.mkdir(exist_ok=True)
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'axes.titlesize':12,'axes.labelsize':11,'xtick.labelsize':10,'pdf.fonttype':42})
fig=plt.figure(figsize=(9.6,7.8));grid=fig.add_gridspec(5,3,height_ratios=[1,.065,.16,1,.065],left=.035,right=.975,bottom=.095,top=.95,wspace=.08,hspace=.20);meta={}
for i,g in enumerate(['hole','notch']):
 a,b=[np.load(P/f'tri_{g}_{k}.npz') for k in ['linear','nonlinear']];k=int(np.argmax(a['load']));c=0 if i==0 else 2;ss=[np.einsum('eij,ej->ei',z['B'],z['U'][k][z['ix']])[:,c] for z in [a,b]];d=ss[1]-ss[0];lo=min(s.min() for s in ss);hi=max(s.max() for s in ss);m=max(abs(d));assert lo>0
 for j,(v,cm,lims,label) in enumerate(zip(ss+[d],['turbo','turbo','RdBu_r'],[(lo,hi),(lo,hi),(-m,m)],['Linear hereditary','Nonlinear generator','Signed difference'])):
  ax=fig.add_subplot(grid[i*3,j]);ax.tripcolor(a['p'][:,0],a['p'][:,1],triangles=a['e'],facecolors=v,shading='flat',cmap=cm,vmin=lims[0],vmax=lims[1],edgecolors='none',antialiased=False,rasterized=True);ax.set_aspect('equal');ax.set(xlim=(0,1),ylim=(0,1));ax.axis('off');ax.set_title(f'({"abcdef"[3*i+j]}) {label}',loc='left',fontweight='semibold',pad=5)
 for j,cm,l,label in [(slice(0,2),'turbo',(lo,hi),r'Tension: $\varepsilon_{xx}$' if i==0 else r'Shear: $\gamma_{xy}$'),(2,'RdBu_r',(-m,m),r'$\Delta\varepsilon_{xx}$' if i==0 else r'$\Delta\gamma_{xy}$')]:
  cb=fig.colorbar(ScalarMappable(norm=Normalize(*l),cmap=cm),cax=fig.add_subplot(grid[i*3+1,j]),orientation='horizontal');cb.set_label(label,labelpad=2);cb.locator=MaxNLocator(nbins=4);cb.update_ticks()
 meta[g]={'pair_limits':[float(lo),float(hi)],'difference_limits':[-float(m),float(m)],'step':k}
fig.text(.5,.018,'Constant-strain triangles on the reference mesh; reconstructed nodal histories, no smoothing.',ha='center',fontsize=9.5)
for ext in ['pdf','png']:fig.savefig(P/f'figure3.{ext}',dpi=600,bbox_inches='tight',pad_inches=.04)
Image.open(P/'figure3.png').save(P/'figure3.tiff',compression='tiff_lzw',dpi=(600,600));plt.close(fig)
r3.fields();(P/'render_parameters.json').write_text(json.dumps({'figure3':meta,'figure9':r3.meta},indent=2));print('rendered figures 3 and 9')
