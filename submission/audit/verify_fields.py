from pathlib import Path
import json,sys,numpy as np
ROOT=Path(__file__).resolve().parents[2]; G=ROOT/'graphics';sys.path.insert(0,str(G/'inputs/v3_stage4'));import fe3d
sys.path.insert(0,str(G));import recover_tri
out={'figure3':{},'figure9':{}}
for geom in ['hole','notch']:
 for kind in ['linear','nonlinear']:
  key=f'{geom}_{kind}';old=np.load(G/'inputs'/f'tri_reconstructed_{key}.npz');raw=np.load(G/'inputs'/f'field_{key}.npz');info=json.load(open(G/'triangle_recovery.json'))[key]
  err,z=recover_tri.rec(geom,kind,info['order'],info['diagonal'],info['axis'],info['layout'],np.sqrt if info['reaction_normalization']=='sqrt' else lambda n:1)
  k=int(np.argmax(z['load']));c=0 if geom=='hole' else 2;s=np.einsum('eij,ej->ei',z['B'],z['U'][k][z['ix']])[:,c];t=np.einsum('eij,ej->ei',old['B'],old['U'][k][old['ix']])[:,c];A=raw['A'].reshape(10,-1,20);lagerr=max(float(np.max(np.abs(A[lag:,:,j*10+lag]-A[:10-lag,:,j*10]))) for j in range(2) for lag in range(10));assert err<1e-12 and lagerr<1e-12 and np.array_equal(z['e'],old['e']) and np.max(abs(s-t))<1e-12
  out['figure3'][key]={'source_keys':raw.files,'coefficient_error':float(err),'lag_error':lagerr,'reconstructed_displacement_difference':float(np.max(abs(z['U']-old['U']))),'strain_difference':float(np.max(abs(s-t))),'strain_range':[float(s.min()),float(s.max())],'time_index':k,'mesh_elements':len(z['e'])};np.savez_compressed(Path(__file__).parent/f'tri_{key}.npz',**z);print(key,out['figure3'][key],flush=True)
for drive in [0,1]:
 for gamma in [0,1200]:
  key=f'hex_8_{drive}_{gamma}';old=np.load(G/'inputs/v3_stage4'/f'{key}.npz');new,info=fe3d.run(8,drive,gamma);assert all(np.array_equal(old[q],new[q]) for q in ['p','e','incl','free','move','load']);k=int(np.argmax(old['load']))
  def strain(z):
   x=z['p'][z['e']];signs=np.sign(x-x.mean(1)[:,None,:]);grads=signs/(4*np.ptp(x,axis=1)[:,None,:]);grad=np.einsum('eic,eid->ecd',z['U'][k].reshape(-1,3)[z['e']],grads);return grad[:,0,0] if drive==0 else grad[:,0,1]+grad[:,1,0]
  s,t=strain(old),strain(new);result={q:float(np.max(abs(old[q]-new[q]))) for q in ['U','A','y','forces']};result.update({'strain_max_abs_difference':float(np.max(abs(s-t))),'strain_range':[float(s.min()),float(s.max())],'time_index':k,'nodes':len(old['p']),'elements':len(old['e'])});assert result['U']<1e-9 and result['strain_max_abs_difference']<1e-8 and result['A']<1e-9 and result['y']<1e-9
  out['figure9'][key]=result;print(key,result,flush=True);(Path(__file__).parent/'field_verification.json').write_text(json.dumps(out,indent=2))
