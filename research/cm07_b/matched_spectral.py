from run import *
rows=[]
for g in [9,17,33,65,129,257]:
 d=evaluate(64,16,0,'four_times','offgrid','fixed',g,F(1,10**6));rows.append(d['row'])
# same spatial/time history, same physical observations and support verification, adaptive master
p=P/'cert_offgrid_four_times_0_64_16_joint_9_1000000.json';rows.insert(0,json.loads(p.read_text())['row'])
with open(P/'matched_spectral.csv','w') as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
