#!/usr/bin/env python3
"""Inspect a resized DeformableGym pillow as an unapproved backup, offline only."""
import json
from pathlib import Path
import numpy as np
import trimesh
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

ROOT=Path(__file__).resolve().parents[1]
src=ROOT/'risk_mvp/assets/expansion_48/deformable_gym/pillow_small/pillow_small.vtk'
out=ROOT/'outputs/risk_mvp/dataset48_soft_visual_v1/pillow_backup'
out.mkdir(parents=True,exist_ok=True)
tokens=src.read_text().split()
i=tokens.index('POINTS');n=int(tokens[i+1]);start=i+3
points=np.asarray(tokens[start:start+3*n],float).reshape(n,3)
j=tokens.index('CELLS');count=int(tokens[j+1]);k=j+3;cells=[]
for _ in range(count):
    size=int(tokens[k]); k+=1
    if size!=4: raise ValueError('expected 4-node tetrahedra')
    cells.append([int(x) for x in tokens[k:k+4]]);k+=4
t=np.asarray(cells)
ct=tokens.index('CELL_TYPES');size=int(tokens[ct+1]);types=np.asarray(tokens[ct+2:ct+2+size],int)
if size!=count or not np.all(types==10):raise ValueError('VTK cell type is not tetrahedron')
if t.min()<0 or t.max()>=len(points):raise ValueError('invalid vertex indices')
p=points[t];d=p[:,1:]-p[:,:1]
vol6=np.abs(np.einsum('ij,ij->i',np.cross(d[:,0],d[:,1]),d[:,2]))
edge2=sum(np.sum((p[:,i]-p[:,j])**2,axis=1) for i in range(4) for j in range(i+1,4))
q=12*(vol6/2)**(2/3)/edge2
faces=np.concatenate([t[:,[0,1,2]],t[:,[0,1,3]],t[:,[0,2,3]],t[:,[1,2,3]]])
boundary,cnt=np.unique(np.sort(faces,axis=1),axis=0,return_counts=True);boundary=boundary[cnt==1]
scale=0.30
v=(points-(points.min(0)+points.max(0))/2)*scale
surface=trimesh.Trimesh(vertices=v,faces=boundary,process=True)
trimesh.repair.fix_normals(surface)
surface.export(out/'pillow_surface.obj')
np.savez_compressed(out/'pillow_source_tets_scaled.npz',vertices_m=v,tetrahedra=t)
data={'asset':'DeformableGym pillow_small','source_file':str(src.relative_to(ROOT)),
      'source_license':'BSD-3-Clause; see source LICENSE','scale':scale,
      'source_bbox_mm':((points.max(0)-points.min(0))*1000).tolist(),
      'scaled_bbox_mm':((v.max(0)-v.min(0))*1000).tolist(),
      'vertices':n,'tetrahedra':count,'source_degenerate_tets':int(np.sum(vol6<=1e-18)),
      'source_tet_quality_min':float(q.min()),'source_tet_quality_p1':float(np.percentile(q,1)),
      'closed_surface':bool(surface.is_watertight),
      'limits':'this is a geometry-only audit of a hypothetical resized pillow; see separate Genesis checks. No measured parameters, real object matching or dataset replacement'}
(out/'audit.json').write_text(json.dumps(data,indent=2)+'\n')
fig=plt.figure(figsize=(6,5));ax=fig.add_subplot(projection='3d')
ax.add_collection3d(Poly3DCollection(v[boundary]*1000,facecolor='#9dc4eb',edgecolor='#476782',linewidth=.2,alpha=.85))
half=float(np.ptp(v,axis=0).max()*550)
ax.set_xlim(-half,half);ax.set_ylim(-half,half);ax.set_zlim(-half,half);ax.set_box_aspect((1,1,1))
ax.set_xlabel('x mm');ax.set_ylabel('y mm');ax.set_zlabel('z mm');ax.view_init(25,-60)
ax.set_title('Backup pillow: scaled source tetra surface')
fig.tight_layout();fig.savefig(out/'preview.png',dpi=150)
print(json.dumps(data,indent=2))
