#!/usr/bin/env python3
"""Render stored FEM surface and worst sampled tetrahedron for inspection."""
import argparse
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

ap=argparse.ArgumentParser()
ap.add_argument('folder',type=Path)
ap.add_argument('--env',type=int,default=0)
a=ap.parse_args()
data=np.load(a.folder/'geometry_audit.npz')
meta=json.loads((a.folder/'geometry_audit.json').read_text())
v0=data['rest']; tet=data['tetrahedra']; worst=meta['best'][a.env]
v=data['best_vertices'][a.env]; fingers=data['best_fingers'][a.env]
allfaces=np.concatenate([tet[:,[0,1,2]],tet[:,[0,1,3]],tet[:,[0,2,3]],tet[:,[1,2,3]]])
faces,cnt=np.unique(np.sort(allfaces,axis=1),axis=0,return_counts=True)
faces=faces[cnt==1]
idx=worst['tet_index'];ids=tet[idx]
center=(v.min(0)+v.max(0))/2
extent=(v.max(0)-v.min(0))*1000
pos0=v0[ids].mean(0)
rel=(pos0-v0.min(0))/(v0.max(0)-v0.min(0))
finger_dist=np.linalg.norm(fingers-v[ids].mean(0),axis=1)*1000
fig=plt.figure(figsize=(13,5.5),layout='constrained')
ax=fig.add_subplot(121,projection='3d')
surf=(v[faces]-center)*1000
ax.add_collection3d(Poly3DCollection(surf,facecolor='#decfdc',edgecolor='none',alpha=.22))
pt=(v[ids].mean(0)-center)*1000
ax.scatter(*pt,color='red',s=65,depthshade=False,label='worst sampled tet')
for i,name in enumerate(['thumb','index','middle']):
 p=(fingers[i]-center)*1000
 ax.scatter(*p,s=28,label=name+' link origin')
half=max(extent)*.7
for setter in (ax.set_xlim,ax.set_ylim,ax.set_zlim):setter(-half,half)
ax.set_box_aspect((1,1,1));ax.set_xlabel('x mm');ax.set_ylabel('y mm');ax.set_zlabel('z mm')
ax.set_title(f"Worst tet at physics step {worst['physics_step']}; ratio {worst['ratio']:.3f}")
ax.view_init(20,-62);ax.legend(fontsize=7,loc='upper left')
ax2=fig.add_subplot(122,projection='3d')
ref=(v0[ids]-v0[ids].mean(0))*1000
cur=(v[ids]-v[ids].mean(0))*1000
for arr,color,label in [(ref,'#4477aa','Initial'),(cur,'#cc3344','At minimum')]:
 for i in range(4):
  for j in range(i+1,4):
   ax2.plot(*np.stack([arr[i],arr[j]]).T,color=color,lw=1.8,label=label if i==0 and j==1 else None)
rad=max(np.ptp(ref,axis=0).max(),np.ptp(cur,axis=0).max())*.65
for setter in (ax2.set_xlim,ax2.set_ylim,ax2.set_zlim):setter(-rad,rad)
ax2.set_box_aspect((1,1,1));ax2.set_xlabel('x mm');ax2.set_ylabel('y mm');ax2.set_zlabel('z mm')
ax2.set_title('Same tet centered; both shapes use the same scale');ax2.legend(fontsize=8)
dest=a.folder/f'worst_tet_env{a.env}.png';fig.savefig(dest,dpi=160)
result={'env':a.env,'tet_index':idx,'volume_ratio':worst['ratio'],'physics_step':worst['physics_step'],
        'reference_centroid_normalized_xyz':rel.tolist(),
        'distance_mm_to_finger_link_origins':dict(zip(['thumb','index','middle'],finger_dist.tolist())),
        'note':'finger link origins are not contact points; nearest origin is not proof of contact'}
points=v0[tet];differences=points[:,1:]-points[:,:1]
vol6=np.abs(np.einsum('ij,ij->i',np.cross(differences[:,0],differences[:,1]),differences[:,2]))
edge2=sum(np.sum((points[:,i]-points[:,j])**2,axis=1) for i in range(4) for j in range(i+1,4))
quality=12*(vol6/2)**(2/3)/edge2
face_set={tuple(x) for x in faces}
worst_faces=[tuple(sorted(ids[list(f)])) for f in ((0,1,2),(0,1,3),(0,2,3),(1,2,3))]
result.update(initial_tet_quality=float(quality[idx]),
              initial_quality_percentile=float(100*np.mean(quality<=quality[idx])),
              worst_tet_has_boundary_face=any(f in face_set for f in worst_faces))
(a.folder/f'worst_tet_env{a.env}.json').write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps(result))
