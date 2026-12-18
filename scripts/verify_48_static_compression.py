#!/usr/bin/env python3
"""Small-strain tetrahedral press check on existing FEM candidate meshes.

Bottom vertices fixed; upper central patch moves down 1 mm, lateral slip free.
This is a prescribed-displacement diagnostic, not a simulated XHand grasp or
a physical measurement. Per-object mesh and contact areas differ.
"""
import json
from pathlib import Path
import numpy as np
from scipy.sparse import coo_matrix,diags
from scipy.sparse.linalg import cg

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'outputs/risk_mvp/dataset48_parameter_pilot_v1'
MESH=ROOT/'risk_mvp/assets/expansion_48/preflight_v1/meshes'
SPECS={'new_27':(42.5,85.),'bread_kaiser':(100.,),'new_31':(27.,),'new_25':(39.,)}

def stiffness(v,t,nu=.35):
    # E=1000 Pa (1 kPa); results for all tested E scale from this matrix.
    tet=v[t]; Dm=np.concatenate([np.ones((len(t),4,1)),tet],axis=2)
    det=np.linalg.det(Dm);volume=np.abs(det)/6
    if np.min(volume)<=1e-18:raise ValueError('degenerate tetrahedra')
    grads=np.linalg.inv(Dm)[:,1:,:] # element, xyz, node
    B=np.zeros((len(t),6,12))
    for j in range(4):
        x,y,z=grads[:,0,j],grads[:,1,j],grads[:,2,j]
        B[:,0,3*j]=x;B[:,1,3*j+1]=y;B[:,2,3*j+2]=z
        B[:,3,3*j]=y;B[:,3,3*j+1]=x
        B[:,4,3*j+1]=z;B[:,4,3*j+2]=y
        B[:,5,3*j]=z;B[:,5,3*j+2]=x
    E=1000.;mu=E/(2*(1+nu));lam=E*nu/((1+nu)*(1-2*nu))
    D=np.zeros((6,6));D[:3,:3]=lam;np.fill_diagonal(D[:3,:3],lam+2*mu);D[3:,3:]=np.eye(3)*mu
    # Batch to keep peak memory bounded.
    matrices=[]
    for k in range(0,len(t),3000):
        bs=B[k:k+3000];vs=volume[k:k+3000]
        matrices.append(np.einsum('eai,ab,ebj,e->eij',bs,D,bs,vs,optimize=True))
    ke=np.concatenate(matrices)
    dofs=(t[:,:,None]*3+np.arange(3)[None,None,:]).reshape(-1,12)
    ii=np.broadcast_to(dofs[:,:,None],ke.shape).ravel()
    jj=np.broadcast_to(dofs[:,None,:],ke.shape).ravel()
    return coo_matrix((ke.ravel(),(ii,jj)),shape=(3*len(v),3*len(v))).tocsr()

def run(ident,values):
    data=np.load(MESH/ident/'fem_candidate_tets.npz');v=data['vertices_m'];t=data['tetrahedra']
    lo,hi=v.min(0),v.max(0);height=hi[2]-lo[2]
    bottom=np.flatnonzero(v[:,2] <= lo[2]+min(.002,.06*height))
    topz=np.max(v[:,2]); peak=v[np.argmax(v[:,2]),:2]
    top=np.flatnonzero((v[:,2]>=topz-min(.003,.1*height)) & (np.linalg.norm(v[:,:2]-peak,axis=1)<=.015))
    if len(bottom)<3 or len(top)<3:raise ValueError(f'insufficient boundary vertices: {ident} {len(bottom)} {len(top)}')
    K=stiffness(v,t)
    base=(bottom[:,None]*3+np.arange(3)).ravel();press=top*3+2
    fixed=np.unique(np.r_[base,press]); free=np.setdiff1d(np.arange(3*len(v)),fixed)
    u=np.zeros(3*len(v));u[press]=-.001
    A=K[free][:,free];rhs=-(K[free][:,fixed]@u[fixed])
    diagonal=A.diagonal()
    if np.any(diagonal<=0):raise ValueError('nonpositive stiffness diagonal')
    sol,info=cg(A,rhs,rtol=1e-8,atol=0,maxiter=5000,M=diags(1/diagonal))
    if info!=0:raise RuntimeError(f'CG did not converge: {ident}, code {info}')
    u[free]=sol; residual=float(np.linalg.norm(A@sol-rhs)/(np.linalg.norm(rhs)+1e-30))
    reaction=(K@u)[press]; base_force=float(-reaction.sum())
    if not np.isfinite(base_force) or base_force<=0:raise ValueError('invalid reaction force')
    return dict(id=ident,mesh_path=str((MESH/ident/'fem_candidate_tets.npz').relative_to(ROOT)),
       n_vertices=len(v),n_tetrahedra=len(t),bottom_nodes=len(bottom),press_nodes=len(top),
       patch_radius_mm=15.,press_displacement_mm=1.,poisson_ratio=.35,relative_residual=residual,
       force_N_by_E_kPa={str(E):base_force*E for E in values},
       note='linear elastic, small strain, fixed base, prescribed displacement; no contact/friction, not an XHand measurement')

def main():
    OUT.mkdir(parents=True,exist_ok=True)
    results=[]
    for ident,values in SPECS.items():
        try:r=run(ident,values);r['status']='pass'
        except Exception as e:r=dict(id=ident,status='fail',error=f'{type(e).__name__}: {e}')
        results.append(r);print(json.dumps(r,ensure_ascii=False),flush=True)
        (OUT/'static_compression.json').write_text(json.dumps(results,ensure_ascii=False,indent=2)+'\n')
    if not all(r['status']=='pass' for r in results):raise SystemExit(1)

if __name__=='__main__':main()
