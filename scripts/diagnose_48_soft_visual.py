#!/usr/bin/env python3
"""Capture isolated soft-grasp geometry and tetra quality, optionally release.

The release is diagnostic only: return arm to its pre-lift joint target, open
over the support and observe. This does not model irreversible food damage.
"""
import json
import os
import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT/'scripts')]
import genesis as gs
import verify_48_soft_contact_pilot  # process-local mesh adapter
from risk_mvp import soft_grasp

argv = sys.argv[1:]
out = Path(argv[argv.index('--out')+1])
if out.exists() and any(out.iterdir()):
    raise FileExistsError(out)
out.mkdir(parents=True, exist_ok=True)
release = os.environ.get('DATASET48_RELEASE', '0') == '1'
capture_images = os.environ.get('DATASET48_FRAMES', '0') == '1'
pose_test = os.environ.get('DATASET48_POSE_TEST', '0') == '1'
dihedral = int(os.environ.get('DATASET48_TET_DIHEDRAL', '20'))
min_sample_substeps = int(os.environ.get('DATASET48_VOLUME_STRIDE', '5'))
early_ratio = float(os.environ.get('DATASET48_EARLY_STOP_RATIO', '0'))

class ProbeComplete(BaseException):
    """All tested environments reached the requested near-collapse cutoff."""

mesh_init = gs.morphs.Mesh.__init__
def refined(self, *args, **kw):
    if 'dataset48:new_30_smooth32_' in str(kw.get('file','')):
        kw.update(nobisect=False, mindihedral=dihedral)
    return mesh_init(self,*args,**kw)
gs.morphs.Mesh.__init__ = refined

def vol6(v,t):
    p=v[t]; d=p[:,1:]-p[:,:1]
    return np.einsum('ij,ij->i',np.cross(d[:,0],d[:,1]),d[:,2])

orig_init, orig_step, orig_run = soft_grasp.SoftScene.__init__, soft_grasp.SoftScene.step, soft_grasp.run
state = {'scene': None, 'stage': 'grasp', 'physics_step': 0, 'ticks': 0,
         'capture_error': None, 'images': [], 'targets': [], 'frames': [], 'volume_rows': [], 'best': [],
         'direct_forces': [], 'force_stages': []}

def init(self,*args,**kwargs):
    orig_init(self,*args,**kwargs)
    state['scene'] = self
    refvol=vol6(self.rest,self.el)
    if np.any(np.abs(refvol)<1e-21):raise ValueError('degenerate initial tetrahedra')
    state['best']=[{'ratio':float('inf')} for _ in range(self.N)]
    original_scene_step=self.scene.step
    def physical_step(*a,**kw):
        result=original_scene_step(*a,**kw)
        h=self.scene.sim.coupler.rigid_fem_contact
        count=int(h.n_contact_pairs[None])
        if count and hasattr(self,'_visual_direct_impulse'):
            p=h.contact_pairs
            links=p.link_idx.to_numpy()[:count]
            envs=p.batch_idx.to_numpy()[:count] if self.batched else np.zeros(count,int)
            gamma=p.sap_info.gamma.to_numpy()[:count]
            for i,f in enumerate(soft_grasp.FINGERS):
                selected=links==self.links[f].idx
                np.add.at(self._visual_direct_impulse[:,i],envs[selected],gamma[selected,2])
        state['physics_step']+=1
        if state['physics_step'] % min_sample_substeps == 0:
            allv=self.verts()
            for e,v in enumerate(allv):
                ratio=vol6(v,self.el)/refvol
                idx=int(np.argmin(ratio)); value=float(ratio[idx])
                state['volume_rows'].append([state['physics_step'],e,value,int((ratio<0).sum()),int((ratio<.1).sum())])
                if value < state['best'][e]['ratio']:
                    state['best'][e]={'ratio':value,'physics_step':state['physics_step'], 'tet_index':idx,
                                      'vertices':v.copy(),
                                      'fingers':np.stack([self.link_pos(f)[e] for f in soft_grasp.FINGERS])}
            if early_ratio and all(b['ratio'] <= early_ratio for b in state['best']):
                state['early_stopped']=True
                raise ProbeComplete()
        return result
    self.scene.step=physical_step

def tick(self,target):
    self._visual_direct_impulse=np.zeros((self.N,3))
    result=orig_step(self,target)
    state['direct_forces'].append(self._visual_direct_impulse/(self.n_ctrl*self.a.dt))
    state['force_stages'].append(state['stage'])
    state['ticks']+=1
    state['targets'].append(np.asarray(target).copy())
    if state['ticks']%20==0:
        state['frames'].append({'tick':state['ticks'],'stage':state['stage'],
                                'vertices':self.verts()[0].copy(),
                                'fingers':np.stack([self.link_pos(f)[0] for f in soft_grasp.FINGERS])})
        if capture_images and state['capture_error'] is None:
            try:
                state['images'].append((state['ticks'],state['stage'],self.frame()))
            except Exception as exc:
                state['capture_error']=f'{type(exc).__name__}: {exc}'
                print('camera unavailable:',state['capture_error'],flush=True)
    return result

def run(a,E,offsets):
    if pose_test:
        if len(offsets)!=3:raise ValueError('pose test requires three force-sweep entries')
        center=np.asarray(a.offset)
        offsets=[center+np.array([dx,0,0]) for dx in (-.0075,0,.0075)]
    state['offsets_m']=[np.asarray(o).tolist() for o in offsets]
    result, info = orig_run(a,E,offsets)
    sc=state['scene']
    if release:
        if sc.N != 1 or len(state['targets']) < 36:
            raise ValueError('release needs one environment and a pre-lift target')
        state['stage']='lower'
        held=sc.target.copy(); arm_before_lift=state['targets'][35][:,:6].copy()
        for s in np.linspace(0,1,61)[1:]:
            target=held.copy(); target[:,:6]=held[:,:6]*(1-s)+arm_before_lift*s
            sc.step(target)
        state['stage']='open'
        held=sc.target.copy()
        for s in np.linspace(0,1,61)[1:]:
            target=held.copy();target[:,6:]=held[:,6:]*(1-s)+sc.open_h*s
            sc.step(target)
        state['stage']='released'
        for _ in range(60): sc.step(sc.target)
    return result,info

soft_grasp.SoftScene.__init__=init
soft_grasp.SoftScene.step=tick
soft_grasp.run=run
try:
    try:
        soft_grasp.main()
        summary=json.loads((out/'summary.json').read_text())
        errors=[r['error'] for r in summary['runs'] if 'error' in r]
        if errors:
            raise RuntimeError('simulation failed: '+'; '.join(errors))
    except ProbeComplete:
        print('Near-collapse cutoff reached in every environment; stopped intentionally.',flush=True)
finally:
    sc=state['scene']
    if sc is not None and state['frames'] and all('vertices' in b for b in state['best']):
        best=state['best']
        arrays={'rest':sc.rest,'tetrahedra':sc.el,'volume_rows':np.asarray(state['volume_rows']),
                'best_vertices':np.stack([b['vertices'] for b in best]),
                'best_fingers':np.stack([b['fingers'] for b in best]),
                'frame_vertices':np.stack([f['vertices'] for f in state['frames']]),
                'frame_fingers':np.stack([f['fingers'] for f in state['frames']]),
                'frame_ticks':np.array([f['tick'] for f in state['frames']]),
                'frame_stages':np.array([f['stage'] for f in state['frames']]),
                'direct_forces_N':np.stack(state['direct_forces']),
                'force_stages':np.array(state['force_stages'])}
        np.savez_compressed(out/'geometry_audit.npz',**arrays)
        meta={'release_requested':release,'pose_test':pose_test,'mindihedral':dihedral,
              'early_stop_cutoff':early_ratio or None,'early_stopped':state.get('early_stopped',False),
              'shape':sc.a.shape,'E_Pa':float(sc.a.E[0]),'mass_kg':sc.mass_kg,
              'mu':sc.a.mu,'hand_mu':sc.a.hand_mu,'offset_m':sc.a.offset,'force_sweep':sc.a.force_sweep,
              'offsets_m':state.get('offsets_m'),
              'close_speed':sc.a.close_speed,'press_gain':sc.a.press_gain,
              'sampling_every_n_physics_steps':min_sample_substeps,'camera_error':state['capture_error'],
              'reference':'initial pre-settle tetrahedra',
              'best':[{'env':e,**{k:v for k,v in b.items() if k not in ('vertices','fingers')}} for e,b in enumerate(best)],
              'limitations':'sampling may miss substep extremes; soft deformation is reversible elastic, not a physical damage measurement'}
        (out/'geometry_audit.json').write_text(json.dumps(meta,indent=2)+'\n')
        if state['images']:
            from PIL import Image,ImageDraw
            frames=[]
            for tick_no,stage,im in state['images']:
                frame=Image.fromarray(im); d=ImageDraw.Draw(frame)
                d.rectangle((0,0,280,24),fill='white');d.text((4,4),f'{stage}  tick={tick_no}',fill='black')
                frames.append(frame)
            frames[0].save(out/'grasp_release.gif',save_all=True,append_images=frames[1:],duration=333,loop=0)
