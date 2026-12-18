#!/usr/bin/env python3
"""Smoke-test explicit stable Neo-Hookean FEM sphere without hand contact.

Ten sub-millisecond steps are only a build/finite-value check, not a stable
grasp or a validated jelly material.
"""
import genesis as gs
import numpy as np


def main():
    gs.init(backend=gs.cpu,precision='64',logging_level='warning')
    scene=gs.Scene(sim_options=gs.options.SimOptions(dt=.0002),
                   fem_options=gs.options.FEMOptions(use_implicit_solver=False),show_viewer=False)
    obj=scene.add_entity(gs.morphs.Sphere(radius=.02,pos=(0,0,.1)),
        material=gs.materials.FEM.Elastic(E=35000,nu=.35,rho=1027,model='stable_neohookean'))
    scene.build()
    for _ in range(10):scene.step()
    pos=obj.get_state().pos.cpu().numpy()
    if not np.isfinite(pos).all():raise RuntimeError('nonfinite FEM positions')
    print('EXPLICIT_SMOKE_OK: 10 x 0.2 ms, no hand contact; positions finite')


if __name__=='__main__':main()
