#!/usr/bin/env python3
"""Build/step a small implicit FEM sphere with Genesis stable Neo-Hookean.

Diagnostic only; no project config or original assets are modified. A nonzero
exit is a failed simulator compatibility probe, not evidence about real jelly.
"""
import genesis as gs


def main():
    gs.init(backend=gs.cpu,precision='64',logging_level='warning')
    scene=gs.Scene(fem_options=gs.options.FEMOptions(use_implicit_solver=True),show_viewer=False)
    scene.add_entity(gs.morphs.Sphere(radius=.02,pos=(0,0,.1)),
        material=gs.materials.FEM.Elastic(E=35000,nu=.35,rho=1027,model='stable_neohookean'))
    scene.build()
    scene.step()
    print('PROBE_OK')


if __name__=='__main__':main()
