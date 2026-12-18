#!/usr/bin/env python3
"""Run the isolated inversion audit with boundary-refined jelly tets."""
import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/'scripts')]
import genesis as gs

orig=gs.morphs.Mesh.__init__
def init(self,*a,**kw):
    if 'dataset48:new_30_smooth32_' in str(kw.get('file','')):
        kw.update(nobisect=False,mindihedral=20)
    return orig(self,*a,**kw)
gs.morphs.Mesh.__init__=init
import verify_48_soft_inversion  # process-local diagnostic; forwards CLI
