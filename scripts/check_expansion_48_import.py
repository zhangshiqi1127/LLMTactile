"""Check a Genesis build; scene.build internally warms up and resets one step."""
import argparse
from pathlib import Path

import genesis as gs


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('file',type=Path)
    args=parser.parse_args()
    gs.init(backend=gs.cpu,precision='64',logging_level='warning')
    scene=gs.Scene(show_viewer=False)
    if args.file.suffix.lower()=='.usd':
        morph=gs.morphs.USD(file=str(args.file))
    else:
        morph=gs.morphs.Mesh(file=str(args.file),convexify=True)
    scene.add_entity(morph,material=gs.materials.Rigid())
    print('ADD_OK',flush=True)
    scene.build()
    print('BUILD_OK',flush=True)


if __name__=='__main__':
    main()
