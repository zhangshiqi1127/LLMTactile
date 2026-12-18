"""Offline native pose renderer. Use the same transforms, camera calibration and assets as the experiment."""

from pathlib import Path
from xml.etree import ElementTree as ET

import numpy as np
import trimesh
from scipy.spatial.transform import Rotation

from .assets import digest
from .motion import LAYOUT, load_camera_views, transforms
from .records import ROOT

SIZE = (512, 384)
CROP = np.array([232, 174])

VERT = """
#version 330
layout(location=0) in vec3 pos;
layout(location=1) in vec3 normal;
layout(location=2) in vec2 uv;
layout(location=3) in vec3 albedo;
layout(location=4) in float bone;
uniform mat4 pose[52];
uniform mat4 optical;
uniform mat4 light;
out vec3 world;
out vec3 N;
out vec2 tc;
out vec3 color;
out vec3 shadow;
flat out int id;
void main(){
    id=int(bone);
    mat4 model=pose[id];
    vec4 p=model*vec4(pos,1.);
    N=mat3(model)*normal;
    world=p.xyz;
    tc=uv;
    color=albedo;
    vec4 q=optical*p;
    shadow=(light*p).xyz*.5+.5;
    gl_Position=vec4(q.xy,0.98*q.z-.06,q.z);
}"""

DEPTH = """
#version 330
layout(location=0) in vec3 pos;
layout(location=4) in float bone;
uniform mat4 pose[52];
uniform mat4 light;
void main(){gl_Position=light*pose[int(bone)]*vec4(pos,1.);}
"""

FRAG = """
#version 330
in vec3 world;
in vec3 N;
in vec2 tc;
in vec3 color;
in vec3 shadow;
flat in int id;
uniform vec3 eye;
uniform vec3 fruit;
uniform sampler2D skin;
uniform sampler2DShadow depths;
out vec4 rgb;
void main(){
    vec3 n=normalize(N), v=normalize(eye-world);
    if(dot(n,v)<0.) n=-n;
    vec3 l=normalize(vec3(-.43,.35,1.));
    float lambert=max(dot(n,l),0.);
    float vis=0.;
    if(all(greaterThan(shadow,vec3(0.))) && all(lessThan(shadow,vec3(1.)))){
        float bias=.00047+.0012*(1.-lambert);
        for(int i=-2;i<=2;i++)for(int j=-2;j<=2;j++)
            vis+=texture(depths,vec3(shadow.xy+vec2(i,j)*.0019,shadow.z-bias))*.04;
    }else vis=1.;
    vec3 mat=id==1?texture(skin,tc).rgb:color;
    if(id==0){
        vec2 grid=abs(fract(world.xy/.05+.5)-.5)/max(fwidth(world.xy/.05),vec2(.001));
        mat-=vec3(.056)*(1.-smoothstep(0.,1.15,min(grid.x,grid.y)));
        float d=length(world.xy-fruit.xy);
        float h=max(0.,fruit.z-.232);
        mat*=1.-.46*exp(-d*d/(.0012+h*.02)-h*22.);
        mat*=1.-.13*(1.-vis);
    }
    float sky=clamp(.5+.5*n.z,0.,1.);
    float rim=pow(1.-max(dot(n,v),0.),3.);
    float spec=pow(max(dot(n,normalize(l+v)),0.),id==1?35.:58.);
    vec3 c=mat*(vec3(.57,.61,.65)+.18*sky+vec3(.28,.26,.23)*lambert*vis);
    if(id!=0)c+=.09*rim+.13*vis*spec;
    c*=.85+.15*smoothstep(.196,.225,world.z);
    rgb=vec4(c,1.);
}"""


def camera(cam, center):
    v = load_camera_views()[0]["scene_" + cam]
    eye = np.array(v["position_m"])
    R = Rotation.from_quat(v["optical_quaternion_xyzw"]).as_matrix().T
    K = np.array(v["intrinsics"])
    K[:2, 2] -= center
    K[:2] *= 2 / CROP[:, None]
    view = np.eye(4)
    view[:3] = K @ np.c_[R, -R @ eye]
    return eye, view


def lighting(center):
    L = np.array([-0.43, 0.35, 1.0])
    L /= np.linalg.norm(L)
    x = np.cross([0, 0, 1], L)
    x /= np.linalg.norm(x)
    r = np.array([x, np.cross(L, x), -L]) / np.array([0.30, 0.30, 0.78])[:, None]
    a = np.eye(4)
    a[:3] = np.c_[r, -r @ center]
    return a


def body_pose(r):
    trace = r["native"]
    p = r["config"]
    xyz = np.c_[trace["xy_mm"], trace["z_mm"]] * 0.001 + [
        p[6],
        p[7],
        0.2 + p[15 if len(p) == 19 else 1],
    ]
    rot = Rotation.from_quat(np.roll(trace["rotation_wxyz"], -1, axis=1))
    return rot.as_matrix(), xyz


def hand_meshes(urdf):
    for link in urdf.findall("link"):
        name = link.get("name")
        if not name.startswith(
            ("wrist_", "right_hand", "camera_link", "Flange", "forearm")
        ):
            continue
        for vis in link.findall("visual"):
            shape = vis.find("geometry/mesh")
            if shape is None:
                continue
            m = trimesh.load(Path(shape.get("filename")), force="mesh")
            m.apply_scale(np.fromstring(shape.get("scale", "1 1 1"), sep=" "))
            origin = vis.find("origin")
            if origin is not None:
                T = np.eye(4)
                T[:3, :3] = Rotation.from_euler(
                    "xyz", np.fromstring(origin.get("rpy", "0 0 0"), sep=" ")
                ).as_matrix()
                T[:3, 3] = np.fromstring(origin.get("xyz", "0 0 0"), sep=" ")
                m.apply_transform(T)
            m = m.copy()
            if len(m.faces) > 6500:
                m = m.simplify_quadric_decimation(face_count=6500)
            # Preserve sharp feature edges around the molded shells.
            m = trimesh.graph.smooth_shade(m, angle=np.deg2rad(44))
            mat = vis.find("material")
            mat = mat.get("name", "") if mat is not None else ""
            rgb = [0.142, 0.176, 0.214] if "Black" in mat else [0.96, 0.97, 0.99]
            if "Grey" in mat:
                rgb = [0.67, 0.72, 0.75]
            if name == "wrist_2_link":
                rgb = [0.48, 0.72, 0.85]
            if name == "camera_link":
                rgb = [0.19, 0.23, 0.29]
            yield name, m, rgb


def matrices(a):
    return np.ascontiguousarray(a.swapaxes(-1, -2), np.float32).tobytes()


class Renderer:
    def __init__(self):
        import moderngl as gl

        self.ctx = g = gl.create_standalone_context(backend="egl")
        g.enable(gl.DEPTH_TEST)
        self.main = g.program(vertex_shader=VERT, fragment_shader=FRAG)
        self.depth = g.program(
            vertex_shader=DEPTH, fragment_shader="#version 330\nvoid main(){}"
        )
        self.target = g.simple_framebuffer(SIZE, components=4, samples=4)
        self.resolve = g.simple_framebuffer(SIZE, components=4)
        self.depth_tex = g.depth_texture((1024, 1024))
        self.depth_tex.repeat_x = self.depth_tex.repeat_y = False
        self.shadow = g.framebuffer(depth_attachment=self.depth_tex)
        self.main["skin"] = 0
        self.main["depths"] = 1
        urdf = ET.parse(LAYOUT.with_name("ur7e_xhand.urdf"))
        self.parents = {j.find("child").get("link"): j for j in urdf.findall("joint")}
        self.parts = list(hand_meshes(urdf))
        self.gpu = []

    def asset(self, meta):
        for buf in self.gpu:
            buf.release()
        g = self.ctx
        path = ROOT / meta["geometry"]["file"]
        if digest(path) != meta["geometry"]["sha256"]:
            raise ValueError("重建资产已变化")
        m = trimesh.load(
            path.with_name(meta["name"] + ".obj"), force="mesh", process=False
        )
        img = m.visual.material.image.convert("RGB")
        img.thumbnail((1024, 1024))
        self.skin = g.texture(img.size, 3, np.asarray(img)[::-1].copy().tobytes())
        self.skin.build_mipmaps()
        vertices = []
        indices = []
        off = 0
        table = trimesh.creation.box(extents=[4, 4, 0.04])
        table.apply_translation([0, 0, 0.18])
        parts = [
            ("ground", table, [0.77, 0.81, 0.83]),
            ("object", m, [1] * 3),
            *self.parts,
        ]
        if len(parts) > 52:
            raise ValueError("URDF visual link count exceeds shader capacity")
        for i, (_, mesh, color) in enumerate(parts):
            n = len(mesh.vertices)
            uv = mesh.visual.uv if i == 1 else np.zeros((n, 2))
            vertices.append(
                np.c_[
                    mesh.vertices, mesh.vertex_normals, uv, np.tile([*color, i], (n, 1))
                ]
            )
            indices.append(mesh.faces + off)
            off += n
        vb = g.buffer(np.concatenate(vertices).astype("f4").tobytes())
        ib = g.buffer(np.concatenate(indices).astype("u4").tobytes())
        self.full = g.vertex_array(
            self.main,
            [(vb, "3f 3f 2f 3f 1f", "pos", "normal", "uv", "albedo", "bone")],
            ib,
        )
        self.cast = g.vertex_array(self.depth, [(vb, "3f 32x 1f", "pos", "bone")], ib)
        self.gpu = [self.skin, vb, ib, self.full, self.cast]

    def hand(self, q):
        pose = np.tile(np.eye(4), (len(q), 52, 1, 1))
        for i, (name, *_) in enumerate(self.parts, start=2):
            rot, pos = transforms(q, name, self.parents)
            pose[:, i, :3, :3] = rot
            pose[:, i, :3, 3] = pos
        return pose

    def frame(self, poses, cam):
        eye, view = cam
        data = matrices(poses)
        p = poses[1, :3, 3]
        sun = matrices(lighting(p))
        self.shadow.use()
        self.shadow.clear(depth=1.0)
        self.depth["light"].write(sun)
        self.depth["pose"].write(data)
        self.cast.render()
        self.target.use()
        self.target.clear(0.8, 0.84, 0.88, depth=1.0)
        self.depth_tex.use(1)
        self.skin.use(0)
        self.main["optical"].write(matrices(view))
        self.main["light"].write(sun)
        self.main["pose"].write(data)
        self.main["eye"].value = tuple(eye)
        self.main["fruit"].value = tuple(p)
        self.full.render()
        self.ctx.copy_framebuffer(self.resolve, self.target)
        return np.frombuffer(self.resolve.read(components=3), np.uint8).reshape(
            SIZE[1], SIZE[0], 3
        )
