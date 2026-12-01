"""The drawing half of the Isaac Sim demos: a small path-traced studio, and four scenes.

`liquid_solve.py` returns the state of every frame and this file draws it with Kit's path
tracer. **Nothing here moves the water.** The surface is
`openreynolds.live.surface_mesh` over the solved particles or the solved fill fraction, the
droplets are particles that left the body, and the submarine's ribbons are streamlines of
the solved velocity.

Everything drawn is either a shape the solver has, to within half a particle, or is listed
in the scene's own docstring as scenery.
"""

from __future__ import annotations

import io
import math
import subprocess
import time
from pathlib import Path
from typing import Any

import numpy as np

import liquid_solve as ls

MDL = """mdl 1.6;
import ::df::*;

export material Water(uniform float ior = 1.333, uniform color absorption = color(0.0))
= material(
    surface: material_surface(scattering: df::specular_bsdf(
        tint: color(1.0), mode: df::scatter_reflect_transmit)),
    ior: color(ior),
    volume: material_volume(absorption_coefficient: absorption));
"""
"""Water and glass are the same four lines: a smooth dielectric and Beer-Lambert. Written
out instead of `OmniGlass` because its `depth` is not an absorption coefficient."""

WATER_ABSORPTION = (9.0, 2.1, 0.8)      # 1/m. Real water over 60 mm has no colour at all.
GLASS_ABSORPTION = (3.0, 0.6, 1.4)


# -- meshes -----------------------------------------------------------------------------


def lathe(profile, sides: int = 160, start: float = 0.0, sweep: float = 2.0 * math.pi):
    """A profile of `(r, z)` points turned about z. Returns verts, quads, normals."""
    p = np.asarray(profile, dtype=float)
    tangent = np.gradient(p, axis=0)
    n2 = np.stack([tangent[:, 1], -tangent[:, 0]], axis=1)
    n2 /= np.maximum(np.linalg.norm(n2, axis=1, keepdims=True), 1e-12)
    full = abs(sweep - 2.0 * math.pi) < 1e-9
    ang = start + sweep * np.arange(sides + (0 if full else 1)) / sides
    c, s = np.cos(ang)[:, None], np.sin(ang)[:, None]
    tall = (len(ang), len(p))
    verts = np.stack([c * p[:, 0], s * p[:, 0], np.broadcast_to(p[:, 1], tall)], axis=-1)
    norms = np.stack([c * n2[:, 0], s * n2[:, 0], np.broadcast_to(n2[:, 1], tall)], axis=-1)
    m, k = tall
    i = np.arange(m if full else m - 1)[:, None]
    j = np.arange(k - 1)[None, :]
    nxt = (i + 1) % m
    quads = np.stack(np.broadcast_arrays(
        i * k + j, nxt * k + j, nxt * k + j + 1, i * k + j + 1), axis=-1).reshape(-1, 4)
    return verts.reshape(-1, 3), quads, norms.reshape(-1, 3)


def arc(cx, cz, r, a0, a1, n=10):
    """Points on a fillet, in degrees, for a lathe profile."""
    t = np.radians(np.linspace(a0, a1, n))
    return [(cx + r * math.cos(v), cz + r * math.sin(v)) for v in t]


def grid_faces(m: int, k: int, flip: bool = False):
    """The quads of an `m` by `k` grid of vertices."""
    i, j = np.meshgrid(np.arange(m - 1), np.arange(k - 1), indexing="ij")
    f = np.stack([i * k + j, (i + 1) * k + j, (i + 1) * k + j + 1, i * k + j + 1], -1)
    f = f.reshape(-1, 4)
    return f[:, ::-1] if flip else f


def join(parts):
    """Several meshes as one."""
    verts, faces, norms, base = [], [], [], 0
    for v, f, n in parts:
        verts.append(v)
        faces.append(np.asarray(f) + base)
        norms.append(n)
        base += len(v)
    return np.concatenate(verts), np.concatenate(faces), np.concatenate(norms)


def rounded_box(half, r, n: int = 8):
    """A box with its edges rounded to `r`: each face a grid, pushed out from a smaller box."""
    half = np.asarray(half, dtype=float)
    r = min(r, float(half.min()) * 0.999)
    core = half - r
    # On a cube's face the rounding runs to 45 degrees, where the next face takes over.
    off = r * np.tan(np.linspace(-math.pi / 4, 0.0, n + 1))
    edge = [np.concatenate([-core[a] + off, core[a] - off[::-1]]) for a in range(3)]
    parts = []
    for axis in range(3):
        u, v = (axis + 1) % 3, (axis + 2) % 3
        gu, gv = np.meshgrid(edge[u], edge[v], indexing="ij")
        for sign in (-1.0, 1.0):
            p = np.zeros(gu.shape + (3,))
            p[..., axis], p[..., u], p[..., v] = sign * half[axis], gu, gv
            q = np.clip(p, -core, core)
            d = p - q
            d /= np.linalg.norm(d, axis=-1, keepdims=True)
            parts.append(((q + r * d).reshape(-1, 3), grid_faces(*gu.shape, flip=sign < 0),
                          d.reshape(-1, 3)))
    return join(parts)


def place(mesh, at=(0.0, 0.0, 0.0), euler=(0.0, 0.0, 0.0)):
    """Rotate by xyz Euler degrees, then translate."""
    verts, faces, norms = mesh
    r = np.eye(3)
    for axis, deg in enumerate(euler):
        c, s = math.cos(math.radians(deg)), math.sin(math.radians(deg))
        m = np.eye(3)
        a, b = (axis + 1) % 3, (axis + 2) % 3
        m[a, a], m[a, b], m[b, a], m[b, b] = c, -s, s, c
        r = m @ r
    return verts @ r.T + np.asarray(at), faces, norms @ r.T


def tube(path, radius, sides: int = 10):
    """A round tube along a polyline; `radius` is one number or one per point."""
    p = np.asarray(path, dtype=float)
    r = np.broadcast_to(np.asarray(radius, dtype=float), (len(p),))
    t = np.gradient(p, axis=0)
    t /= np.maximum(np.linalg.norm(t, axis=1, keepdims=True), 1e-12)
    side = np.zeros_like(p)
    ref = np.array([0.0, 0.0, 1.0]) if abs(t[0, 2]) < 0.9 else np.array([0.0, 1.0, 0.0])
    v = np.cross(t[0], ref)
    for n in range(len(p)):            # parallel transport, so the tube does not twist
        v = v - t[n] * v.dot(t[n])
        v /= max(np.linalg.norm(v), 1e-12)
        side[n] = v
    up = np.cross(t, side)
    a = 2.0 * math.pi * np.arange(sides) / sides
    n = side[:, None] * np.cos(a)[None, :, None] + up[:, None] * np.sin(a)[None, :, None]
    verts = (p[:, None] + n * r[:, None, None]).reshape(-1, 3)
    i = np.arange(len(p) - 1)[:, None]
    j = np.arange(sides)[None, :]
    k = (j + 1) % sides
    quads = np.stack(np.broadcast_arrays(
        i * sides + j, i * sides + k, (i + 1) * sides + k, (i + 1) * sides + j), -1)
    return verts, quads.reshape(-1, 4), n.reshape(-1, 3)


# -- the studio -------------------------------------------------------------------------


SUBFRAMES = 1


class Studio:
    """A stage, a path tracer, and the few prims every scene is made of."""

    def __init__(self, sim_app: Any, width: int, height: int, spp: int):
        import carb
        import omni.replicator.core as rep
        import omni.usd
        from pxr import UsdGeom

        self.app, self.rep = sim_app, rep
        self.size = (width, height)
        omni.usd.get_context().new_stage()
        sim_app.update()
        self.stage = omni.usd.get_context().get_stage()
        UsdGeom.SetStageMetersPerUnit(self.stage, 1.0)
        UsdGeom.SetStageUpAxis(self.stage, UsdGeom.Tokens.z)
        UsdGeom.Xform.Define(self.stage, "/World")
        self.mdl = Path("/tmp/liquid.mdl")
        self.mdl.write_text(MDL)
        self.meshes: dict[str, Any] = {}
        self.settings = carb.settings.get_settings()
        # The default viewport path traces its own copy of every frame otherwise.
        from omni.kit.viewport.utility import get_active_viewport

        viewport = get_active_viewport()
        if viewport is not None:
            viewport.updates_enabled = False
        for key, value in {
            "/rtx/rendermode": "PathTracing",
            "/rtx/pathtracing/spp": spp,
            "/rtx/pathtracing/totalSpp": spp,
            "/rtx/pathtracing/clampSpp": spp,
            "/rtx/pathtracing/maxBounces": 18,
            "/rtx/pathtracing/maxSpecularAndTransmissionBounces": 18,
            "/rtx/pathtracing/maxVolumeBounces": 4,
            "/rtx/pathtracing/optixDenoiser/enabled": False,   # see `Denoiser`
            "/rtx/post/histogram/enabled": False,
            "/rtx/post/motionblur/enabled": False,
        }.items():
            self.settings.set(key, value)

    # materials

    def _bind(self, prim, material):
        from pxr import UsdShade

        UsdShade.MaterialBindingAPI.Apply(prim.GetPrim()).Bind(material)

    def dielectric(self, name, ior, absorption):
        from pxr import Gf, Sdf, UsdShade

        path = f"/World/looks/{name}"
        # Material first, Shader second: the other order leaves the binding inert.
        material = UsdShade.Material.Define(self.stage, path)
        shader = UsdShade.Shader.Define(self.stage, path + "/shader")
        shader.CreateImplementationSourceAttr(UsdShade.Tokens.sourceAsset)
        shader.SetSourceAsset(Sdf.AssetPath(str(self.mdl)), "mdl")
        shader.SetSourceAssetSubIdentifier("Water", "mdl")
        shader.CreateInput("ior", Sdf.ValueTypeNames.Float).Set(float(ior))
        shader.CreateInput("absorption", Sdf.ValueTypeNames.Color3f).Set(
            Gf.Vec3f(*[float(v) for v in absorption]))
        out = shader.CreateOutput("out", Sdf.ValueTypeNames.Token)
        for make in (material.CreateSurfaceOutput, material.CreateVolumeOutput,
                     material.CreateDisplacementOutput):
            make("mdl").ConnectToSource(out)
        return material

    def paint(self, name, colour, roughness=0.5, metallic=0.0, clearcoat=0.0, emissive=None,
              vertex=False):
        """`vertex` reads the mesh's `displayColor` instead of one colour."""
        from pxr import Gf, Sdf, UsdShade

        path = f"/World/looks/{name}"
        material = UsdShade.Material.Define(self.stage, path)
        shader = UsdShade.Shader.Define(self.stage, path + "/shader")
        shader.CreateIdAttr("UsdPreviewSurface")
        f, c3 = Sdf.ValueTypeNames.Float, Sdf.ValueTypeNames.Color3f
        colour_in = shader.CreateInput("diffuseColor", c3)
        colour_in.Set(Gf.Vec3f(*colour))
        if vertex:
            reader = UsdShade.Shader.Define(self.stage, path + "/reader")
            reader.CreateIdAttr("UsdPrimvarReader_float3")
            reader.CreateInput("varname", Sdf.ValueTypeNames.String).Set("displayColor")
            got = reader.CreateOutput("result", Sdf.ValueTypeNames.Float3)
            colour_in.ConnectToSource(got)
            if emissive is not None:
                shader.CreateInput("emissiveColor", c3).ConnectToSource(got)
        elif emissive is not None:
            shader.CreateInput("emissiveColor", c3).Set(Gf.Vec3f(*emissive))
        for key, value in (("roughness", roughness), ("metallic", metallic),
                           ("clearcoat", clearcoat), ("clearcoatRoughness", 0.05)):
            shader.CreateInput(key, f).Set(float(value))
        material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
        return material

    # prims

    def mesh(self, path, data, material, colours=None):
        """Create the mesh, or replace its geometry."""
        from pxr import Gf, UsdGeom, Vt

        verts, faces, norms = data
        prim = self.meshes.get(path)
        if prim is None:
            prim = UsdGeom.Mesh.Define(self.stage, path)
            prim.CreateSubdivisionSchemeAttr().Set(UsdGeom.Tokens.none)
            prim.SetNormalsInterpolation(UsdGeom.Tokens.vertex)
            self._bind(prim, material)
            self.meshes[path] = prim
        faces = np.asarray(faces, dtype=np.int32)
        prim.CreateFaceVertexCountsAttr().Set(Vt.IntArray.FromNumpy(
            np.full(len(faces), faces.shape[1], dtype=np.int32)))
        prim.CreateFaceVertexIndicesAttr().Set(Vt.IntArray.FromNumpy(
            np.ascontiguousarray(faces).reshape(-1)))
        prim.CreatePointsAttr().Set(Vt.Vec3fArray.FromNumpy(
            np.ascontiguousarray(verts, dtype=np.float32)))
        prim.CreateNormalsAttr().Set(Vt.Vec3fArray.FromNumpy(
            np.ascontiguousarray(norms, dtype=np.float32)))
        if len(verts):
            lo, hi = np.min(verts, axis=0), np.max(verts, axis=0)
            prim.CreateExtentAttr().Set(Vt.Vec3fArray(
                [Gf.Vec3f(*map(float, lo)), Gf.Vec3f(*map(float, hi))]))
        if colours is not None:
            attr = prim.CreateDisplayColorPrimvar(UsdGeom.Tokens.vertex)
            attr.Set(Vt.Vec3fArray.FromNumpy(np.ascontiguousarray(colours, np.float32)))
        return prim

    def group(self, path):
        """The op that moves everything under `path`."""
        from pxr import UsdGeom

        return UsdGeom.Xformable(
            UsdGeom.Xform.Define(self.stage, path).GetPrim()).AddTransformOp()

    def drops(self, path, points, radius, material):
        """The old look: one sphere per particle."""
        from pxr import UsdGeom, Vt

        prim = self.meshes.get(path)
        if prim is None:
            prim = UsdGeom.PointInstancer.Define(self.stage, path)
            ball = UsdGeom.Sphere.Define(self.stage, path + "/drop")
            ball.CreateRadiusAttr(float(radius))
            self._bind(ball, material)
            prim.CreatePrototypesRel().SetTargets([ball.GetPath()])
            self.meshes[path] = prim
        prim.CreatePositionsAttr().Set(Vt.Vec3fArray.FromNumpy(
            np.ascontiguousarray(points, np.float32)))
        prim.CreateProtoIndicesAttr().Set(Vt.IntArray.FromNumpy(
            np.zeros(len(points), dtype=np.int32)))

    def softbox(self, name, at, to, size, intensity, colour=(1.0, 1.0, 1.0)):
        from pxr import Gf, UsdGeom, UsdLux

        light = UsdLux.RectLight.Define(self.stage, f"/World/lights/{name}")
        light.CreateWidthAttr(float(size[0]))
        light.CreateHeightAttr(float(size[1]))
        light.CreateIntensityAttr(float(intensity))
        light.CreateColorAttr(Gf.Vec3f(*colour))
        look = Gf.Matrix4d().SetLookAt(Gf.Vec3d(*at), Gf.Vec3d(*to), Gf.Vec3d(0, 0.02, 1))
        UsdGeom.Xformable(light.GetPrim()).AddTransformOp().Set(look.GetInverse())

    def dome(self, intensity, colour):
        from pxr import Gf, UsdLux

        light = UsdLux.DomeLight.Define(self.stage, "/World/lights/dome")
        light.CreateIntensityAttr(float(intensity))
        light.CreateColorAttr(Gf.Vec3f(*colour))

    def cyclorama(self, material, centre, depth=1.6, width=6.0, radius=1.6, rise=3.0,
                  front=3.0):
        """A floor that curves up into a backdrop, so there is no horizon line."""
        y0 = centre[1] + depth
        low = centre[2]
        prof = [(y, low) for y in np.linspace(centre[1] - front, y0, 40)]
        prof += [(y0 + radius * math.sin(a), low + radius * (1 - math.cos(a)))
                 for a in np.linspace(0, math.pi / 2, 40)[1:]]
        prof += [(y0 + radius, low + radius + v) for v in np.linspace(0, rise, 6)[1:]]
        p = np.asarray(prof)
        t = np.gradient(p, axis=0)
        n = np.stack([-t[:, 1], t[:, 0]], 1)
        n /= np.linalg.norm(n, axis=1, keepdims=True)
        xs = np.array([centre[0] - width, centre[0] + width])
        verts = np.stack([np.repeat(xs, len(p)), np.tile(p[:, 0], 2), np.tile(p[:, 1], 2)], 1)
        norms = np.stack([np.zeros(2 * len(p)), np.tile(n[:, 0], 2), np.tile(n[:, 1], 2)], 1)
        self.mesh("/World/cyc", (verts, grid_faces(2, len(p)), norms), material)

    def camera(self, at, to, focal, f_stop=0.0):
        from pxr import Gf, UsdGeom

        rep = self.rep
        cam = UsdGeom.Camera.Define(self.stage, "/World/camera")
        # The default near plane is a metre, which is behind every one of these scenes.
        cam.CreateClippingRangeAttr(Gf.Vec2f(0.01, 100.0))
        cam.CreateFocalLengthAttr(float(focal))
        cam.CreateHorizontalApertureAttr(20.955)
        cam.CreateVerticalApertureAttr(20.955 * self.size[1] / self.size[0])
        cam.CreateFStopAttr(float(f_stop))
        self.focus = cam.CreateFocusDistanceAttr()
        self.eye = UsdGeom.Xformable(cam.GetPrim()).AddTransformOp()
        self.aim(at, to)
        product = rep.create.render_product(str(cam.GetPath()), self.size)
        self.wants = {name: rep.AnnotatorRegistry.get_annotator(name)
                      for name in ("HdrColor", "DiffuseAlbedo", "SmoothNormal")}
        for annotator in self.wants.values():
            annotator.attach([product])
        self.denoise = Denoiser(*self.size)
        for _ in range(8):
            self.app.update()

    def aim(self, at, to):
        from pxr import Gf

        look = Gf.Matrix4d().SetLookAt(Gf.Vec3d(*map(float, at)), Gf.Vec3d(*map(float, to)),
                                       Gf.Vec3d(0, 0, 1))
        self.eye.Set(look.GetInverse())
        self.focus.Set(float(np.linalg.norm(np.subtract(at, to))))

    def grab(self) -> np.ndarray:
        """The linear image, as `(h, w, 3)` float32."""
        for _ in range(6):
            self.rep.orchestrator.step(rt_subframes=SUBFRAMES, pause_timeline=False)
            self.rep.orchestrator.wait_until_complete()
            got = {}
            for name, annotator in self.wants.items():
                data = annotator.get_data()
                data = np.asarray(data["data"] if isinstance(data, dict) else data)
                got[name] = data[..., :3].astype(np.float32) if data.ndim == 3 else None
            image = got["HdrColor"]
            if image is not None and float(image.std()) > 1e-4:
                self.last = got
                return self.denoise(image, got["DiffuseAlbedo"], got["SmoothNormal"])
        raise RuntimeError("the renderer returned an empty or flat frame six times")


# -- the darkroom -----------------------------------------------------------------------


class Denoiser:
    """Intel Open Image Denoise over ctypes: one filter, and buffers on the GPU."""

    def __init__(self, width: int, height: int, root: str = "/opt/oidn/lib"):
        import ctypes as c

        self.c = c
        lib = self.lib = c.CDLL(f"{root}/libOpenImageDenoise.so.2")
        p, z = c.c_void_p, c.c_size_t
        for name, result, args in (
                ("oidnNewDevice", p, [c.c_int]), ("oidnCommitDevice", None, [p]),
                ("oidnNewBuffer", p, [p, z]), ("oidnNewFilter", p, [p, c.c_char_p]),
                ("oidnWriteBuffer", None, [p, z, z, p]), ("oidnReadBuffer", None, [p, z, z, p]),
                ("oidnSetFilterImage", None, [p, c.c_char_p, p, c.c_int, z, z, z, z, z]),
                ("oidnSetFilterBool", None, [p, c.c_char_p, c.c_bool]),
                ("oidnCommitFilter", None, [p]), ("oidnExecuteFilter", None, [p]),
                ("oidnGetDeviceError", c.c_int, [p, c.POINTER(c.c_char_p)])):
            getattr(lib, name).restype, getattr(lib, name).argtypes = result, args
        self.size = (width, height)
        self.device = lib.oidnNewDevice(0)
        lib.oidnCommitDevice(self.device)
        self.bytes = width * height * 12
        self.buffers = {n: lib.oidnNewBuffer(self.device, self.bytes)
                        for n in ("color", "albedo", "normal", "output")}
        self.filters: dict = {}

    def __call__(self, colour, albedo, normal):
        lib, c = self.lib, self.c
        given = {"color": colour}
        if albedo is not None and normal is not None:
            given |= {"albedo": np.clip(albedo, 0.0, 1.0), "normal": np.clip(normal, -1.0, 1.0)}
        key = len(given)
        if key not in self.filters:
            f = self.filters[key] = lib.oidnNewFilter(self.device, b"RT")
            for name in (*given, "output"):
                lib.oidnSetFilterImage(f, name.encode(), self.buffers[name], 3,
                                       *self.size, 0, 0, 0)
            lib.oidnSetFilterBool(f, b"hdr", True)
            lib.oidnCommitFilter(f)
        for name, image in given.items():
            image = np.ascontiguousarray(image, dtype=np.float32)
            lib.oidnWriteBuffer(self.buffers[name], 0, self.bytes, image.ctypes.data)
        lib.oidnExecuteFilter(self.filters[key])
        out = np.empty((self.size[1], self.size[0], 3), np.float32)
        lib.oidnReadBuffer(self.buffers["output"], 0, self.bytes, out.ctypes.data)
        message = c.c_char_p()
        if lib.oidnGetDeviceError(self.device, c.byref(message)):
            raise RuntimeError(f"open image denoise: {message.value}")
        return out


def develop(linear: np.ndarray, exposure: float) -> np.ndarray:
    """Linear to 8-bit sRGB: ACES' fitted curve (Narkowicz), and a little saturation."""
    x = np.maximum(np.nan_to_num(linear), 0.0) * exposure
    grey = x @ np.array([0.2126, 0.7152, 0.0722], np.float32)
    x = np.maximum(grey[..., None] + 1.15 * (x - grey[..., None]), 0.0)
    y = np.clip(x * (2.51 * x + 0.03) / (x * (2.43 * x + 0.59) + 0.14), 0.0, 1.0)
    y = np.where(y <= 0.0031308, 12.92 * y, 1.055 * y ** (1 / 2.4) - 0.055)
    # A weak vignette: the corners two thirds of a stop down.
    h, w = y.shape[:2]
    v, u = np.mgrid[0:h, 0:w].astype(np.float32)
    far = ((u / w - 0.5) ** 2 + (v / h - 0.5) ** 2) / 0.5
    y = y * (1.0 - VIGNETTE * far[..., None] ** 1.5)
    return (y * 255.0 + 0.5).astype(np.uint8)


VIGNETTE = 0.22


def encode(frames, path, fps: int = ls.FPS, crf: int = 14):
    """8-bit RGB frames to H.264."""
    import imageio_ffmpeg

    h, w = frames[0].shape[:2]
    pipe = subprocess.Popen(
        [imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error", "-f", "rawvideo",
         "-pix_fmt", "rgb24", "-s", f"{w}x{h}", "-r", str(fps), "-i", "-", "-c:v", "libx264",
         "-crf", str(crf), "-preset", "slow", "-pix_fmt", "yuv420p", "-movflags",
         "+faststart", str(path)], stdin=subprocess.PIPE)
    for f in frames:
        pipe.stdin.write(np.ascontiguousarray(f).tobytes())
    pipe.stdin.close()
    if pipe.wait():
        raise RuntimeError("ffmpeg failed")
    return Path(path).read_bytes()


def shrink(video, path) -> bytes:
    """The gallery's GIF: ten frames a second, 560 wide, one palette."""
    import imageio_ffmpeg

    subprocess.run(
        [imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error", "-i", str(video), "-vf",
         "fps=10,scale=560:-1:flags=lanczos,split[a][b];[a]palettegen=max_colors=128:"
         "stats_mode=diff[p];[b][p]paletteuse=dither=bayer:bayer_scale=4", str(path)], check=True)
    return Path(path).read_bytes()


def png(frame) -> bytes:
    from PIL import Image

    held = io.BytesIO()
    Image.fromarray(frame, "RGB").save(held, format="PNG")
    return held.getvalue()


FONT = "/usr/share/fonts/opentype/inter/Inter-%s.otf"


def caption(frame, title, line, legend=None):
    """Two lines, bottom left, on the frame itself: what is commanded and what came back.

    `legend` is `(colours, name, low, high)`, drawn bottom right."""
    from PIL import Image, ImageDraw, ImageFont

    h = frame.shape[0]
    image = Image.fromarray(frame, "RGB").convert("RGBA")
    veil = Image.new("RGBA", image.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(veil)
    big, small = (ImageFont.truetype(FONT % w, int(h * k))
                  for w, k in (("SemiBold", 0.029), ("Regular", 0.022)))
    x, y = int(h * 0.045), int(h * 0.885)
    ink, soft = (20, 28, 36, 235), (20, 28, 36, 190)
    if frame[int(h * 0.87):, :int(h * 0.7)].mean() < 110:
        ink, soft = (240, 246, 250, 240), (240, 246, 250, 200)
    draw.text((x, y), title, font=big, fill=ink)
    draw.text((x, y + int(h * 0.043)), line, font=small, fill=soft)
    if legend is not None:
        colours, name, low, high = legend
        wide, thick = int(h * 0.30), int(h * 0.012)
        right, top = image.size[0] - x, y + int(h * 0.052)
        shown = (255 * np.clip(np.asarray(colours), 0, 1) ** (1 / 2.2)).astype(np.uint8)
        bar = Image.fromarray(shown[None], "RGB").resize((wide, thick), Image.BILINEAR)
        veil.paste(bar, (right - wide, top))
        draw.text((right - wide, top - int(h * 0.008)), name, font=small, fill=soft, anchor="ls")
        draw.text((right - wide - int(h * 0.01), top + thick // 2), low, font=small, fill=soft,
                  anchor="rm")
        draw.text((right + int(h * 0.01), top + thick // 2), high, font=small, fill=soft,
                  anchor="lm")
    return np.asarray(Image.alpha_composite(image, veil).convert("RGB"))


# -- the scenes -------------------------------------------------------------------------


def box_gap(x, y, z, low, high):
    """Signed distance to the faces of a box, positive inside it."""
    return np.minimum(np.minimum(np.minimum(x - low[0], high[0] - x),
                                 np.minimum(y - low[1], high[1] - y)),
                      np.minimum(z - low[2], high[2] - z))


def box_walls(size):
    """The four sides and the floor of a tank, one at a time."""
    return (lambda x, y, z: x, lambda x, y, z: size[0] - x, lambda x, y, z: y,
            lambda x, y, z: size[1] - y, lambda x, y, z: z)


GAP = -3.0e-4
"""How far the drawn water stands off the glass: it reaches 0.3 mm into it. Standing off
leaves a film of air, and a tumbler of water with an air film inside its wall is a mirror."""


LOOK = {"key": 42000, "rim": 14000, "top": 2600, "fill": 500, "wall": 9000, "dome": 160,
        "table": (0.20, 0.23, 0.26)}


class Scene:
    """`build` once, then `pose` a frame. `exposure` and `caption` are the darkroom's."""

    exposure = 1.0
    smooth = 6
    bounds = None
    HERO = 0.4                          # where in the clip the poster is

    def __init__(self, studio: Studio, state: dict, water_render: str = "surface"):
        self.s, self.state, self.beads = studio, state, water_render == "particles"
        self.surface_seconds = 0.0
        self.water = studio.dielectric("water", 1.333, WATER_ABSORPTION)
        self.glass = studio.dielectric("glass", 1.5, GLASS_ABSORPTION)
        self.build()

    def legend(self):
        return None

    def pour(self, points, solid, walls):
        from openreynolds.live.surface_mesh import particle_surface

        spacing = float(self.state["spacing"])
        if self.beads:
            if not hasattr(self, "bead"):
                self.bead = self.s.paint("bead", (0.07, 0.34, 0.62), 0.08)
            self.s.drops("/World/water", points, 0.6 * spacing, self.bead)
            return
        mark = time.time()
        data = particle_surface(points, spacing, solid=solid, walls=walls, bounds=self.bounds,
                                smooth=self.smooth)
        self.surface_seconds += time.time() - mark
        self.faces = len(data[1])
        self.s.mesh("/World/water", data, self.water)

    def tank(self, size, wall=0.006, base=0.006, height=None):
        """An open glass tank around `[0, size]`, its edges just broken."""
        x, y, z = size
        top = height or z
        w = wall
        panes = [((x / 2, -w / 2, top / 2), (x / 2 + w, w / 2, top / 2)),
                 ((x / 2, y + w / 2, top / 2), (x / 2 + w, w / 2, top / 2)),
                 ((-w / 2, y / 2, top / 2), (w / 2, y / 2 - 2e-5, top / 2)),
                 ((x + w / 2, y / 2, top / 2), (w / 2, y / 2 - 2e-5, top / 2))]
        for n, (at, half) in enumerate(panes):
            self.s.mesh(f"/World/tank_{n}", place(rounded_box(half, 4e-4, 3), at), self.glass)
        # A painted floor and not a glass one: it shows the light the surface focuses on it.
        self.s.mesh("/World/tank_floor", place(
            rounded_box((x / 2 + w, y / 2 + w, base / 2), 1e-3), (x / 2, y / 2, -base / 2 - 2e-5)),
            self.s.paint("tank_floor", (0.80, 0.81, 0.81), 0.6))
        trim = self.s.paint("tank_trim", (0.22, 0.235, 0.25), 0.35)
        low, tall = -base - 2e-4, 0.5 * (base + 0.0012)
        lip = tall + 0.0016             # the near side also hides the pane's bottom bevel
        for n, (at, half) in enumerate((
                ((x / 2, -w - 0.0012, low + lip), (x / 2 + w + 0.0024, 0.0012, lip)),
                ((x / 2, y + w + 0.0012, low + tall), (x / 2 + w + 0.0024, 0.0012, tall)),
                ((-w - 0.0012, y / 2, low + tall), (0.0012, y / 2 + w, tall)),
                ((x + w + 0.0012, y / 2, low + tall), (0.0012, y / 2 + w, tall)))):
            self.s.mesh(f"/World/tank_trim_{n}", place(rounded_box(half, 6e-4, 4), at), trim)

    def lights(self, middle, reach, level=0.0):
        """Backlit, the way glass is photographed: the key and the rim are behind it."""
        s, m = self.s, np.asarray(middle)
        s.softbox("key", m + reach * np.array([-0.8, 0.8, 1.1]), m,
                  (0.5 * reach, 0.5 * reach), LOOK["key"], (1.0, 0.95, 0.88))
        s.softbox("rim", m + reach * np.array([1.0, 0.7, 0.6]), m, (0.22 * reach, reach),
                  LOOK["rim"], (0.85, 0.94, 1.0))
        s.softbox("top", m + reach * np.array([0.0, -0.1, 1.9]), m, (1.9 * reach, 1.3 * reach),
                  LOOK["top"], (0.95, 0.98, 1.0))
        s.softbox("fill", m + reach * np.array([0.05, -1.6, 1.0]), m,
                  (1.8 * reach, 0.9 * reach), LOOK["fill"])
        s.softbox("wall", m + reach * np.array([0.0, 0.9, 1.5]),
                  m + reach * np.array([0.0, 2.6, 0.2]), (1.0 * reach, 0.5 * reach),
                  LOOK["wall"], (0.80, 0.91, 1.0))
        s.dome(LOOK["dome"], (0.75, 0.87, 1.0))
        table = s.paint("table", LOOK["table"], 0.30)
        s.cyclorama(table, m * np.array([1, 1, 0]) + np.array([0, 0, level]),
                    depth=1.0 * reach)


class Carry(Scene):
    """The tumbler, the hand and the table.

    The tumbler is the solver's: bore, wall, base and rim are `liquid_solve.MUG`, where the
    solver has a 48-sided ring sampled at the particle spacing. The drawn one is round, and
    the two differ by 0.09 mm at a vertex and by up to half a spacing in the sampling. The
    hand is scenery: the solver has the mug's pose and nothing of what moves it.
    """

    bounds = ((-0.10, -0.12, 0.0), (0.24, 0.12, 1.0))

    def build(self):
        s = self.s
        r, w, h, b = (ls.MUG[k] for k in ("r_in", "wall", "height", "base"))
        ro = r + w
        prof = [(v, 4e-4) for v in np.linspace(1e-5, ro - 0.004, 14)]
        prof += arc(ro - 0.003, 0.0034, 0.003, -90, 0)
        prof += [(ro, z) for z in np.linspace(0.008, h - 0.005, 20)]
        prof += arc(r + w / 2, h - w / 2, w / 2, 0, 180, 24)
        prof += [(r, z) for z in np.linspace(h - 0.005, b + 0.003, 20)]
        prof += arc(r - 0.0008, b + 0.0008, 0.0008, 0, -90, 6)
        prof += [(v, b) for v in np.linspace(r - 0.003, 1e-5, 12)]
        self.hand = s.group("/World/hand")
        s.mesh("/World/hand/tumbler", lathe(prof, 256), self.glass)
        shell = s.paint("shell", (0.84, 0.85, 0.86), 0.30, clearcoat=0.6)
        graphite = s.paint("graphite", (0.035, 0.037, 0.040), 0.42)
        rubber = s.paint("rubber", (0.020, 0.020, 0.022), 0.75)
        steel = s.paint("steel", (0.62, 0.63, 0.65), 0.22, 1.0)
        mid = 0.047
        for name, side in (("l", -1.0), ("r", 1.0)):
            s.mesh(f"/World/hand/pad_{name}", place(
                rounded_box((0.0035, 0.0165, 0.0165), 0.0015),
                (side * (ro + 0.0036), 0.0, mid)), rubber)
            s.mesh(f"/World/hand/finger_{name}", place(
                rounded_box((0.0065, 0.052, 0.013), 0.004),
                (side * (ro + 0.0125), 0.036, mid)), graphite)
            s.mesh(f"/World/hand/knuckle_{name}", place(
                rounded_box((0.0105, 0.018, 0.0175), 0.005),
                (side * (ro + 0.0105), 0.092, mid)), shell)
        s.mesh("/World/hand/rail", place(rounded_box((ro + 0.026, 0.010, 0.0095), 0.003),
                                         (0.0, 0.102, mid)), steel)
        s.mesh("/World/hand/palm", place(rounded_box((0.047, 0.026, 0.028), 0.010),
                                         (0.0, 0.128, mid)), shell)
        ring = [(1e-5, -0.006), (0.030, -0.006)] + arc(0.031, -0.0045, 0.0015, -90, 0, 5) + \
            arc(0.031, 0.0045, 0.0015, 0, 90, 5) + [(1e-5, 0.006)]
        arm = [(1e-5, 0.0), (0.026, 0.0)] + arc(0.026, 0.003, 0.003, -90, 0, 6) + \
            [(0.029, v) for v in np.linspace(0.004, 0.5, 20)]
        tilt = (-62.0, 0.0, 0.0)
        s.mesh("/World/hand/flange", place(lathe(ring, 96), (0.0, 0.158, mid + 0.006), tilt),
               graphite)
        s.mesh("/World/hand/arm", place(lathe(arm, 96), (0.0, 0.163, mid + 0.0085), tilt), shell)
        # A lone particle comes to rest about a spacing over the solver's floor, so the table
        # is drawn half a spacing up: without it the spilled drops hover on their shadows.
        self.lights((0.05, 0.0, 0.05), 1.0, 0.5 * float(self.state["spacing"]))
        s.camera((0.075, -0.485, 0.165), (0.056, 0.015, 0.050), 25.0)

    def solid(self, mug_x):
        r, w, h, b = (ls.MUG[k] for k in ("r_in", "wall", "height", "base"))
        cy = float(self.state["cy"])

        def plate(rho, z, r0, r1, z0, z1):
            a = np.abs(rho - 0.5 * (r0 + r1)) - 0.5 * (r1 - r0)
            c = np.abs(z - 0.5 * (z0 + z1)) - 0.5 * (z1 - z0)
            return np.hypot(np.maximum(a, 0), np.maximum(c, 0)) + np.minimum(np.maximum(a, c), 0)

        def bore(x, y, z):
            rho = np.hypot(x - mug_x, y - cy)
            return np.where((rho < r + 0.5 * w) & (z > 0.5 * b) & (z < h), r - rho, 1.0)

        def floor(x, y, z):
            rho = np.hypot(x - mug_x, y - cy)
            return np.where((rho < r + 0.5 * w) & (z > 0.5 * b), z - b, z)

        def distance(x, y, z):
            rho = np.hypot(x - mug_x, y - cy)
            glass = np.minimum(plate(rho, z, r, r + w, 0.0, h),
                               plate(rho, z, -r - w, r + w, 0.0, b))
            return np.minimum(glass, z - 4e-4) - GAP
        return distance, (bore, floor)

    def pose(self, n):
        from pxr import Gf

        st = self.state
        x = float(st["mug_x"][n])
        self.hand.Set(Gf.Matrix4d(1.0).SetTranslate(Gf.Vec3d(x, float(st["cy"]), 0.0)))
        self.pour(st["x"][n], *self.solid(x))

    def caption(self, n):
        st = self.state
        ml = int(st["out"][n]) * float(st["spacing"]) ** 3 * 1e6
        return ("Commanded acceleration %+.1f m/s²" % float(st["a_cmd"][n]),
                "%.0f× slow motion   t = %.2f s   spilled %.1f mL"
                % (float(st["slow"]), max(float(st["t"][n]), 0.0), ml))


class Boat(Scene):
    """The tank, the Wigley hull and the carriage that drives it.

    The hull is `liquid_solve.wigley`, the surface whose inside the solver sampled, so the
    two agree to half a spacing. The tank is the domain, its glass cut down from 110 mm to 80
    to keep its rim off the hull. The deck, the strut and the carriage are scenery.
    """

    smooth = 8
    HERO = 0.75

    def build(self):
        s = self.s
        self.tank(ls.TANK, height=0.080)
        half, beam = 0.5 * ls.HULL["length"], 0.5 * ls.HULL["beam"]
        draft, board = ls.HULL["draft"], ls.HULL["freeboard"]
        self.hull = s.group("/World/hull")
        xs = half * np.sin(np.linspace(-math.pi / 2, math.pi / 2, 121))
        rows = {"bottom": np.linspace(-draft, 0.001, 50), "side": np.linspace(0.001, board, 20)}
        looks = {"bottom": s.paint("antifoul", (0.72, 0.075, 0.030), 0.30, clearcoat=0.6),
                 "side": s.paint("topside", (0.88, 0.89, 0.88), 0.25, clearcoat=0.8)}
        for name, zs in rows.items():
            gx, gz = np.meshgrid(xs, zs, indexing="ij")
            low = np.minimum(gz, 0.0)
            fx = -2.0 * beam * gx / half ** 2 * (1 - (low / draft) ** 2)
            fz = -2.0 * beam * low / draft ** 2 * (1 - (gx / half) ** 2)
            parts = []
            for side in (-1.0, 1.0):
                nrm = np.stack([-fx, np.full_like(gx, side), -fz], -1)
                nrm /= np.linalg.norm(nrm, axis=-1, keepdims=True)
                parts.append((np.stack([gx, side * ls.wigley(gx, gz), gz], -1).reshape(-1, 3),
                              grid_faces(*gx.shape, flip=side > 0), nrm.reshape(-1, 3)))
            s.mesh(f"/World/hull/{name}", join(parts), looks[name])
        edge = ls.wigley(xs, 0.0)
        k = len(xs)
        port = np.stack([xs, -edge, np.full_like(xs, board)], 1)
        starboard = port * np.array([1.0, -1.0, 1.0])
        s.mesh("/World/hull/deck",
               (np.concatenate([port, starboard]), grid_faces(2, k, flip=True),
                np.tile([0.0, 0.0, 1.0], (2 * k, 1))), s.paint("deck", (0.50, 0.36, 0.22), 0.55))
        s.mesh("/World/hull/gunwale", tube(np.concatenate([port, starboard[::-1]]), 0.0011),
               s.paint("trim", (0.055, 0.06, 0.07), 0.3))
        dark = s.paint("carriage", (0.045, 0.047, 0.050), 0.35)
        steel = s.paint("steel", (0.62, 0.63, 0.65), 0.22, 1.0)
        high = ls.TANK[2] - ls.WATERLINE + 0.022
        wide = ls.TANK[1] / 2 + 0.030
        s.mesh("/World/hull/foot", place(rounded_box((0.013, 0.007, 0.002), 0.0015),
                                         (0, 0, board + 0.002)), dark)
        s.mesh("/World/hull/strut",
               lathe([(0.0030, v) for v in np.linspace(board, high, 6)], 48), steel)
        s.mesh("/World/hull/boss", place(rounded_box((0.010, 0.010, 0.008), 0.003),
                                         (0, 0, high)), dark)
        s.mesh("/World/hull/arm", place(rounded_box((0.006, 0.5 * wide, 0.0045), 0.002),
                                        (0, 0.5 * wide, high)), dark)
        s.mesh("/World/hull/shoe", place(rounded_box((0.022, 0.012, 0.012), 0.004),
                                         (0, wide, high - 0.002)), dark)
        s.mesh("/World/rail", place(lathe(
            [(0.005, v) for v in np.linspace(-0.6, ls.TANK[0] + 0.6, 8)], 48),
            (0.0, ls.TANK[1] / 2 + wide, ls.WATERLINE + high - 0.006), (0.0, 90.0, 0.0)), steel)
        self.lights((0.3, 0.1, 0.05), 1.5, -0.0061)
        s.camera((0.4, -0.4, 0.3), (0.3, 0.1, 0.04), 25.0)

    def solid(self, hull_x):
        half, beam, draft = (0.5 * ls.HULL["length"], 0.5 * ls.HULL["beam"], ls.HULL["draft"])
        cy = float(self.state["cy"])

        def shell(x, y, z):
            xi = np.clip((x - hull_x) / half, -1.6, 1.6)
            low = np.clip((z - ls.WATERLINE) / draft, -1.8, 0.0)
            a, d = 1.0 - xi * xi, 1.0 - low * low
            # Past the ends both factors go negative and their product would not.
            f = np.abs(y - cy) - beam * np.where((a < 0) & (d < 0), a, a * d)
            g = np.sqrt(1.0 + (2.0 * beam * xi / half * d) ** 2
                        + (2.0 * beam * low / draft * a) ** 2)
            return f / g

        def distance(x, y, z):
            return np.minimum(shell(x, y, z),
                              box_gap(x, y, z, (0, 0, 0), ls.TANK[:2] + (1.0,))) - GAP

        return distance, (*box_walls(ls.TANK), shell)

    def pose(self, n):
        from pxr import Gf

        st = self.state
        x = float(st["hull_x"][n])
        self.hull.Set(Gf.Matrix4d(1.0).SetTranslate(
            Gf.Vec3d(x, float(st["cy"]), ls.WATERLINE)))
        # The camera follows at 70%, so the hull crosses the frame and the tank goes by.
        along = 0.30 + 0.70 * (x - 0.30)
        self.s.aim((along + 0.115, -0.46, 0.285), (along - 0.005, 0.092, 0.036))
        self.pour(st["x"][n], *self.solid(x))

    def caption(self, n):
        st = self.state
        return ("Hull driven at %.2f m/s" % float(st["u"][n]),
                "%.0f× slow motion   t = %.2f s   bow wave %+.0f mm"
                % (float(st["slow"]), max(float(st["t"][n]), 0.0), float(st["bow"][n]) * 1e3))


class Dam(Scene):
    """The dam break in its glass tank. The tank is the domain; its lid is not drawn."""

    HERO = 0.53

    def build(self):
        s = self.s
        self.tank(ls.DAM_TANK)
        self.lights((0.18, 0.08, 0.05), 1.1, -0.0061)
        s.camera((0.30, -0.52, 0.27), (0.185, 0.07, 0.062), 25.0)

    def pose(self, n):
        st = self.state

        def distance(x, y, z):
            return box_gap(x, y, z, (0, 0, 0), ls.DAM_TANK) - GAP

        if "x" in st:
            self.pour(st["x"][n], distance, box_walls(ls.DAM_TANK))
            return
        from openreynolds.live.surface_mesh import field_surface

        dx = float(st["dx"])
        mark = time.time()
        data = field_surface(st["fill"][n].astype(np.float32) / 255.0, (0.5 * dx,) * 3, dx,
                             solid=distance)
        self.surface_seconds += time.time() - mark
        self.faces = len(data[1])
        self.s.mesh("/World/water", data, self.water)

    def caption(self, n):
        st = self.state
        return ("Dam break" if "x" in st else "Dam break, lattice solver",
                "%.0f× slow motion   t = %.2f s" % (float(st["slow"]), float(st["t"][n])))


RAMP = np.array([[0.012, 0.050, 0.110], [0.015, 0.145, 0.300], [0.030, 0.400, 0.560],
                 [0.250, 0.800, 0.720], [0.950, 0.930, 0.520], [1.000, 0.620, 0.250]])


def ramp(level):
    """Linear RGB for 0 to 1: deep blue through teal to warm."""
    at = np.clip(level, 0.0, 1.0) * (len(RAMP) - 1)
    return np.stack([np.interp(at, np.arange(len(RAMP)), RAMP[:, c]) for c in range(3)], -1)


def sample(field, low, pitch, points):
    """Trilinear, and zero outside the box the field was kept on."""
    at = (points - low) / pitch
    i = np.floor(at).astype(int)
    ok = ((i >= 0) & (i < np.array(field.shape[:3]) - 1)).all(axis=1)
    out = np.zeros((len(points), 3))
    i, f = i[ok], (at - i)[ok]
    total = np.zeros((len(i), 3))
    for corner in np.ndindex(2, 2, 2):
        w = np.prod(np.where(np.array(corner) == 1, f, 1.0 - f), axis=1)
        j = i + np.array(corner)
        total += w[:, None] * field[j[:, 0], j[:, 1], j[:, 2]]
    out[ok] = total
    return out


class Submarine(Scene):
    """The hull, and where the water it passes has been.

    The ribbons are pathlines: massless points advected through the solved velocity, each
    drawn over its last `TRAIL` frames in the frame that travels with the hull and coloured
    by the water's own speed. The hull is the capsule the solver has, to the surface, with paint on it.
    The backdrop and the lights are scenery.
    """

    HERO = 0.9
    TRAIL = 40
    TOP = 8.0                           # mm/s at the warm end of the scale
    exposure = 1.0

    def build(self):
        s, st = self.s, self.state
        self.u = np.nan_to_num(st["u_mm_s"].astype(np.float32))
        self.trace()
        r, half = float(st["radius"]), float(st["half_height"])
        self.hull = s.group("/World/hull")
        # Along z here and turned onto x, like the solver's own capsule.
        turn = (0.0, 90.0, 0.0)
        body = s.paint("body", (0.95, 0.47, 0.035), 0.30, clearcoat=0.7)
        dark = s.paint("dark", (0.022, 0.024, 0.028), 0.30, clearcoat=0.5)
        pale = s.paint("pale", (0.86, 0.88, 0.88), 0.30, clearcoat=0.7)
        dome = s.paint("window", (0.010, 0.016, 0.022), 0.04, clearcoat=1.0)
        steel = s.paint("steel", (0.60, 0.62, 0.64), 0.25, 1.0)

        def cap(a0, a1, n=24):
            sign = 1.0 if a1 > 0 else -1.0
            return [(r * math.cos(math.radians(a)), sign * half + r * math.sin(math.radians(a)))
                    for a in np.linspace(a0, a1, n)]

        def straight(z0, z1):
            return [(r, z) for z in np.linspace(z0, z1, 12)]

        parts = {"stern": (cap(-89.9, -30), dark), "quarter": (cap(-30, 0), body),
                 "after": (straight(-half, -0.35 * half), body),
                 "band": (straight(-0.35 * half, -0.12 * half), pale),
                 "mid": (straight(-0.12 * half, 0.80 * half), body),
                 "collar": (straight(0.80 * half, half), pale),
                 "brow": (cap(0, 22), pale), "window": (cap(22, 89.9), dome)}
        for name, (profile, look) in parts.items():
            s.mesh(f"/World/hull/{name}", place(lathe(profile, 128), euler=turn), look)
        for n, (z, w) in enumerate(((half + r * math.sin(math.radians(22)),
                                     r * math.cos(math.radians(22))),
                                    (-half - r * math.sin(math.radians(30)),
                                     r * math.cos(math.radians(30))),
                                    (-0.35 * half, r), (-0.12 * half, r), (0.80 * half, r))):
            a = np.linspace(0, 2 * math.pi, 129)
            ring = np.stack([w * np.cos(a), w * np.sin(a), np.full_like(a, z)], 1)
            s.mesh(f"/World/hull/ring_{n}", place(tube(ring, 0.00010, 8), euler=turn), steel)
        for n, x in enumerate((-0.02, 0.22, 0.46)):
            for side in (-1.0, 1.0):
                port = place(lathe([(1e-6, r * 1.004), (0.0011, r * 1.004), (0.0012, r * 0.99)],
                                   40), euler=(90.0 * -side, 0.0, 0.0))
                at = (x * half + 0.1 * half, 0.0, 0.0)
                s.mesh(f"/World/hull/port_{n}_{side > 0:d}", place(port, at), dome)
        # The backdrop: rings of a sphere, each a constant glow, dark below and lit above.
        edge = np.linspace(-89.9, 89.9, self.RINGS + 1)
        for k in range(self.RINGS):
            up = math.sin(math.radians(0.5 * (edge[k] + edge[k + 1])))
            glow = float(np.interp(up, [-1.0, -0.4, 0.0, 0.35, 0.8, 1.0],
                                   [0.02, 0.05, 0.14, 0.40, 1.1, 1.6])) * self.GLOW
            ring = [(2.0 * math.cos(math.radians(a)), 2.0 * math.sin(math.radians(a)))
                    for a in np.linspace(edge[k], edge[k + 1], 3)]
            look = s.paint(f"sky_{k}", (0, 0, 0), 1.0, emissive=(
                glow * (0.02 + 0.10 * max(up, 0.0) ** 2), glow * (0.26 + 0.2 * max(up, 0.0)),
                glow * 0.46))
            verts, faces, norms = lathe(ring, 96)
            s.mesh(f"/World/sky_{k}", (verts, faces[:, ::-1], -norms), look)
        # One look and one mesh per band of speed: a constant emission is the one kind every
        # renderer mode honours.
        self.looks = [s.paint(f"ribbon_{k}", ramp((k + 0.5) / self.BANDS) * 0.6, 0.5,
                              emissive=ramp((k + 0.5) / self.BANDS) * self.RIBBON)
                      for k in range(self.BANDS)]
        m = np.zeros(3)
        s.softbox("above", (0.02, -0.12, 0.45), m, (0.35, 0.25), 9000, (0.80, 0.96, 1.0))
        s.softbox("side", (0.35, -0.40, 0.10), m, (0.25, 0.25), 2500, (0.85, 0.95, 1.0))
        s.camera((0.014, -0.205, 0.060), (-0.016, 0.0, -0.003), 34.0)

    GLOW = 1.9
    RIBBON = 1.6
    BANDS = 14
    RINGS = 120
    CLEAR = 5.0e-4                      # a ribbon ends here: closer is inside the hull's cells

    def trace(self):
        """Every tracer's path through the solved velocity, once, in the lab's frame."""
        st = self.state
        rng = np.random.default_rng(7)
        count, centre = 2600, st["start"]
        ring = 0.027 * rng.random(count) ** 0.62
        ring[:700] = 0.0075 * rng.random(700) ** 0.5      # what ends up in the wake
        ang = 2.0 * math.pi * rng.random(count)
        # Behind the hull's midplane only: the flow is symmetric about it and the near half
        # would hang in front of the thing it is about.
        p = np.stack([rng.uniform(-0.075, 0.175, count),
                      centre[1] + ring * np.abs(np.cos(ang)) * np.where(ring < 0.009, 0.3, 1.0),
                      centre[2] - 0.003 + 1.05 * ring * np.sin(ang)], 1)
        pitch = float(st["pitch_of_u"])
        path, speed, live = [], [], []
        alive = np.ones(count, bool)
        for n, t in enumerate(st["t"]):
            u = sample(self.u[n], st["low"][n], pitch, p) * 1e-3
            alive = alive & (self.outside(p, n) > self.CLEAR)
            path.append(p - st["pos"][n])
            speed.append(np.linalg.norm(u, axis=1) * 1e3)
            live.append(alive)
            if n + 1 < len(st["t"]):
                dt = float(st["t"][n + 1] - t)
                half_way = sample(self.u[n], st["low"][n], pitch, p + 0.5 * dt * u) * 1e-3
                p = p + dt * np.where(alive[:, None], half_way, 0.0)
        self.path, self.speed, self.live = (np.asarray(v) for v in (path, speed, live))

    def axis(self, n):
        x, y, z, w = (float(v) for v in self.state["quat"][n])
        return np.array([1 - 2 * (y * y + z * z), 2 * (x * y + z * w), 2 * (x * z - y * w)])

    def outside(self, p, n):
        """Distance to the hull: negative inside it."""
        d = p - self.state["pos"][n]
        a = self.axis(n)
        half = float(self.state["half_height"])
        along = np.clip(d @ a, -half, half)
        return np.linalg.norm(d - along[:, None] * a, axis=1) - float(self.state["radius"])

    def pose(self, n):
        from pxr import Gf

        st = self.state
        q = [float(v) for v in st["quat"][n]]
        m = Gf.Matrix4d().SetRotate(Gf.Quatd(q[3], Gf.Vec3d(*q[:3])))
        # The picture travels with the hull along x only, so the dive reads as a dive.
        sink = np.array([0.0, 0.0, float(st["pos"][n][2] - st["start"][2])])
        m.SetTranslateOnly(Gf.Vec3d(*sink))
        self.hull.Set(m)
        first = max(n - self.TRAIL, 0)
        drop = st["pos"][first:n + 1] - st["start"]
        path = self.path[first:n + 1] + np.stack(
            [np.zeros(len(drop)), np.zeros(len(drop)), drop[:, 2]], 1)[:, None]
        head = path[-1]
        keep = self.live[n] & (np.abs(head[:, 0] + 0.01) < 0.085) & (len(path) > 3)
        bands: list[list] = [[] for _ in range(self.BANDS)]
        for i in np.flatnonzero(keep):
            line, level = path[:, i], self.speed[first:n + 1, i] / self.TOP
            top = float(level.max())
            age = np.linspace(0.0, 1.0, len(line))
            radius = (3.5e-5 + 1.5e-4 * np.clip(top * 1.5, 0, 1)) * age ** 0.7 + 2e-6
            # Cut where the colour band changes, sharing the point so no gap shows.
            band = np.clip((level * self.BANDS).astype(int), 0, self.BANDS - 1)
            cut = np.flatnonzero(np.diff(band)) + 1
            for a, b in zip(np.r_[0, cut], np.r_[cut, len(line)]):
                b = min(b + 1, len(line))
                if b - a >= 2:
                    bands[band[a]].append(tube(line[a:b], radius[a:b], 6))
        nothing = (np.zeros((3, 3)), np.array([[0, 1, 2]]), np.tile([0.0, 0.0, 1.0], (3, 1)))
        for k, parts in enumerate(bands):
            self.s.mesh(f"/World/ribbon_{k}", join(parts) if parts else nothing, self.looks[k])

    def caption(self, n):
        st = self.state
        return ("Thrust-driven hull at %.1f mm/s" % (float(st["speed"][n]) * 1e3),
                "t = %.1f s   pathlines of the solved flow" % float(st["t"][n]))

    def legend(self):
        return ramp(np.linspace(0.0, 1.0, 256)), "Water speed, mm/s", "0", "%.0f+" % self.TOP


SCENES = {"carry": Carry, "boat": Boat, "dam": Dam, "submarine": Submarine}


def draw(sim_app, name: str, state: dict, *, width: int = 1920, height: int = 1080,
         spp: int = 64, picks=None, water_render: str = "surface", exposure=None, keep=None):
    """Draw `picks` (all the frames by default). Returns `(frames, facts)`.

    `keep` is handed each linear image before it is developed."""
    count = len(state["t"])
    studio = Studio(sim_app, width, height, spp)
    scene = SCENES[name](studio, state, water_render)
    frames, spent = [], 0.0
    for n in (range(count) if picks is None else picks):
        scene.pose(n)
        mark = time.time()
        linear = studio.grab()
        spent += time.time() - mark
        if keep is not None:
            keep(n, linear)
        frame = develop(linear, exposure or scene.exposure)
        frames.append(caption(frame, *scene.caption(n), scene.legend()))
        if len(frames) % 10 == 1:
            print("DRAW", name, n, round(spent, 1), flush=True)
    return frames, {"render_seconds": round(spent, 1), "samples_per_pixel": spp,
                    "surface_seconds": round(scene.surface_seconds, 1),
                    "surface_faces": getattr(scene, "faces", 0)}
