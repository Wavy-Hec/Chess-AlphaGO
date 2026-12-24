"""A wooden Staunton chess set, modelled in code.

Five of the six pieces are turned on a lathe, like the real ones: draw half the outline,
then spin it round. The knight cannot be turned, so it is carved: start from its side
view, make it thick in the middle and thin at the edges, and cut in the details.

Lengths are in millimetres. A square is 55 mm, as on a tournament board. The outlines are
drawn a little too tall, and build() squashes each piece to its height in HEIGHTS.
"""

import math

import bpy
import numpy as np
from scipy.ndimage import distance_transform_edt, gaussian_filter
from skimage.draw import polygon
from skimage.measure import marching_cubes

# A little shorter than usual, so that a tall piece hides less of the square behind it.
# page.css has to know these too, for the clickable areas (--reach).
HEIGHTS = {"king": 88, "queen": 77, "bishop": 66, "knight": 62, "rook": 48, "pawn": 43}


# ---- Turning ---------------------------------------------------------------------------

class Outline:
    """Half of a piece's outline, drawn from the bottom up as (radius, height) points."""

    def __init__(self, radius):
        """Every piece stands on the same kind of stepped foot."""
        self.points = [(0, 0), (radius * 0.96, 0)]
        self.curve(radius, 1.6, 0.2).line(radius, 4.2).curve(radius * 0.93, 6.4, 0.25)
        self.line(radius * 0.86, 6.8).curve(radius * 0.8, 10.4, 0.32).line(radius * 0.7, 10.8)

    def line(self, radius, height):
        self.points.append((radius, height))
        return self

    def curve(self, radius, height, bulge):
        """An arc to a new point. A positive bulge swells outwards, a negative one hollows."""
        (r, z), steps = self.points[-1], 16
        dr, dz = radius - r, height - z
        for t in np.linspace(0, 1, steps + 1)[1:]:
            push = 4 * t * (1 - t) * bulge
            self.points.append((max(0, r + dr * t + dz * push), z + dz * t - dr * push))
        return self

    def collar(self, radius, thickness):
        """A rounded ring standing out from the stem."""
        r, z = self.points[-1]
        return self.curve(radius, z + thickness / 2, 0.28).curve(r, z + thickness, 0.28)

    def ball(self, radius, centre):
        """A sphere that closes the top."""
        r, z = self.points[-1]
        for angle in np.linspace(math.atan2(z - centre, r), math.pi / 2, 24)[1:]:
            self.points.append((radius * math.cos(angle), centre + radius * math.sin(angle)))
        self.points[-1] = (0, centre + radius)
        return self


def turn(outline, steps=128):
    """Spin an outline into a solid."""
    vertices, faces, rings = [], [], []
    for radius, height in outline.points:
        if radius < 1e-6:  # on the axis: one point instead of a ring
            rings.append([len(vertices)] * steps)
            vertices.append((0, 0, height))
        else:
            rings.append(range(len(vertices), len(vertices) + steps))
            angles = [2 * math.pi * i / steps for i in range(steps)]
            vertices += [(radius * math.cos(a), radius * math.sin(a), height) for a in angles]
    for low, high in zip(rings, rings[1:]):
        for i in range(steps):
            j = (i + 1) % steps
            corners = list(dict.fromkeys([low[i], low[j], high[j], high[i]]))
            if len(corners) > 2:
                faces.append(corners)
    return solid(vertices, faces)


def pawn():
    return turn(Outline(15.5).curve(5, 27, -0.17).line(5.4, 27.6).collar(9.4, 2.6).line(5.3, 30.6)
                .curve(5, 32.4, -0.1).ball(8.9, 39.6))


def rook():
    tower = turn(Outline(18).curve(9.6, 34, -0.12).line(10.2, 34.6).collar(13.2, 2.6).line(10.4, 37.6)
                 .curve(13.8, 43.5, -0.12).line(13.8, 54.5).line(9.6, 54.5).line(9.6, 49).line(0, 49))
    for i in range(3):  # three slots across the top make six battlements
        cut(tower, block((0, 0, 53.2), (40, 4.6, 7.2), (0, 0, math.pi * i / 3)))
    return tower


def bishop():
    mitre = turn(Outline(17.5).curve(5.4, 43, -0.15).line(6, 43.6).collar(11, 2.6).line(6.6, 46.4).collar(9, 2)
                 .line(5.6, 48.6).curve(5.2, 50, -0.1).curve(8.8, 58.5, 0.14).curve(2.2, 70.5, 0.16).line(1.8, 71)
                 .ball(3.2, 73.4))
    cut(mitre, block((5.6, 0, 64.6), (11, 30, 1.9), (0, math.radians(-52), 0)))
    return mitre


def queen():
    crown = turn(Outline(20).curve(6, 56, -0.13).line(6.8, 56.6).collar(13, 3).line(7.6, 59.8).collar(10.2, 2.2)
                 .line(6.6, 62.2).curve(12.4, 79, -0.13).line(11, 80.2).line(9.4, 78.6).curve(3, 82.6, 0.14)
                 .ball(4.1, 85.2))
    for i in range(10):  # scallops around the rim
        angle = 2 * math.pi * i / 10
        bpy.ops.mesh.primitive_cylinder_add(
            radius=2.3, depth=9, vertices=32, rotation=(0, math.pi / 2, angle),
            location=(11.6 * math.cos(angle), 11.6 * math.sin(angle), 81.2))
        cut(crown, bpy.context.object)
    return crown


def king():
    body = turn(Outline(21).curve(6.6, 60, -0.13).line(7.4, 60.6).collar(13.8, 3.2).line(8.2, 64).collar(10.8, 2.4)
                .line(7.2, 66.6).curve(12.6, 83.5, -0.1).line(12.2, 84.6).curve(3.4, 89.6, 0.17).line(2.6, 90.4)
                .curve(3.2, 91.6, 0.2).line(2.2, 92.4).line(0, 92.4))
    cross = [block((0, 0, 98), (4, 3.6, 13)), block((0, 0, 99), (13, 3.2, 4))]
    return join([body, *cross])


# ---- Carving ---------------------------------------------------------------------------

# The horse's head from the side, looking left: chest, throat, jaw, lips, nose, forehead, ear, mane.
HEAD = [(-14.5, 18), (-14.2, 24), (-13.6, 29), (-11, 34), (-6.6, 38.6), (-2.6, 43.2), (-3.4, 45.4), (-7, 45.2),
        (-10.6, 43.6), (-13.4, 41.6), (-16.6, 41.4), (-19.2, 43.6), (-20.4, 47.2), (-19.4, 50.6), (-16.4, 54.4),
        (-12.8, 58.6), (-9, 62.8), (-6.4, 66.4), (-5.4, 70.6), (-3.6, 72.6), (-1.6, 70), (1, 68.4), (6, 66.4),
        (10.8, 62.2), (14.6, 56.2), (16.8, 48.8), (17.2, 41), (16.4, 33), (15.4, 26), (15, 18)]


def smooth_line(points, steps=14):
    """A curve that passes through every point (Catmull-Rom)."""
    p = np.array([points[0], *points, points[-1]], float)
    t = np.linspace(0, 1, steps, endpoint=False)[:, None]
    return np.concatenate([
        0.5 * (2 * b + (c - a) * t + (2 * a - 5 * b + 4 * c - d) * t**2 + (3 * b - a - 3 * c + d) * t**3)
        for a, b, c, d in zip(p, p[1:], p[2:], p[3:])])


def knight():
    grid = 0.4
    x, y, z = np.arange(-26, 26, grid), np.arange(-14, 14.2, grid), np.arange(8, 78, grid)
    side, up = np.meshgrid(x, z, indexing="ij")

    outline = smooth_line(HEAD)
    inside = np.zeros(side.shape, bool)
    inside[polygon((outline[:, 0] - x[0]) / grid, (outline[:, 1] - z[0]) / grid, side.shape)] = True
    depth = distance_transform_edt(inside) * grid  # how far each point is from the edge

    # Half the thickness at each point: thickest at the neck, thinner towards the nose and ears.
    thick = np.interp(up, [18, 30, 42, 50, 60, 72], [12.4, 11, 9.4, 8.6, 6.6, 3])
    thick *= np.interp(side, [-20, -12, -4], [0.66, 0.8, 1])
    thick *= np.sqrt(1 - (1 - np.clip(depth / 9.5, 0, 1)) ** 2)

    def bump(cx, cz, radius, amount):
        return amount * np.exp(-((side - cx) ** 2 + (up - cz) ** 2) / radius**2)

    thick += bump(-1.5, 52.5, 6, 1.7) + bump(-15.8, 46.4, 3.4, 0.9)  # cheek and muzzle
    thick += bump(-8.8, 57.2, 1.05, 2) - bump(-8.6, 57.2, 1.9, 1.5)  # the eye in its socket
    thick -= bump(-17.6, 48.6, 1.1, 1.6)  # nostril
    mouth = np.abs((up - 44.4) - 0.16 * (side + 18))
    thick -= 1.2 * np.exp(-((mouth / 0.55) ** 2)) * np.clip((-10.5 - side) / 2, 0, 1)
    behind = np.clip((side - 4) / 5, 0, 1) * np.clip((up - 22) / 6, 0, 1)
    locks = np.sin(17 * np.arctan2(up - 44, side + 3))  # the mane fans out from the cheek
    thick -= behind * np.clip((9.5 - depth) / 3, 0, 1) * 0.69 * (1 + locks)
    thick -= behind * 1.1 * np.exp(-(((depth - 9) / 0.8) ** 2))  # a groove where the mane meets the neck

    thick = gaussian_filter(np.where(inside, np.maximum(thick, 0.05), -1), 0.9)
    field = thick[:, None, :] - np.abs(y)[None, :, None]  # above zero inside the wood
    ears = np.abs(y)[None, :, None] - 0.9
    field = np.where(z[None, None, :] > 67, np.minimum(field, ears), field)  # split into two ears

    points, faces, _, _ = marching_cubes(np.pad(field, 1, constant_values=-2), 0)
    head = solid((points - 1) * grid + [x[0], y[0], z[0]], faces[:, ::-1])
    smooth = head.modifiers.new("smooth", "SMOOTH")
    smooth.iterations, smooth.factor = 6, 0.5
    apply(head, "smooth")

    foot = Outline(18).curve(15.6, 14.6, -0.2).collar(16.6, 2.4).line(15.2, 17.6).line(14.4, 19.4).line(0, 19.4)
    return join([turn(foot), head])


# ---- Working with solids in Blender -----------------------------------------------------

def solid(vertices, faces):
    mesh = bpy.data.meshes.new("solid")
    mesh.from_pydata([tuple(map(float, v)) for v in vertices], [], [tuple(map(int, f)) for f in faces])
    thing = bpy.data.objects.new("solid", mesh)
    bpy.context.collection.objects.link(thing)
    return thing


def block(centre, size, rotation=(0, 0, 0)):
    bpy.ops.mesh.primitive_cube_add(size=1, location=centre, rotation=rotation, scale=size)
    return bpy.context.object


def apply(thing, modifier):
    bpy.context.view_layer.objects.active = thing
    bpy.ops.object.modifier_apply(modifier=modifier)


def cut(thing, tool):
    modifier = thing.modifiers.new("cut", "BOOLEAN")
    modifier.operation, modifier.object = "DIFFERENCE", tool
    apply(thing, "cut")
    bpy.data.objects.remove(tool)


def join(things):
    bpy.ops.object.select_all(action="DESELECT")
    for thing in things:
        thing.select_set(True)
    bpy.context.view_layer.objects.active = things[0]
    bpy.ops.object.join()
    return things[0]


def build(name):
    """One finished piece, by name, standing on the origin."""
    piece = globals()[name]()
    bpy.ops.object.select_all(action="DESELECT")
    piece.select_set(True)
    bpy.context.view_layer.objects.active = piece
    bpy.ops.object.shade_smooth_by_angle(angle=math.radians(38))
    top = max(vertex.co.z for vertex in piece.data.vertices)
    piece.scale.z = HEIGHTS[name] / top
    bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
    return piece
