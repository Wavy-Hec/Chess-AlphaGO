"""A wooden Staunton chess set, modeled in code.

Five of the six pieces are turned on a lathe, like the real ones: draw half the outline,
then spin it round. The knight cannot be turned, so it is carved: start from its side
view, make it thick in the middle and thin at the edges, and cut in the details.

Lengths are in millimeters. A square is 55 mm, as on a tournament board. The outlines are
drawn taller than the pieces end up: build() squashes each one to its height in HEIGHTS.
"""

import math

import bpy
import numpy as np
from scipy.ndimage import distance_transform_edt, gaussian_filter
from skimage.draw import polygon2mask
from skimage.measure import marching_cubes

# A little shorter than usual, so that a tall piece hides less of the square behind it.
# page.css has to know these too, for the clickable areas (--reach).
HEIGHTS = {"king": 88, "queen": 77, "bishop": 66, "knight": 62, "rook": 48, "pawn": 43}


# ---- Turning ----

class Outline:
    """Half of a piece's outline, drawn from the bottom up as (radius, height) points."""

    def __init__(self, radius):
        """Every piece stands on a stepped foot, of this radius."""
        self.points = [(0, 0), (radius * 0.96, 0)]
        self.curve(radius, 1.6, 0.2).line(radius, 4.2).curve(radius * 0.93, 6.4, 0.25)
        self.line(radius * 0.86, 6.8).curve(radius * 0.8, 10.4, 0.32).line(radius * 0.7, 10.8)

    def line(self, radius, height):
        self.points.append((radius, height))
        return self

    def curve(self, radius, height, bulge):
        """An arc to a new point. Its middle swells outwards by `bulge` times the distance
        between the two ends. A negative bulge hollows it."""
        r, z = self.points[-1]
        dr, dz = radius - r, height - z
        for t in np.linspace(0, 1, 17)[1:]:
            push = 4 * t * (1 - t) * bulge  # nothing at the ends, all of it halfway
            self.points.append((r + dr * t + dz * push, z + dz * t - dr * push))
        return self

    def collar(self, radius, thickness):
        """A rounded ring standing out from the stem."""
        r, z = self.points[-1]
        return self.curve(radius, z + thickness / 2, 0.28).curve(r, z + thickness, 0.28)

    def ball(self, radius, center):
        """A sphere that closes the top."""
        r, z = self.points[-1]
        for angle in np.linspace(math.atan2(z - center, r), math.pi / 2, 24)[1:]:
            self.points.append((radius * math.cos(angle), center + radius * math.sin(angle)))
        return self


def turn(outline):
    """Spin an outline into a solid."""
    steps = 128
    angles = [2 * math.pi * i / steps for i in range(steps)]
    vertices, faces, rings = [], [], []
    for radius, height in outline.points:
        if radius < 1e-6:  # on the axis: one point instead of a ring
            rings.append([len(vertices)] * steps)
            vertices.append((0, 0, height))
        else:
            rings.append(range(len(vertices), len(vertices) + steps))
            vertices += [(radius * math.cos(a), radius * math.sin(a), height) for a in angles]
    for low, high in zip(rings, rings[1:]):
        for i in range(steps):
            j = (i + 1) % steps
            corners = [low[i], low[j], high[j], high[i]]
            faces.append(list(dict.fromkeys(corners)))  # drops the repeated point on the axis
    return solid(vertices, faces)


def pawn():
    return turn(Outline(15.5)
                .curve(5, 27, -0.17).line(5.4, 27.6)  # stem
                .collar(9.4, 2.6)
                .line(5.3, 30.6).curve(5, 32.4, -0.1)  # neck
                .ball(8.9, 39.6))


def rook():
    body = turn(Outline(18)
                .curve(9.6, 34, -0.12).line(10.2, 34.6)  # stem
                .collar(13.2, 2.6)
                .line(10.4, 37.6).curve(13.8, 43.5, -0.12).line(13.8, 54.5)  # tower
                .line(9.6, 54.5).line(9.6, 49).line(0, 49))  # hollow at the top
    for i in range(3):  # three slots across the top make six battlements
        cut(body, block((0, 0, 53.2), (40, 4.6, 7.2), (0, 0, math.pi * i / 3)))
    return body


def bishop():
    body = turn(Outline(17.5)
                .curve(5.4, 43, -0.15).line(6, 43.6)  # stem
                .collar(11, 2.6).line(6.6, 46.4).collar(9, 2)
                .line(5.6, 48.6).curve(5.2, 50, -0.1)  # neck
                .curve(8.8, 58.5, 0.14).curve(2.2, 70.5, 0.16).line(1.8, 71)  # mitre
                .ball(3.2, 73.4))
    cut(body, block((5.6, 0, 64.6), (11, 30, 1.9), (0, math.radians(-52), 0)))  # the mitre's slit
    return body


def queen():
    body = turn(Outline(20)
                .curve(6, 56, -0.13).line(6.8, 56.6)  # stem
                .collar(13, 3).line(7.6, 59.8).collar(10.2, 2.2)
                .line(6.6, 62.2).curve(12.4, 79, -0.13).line(11, 80.2)  # crown
                .line(9.4, 78.6).curve(3, 82.6, 0.14)  # dome
                .ball(4.1, 85.2))
    for i in range(10):  # scallops around the rim
        angle = 2 * math.pi * i / 10
        bpy.ops.mesh.primitive_cylinder_add(
            radius=2.3, depth=9, vertices=32, rotation=(0, math.pi / 2, angle),
            location=(11.6 * math.cos(angle), 11.6 * math.sin(angle), 81.2))
        cut(body, bpy.context.object)
    return body


def king():
    body = turn(Outline(21)
                .curve(6.6, 60, -0.13).line(7.4, 60.6)  # stem
                .collar(13.8, 3.2).line(8.2, 64).collar(10.8, 2.4)
                .line(7.2, 66.6).curve(12.6, 83.5, -0.1).line(12.2, 84.6)  # crown
                .curve(3.4, 89.6, 0.17).line(2.6, 90.4)  # dome
                .curve(3.2, 91.6, 0.2).line(2.2, 92.4).line(0, 92.4))  # foot of the cross
    upright = block((0, 0, 98), (4, 3.6, 13))
    crossbar = block((0, 0, 99), (13, 3.2, 4))
    return join([body, upright, crossbar])


# ---- Carving ----

# The horse's head from the side, looking left.
HEAD = [
    (-14.5, 18), (-14.2, 24), (-13.6, 29),  # chest
    (-11, 34), (-6.6, 38.6), (-2.6, 43.2),  # throat
    (-3.4, 45.4), (-7, 45.2), (-10.6, 43.6),  # jaw
    (-13.4, 41.6), (-16.6, 41.4), (-19.2, 43.6),  # lips
    (-20.4, 47.2), (-19.4, 50.6),  # nose
    (-16.4, 54.4), (-12.8, 58.6), (-9, 62.8), (-6.4, 66.4),  # forehead
    (-5.4, 70.6), (-3.6, 72.6), (-1.6, 70),  # ears
    (1, 68.4), (6, 66.4), (10.8, 62.2), (14.6, 56.2), (16.8, 48.8),  # mane
    (17.2, 41), (16.4, 33), (15.4, 26), (15, 18)]


def smooth_line(points):
    """A curve that passes through every point (Catmull-Rom)."""
    points = np.array([points[0], *points, points[-1]])  # so the ends have neighbours too
    t = np.linspace(0, 1, 14, endpoint=False)[:, None]
    stretches = []
    for a, b, c, d in zip(points, points[1:], points[2:], points[3:]):
        # This stretch runs from b to c. The neighbours, a and d, decide how it bends.
        stretches.append(0.5 * (2 * b + (c - a) * t + (2 * a - 5 * b + 4 * c - d) * t**2
                                + (3 * b - a - 3 * c + d) * t**3))
    return np.concatenate(stretches)


def knight():
    # A grid of points: x runs from the nose to the mane, y through the thickness, z upwards.
    grid = 0.4  # mm from one point to the next
    x, y, z = np.arange(-26, 26, grid), np.arange(-14, 14.2, grid), np.arange(8, 78, grid)
    side, up = np.meshgrid(x, z, indexing="ij")
    inside = polygon2mask(side.shape, (smooth_line(HEAD) - [x[0], z[0]]) / grid)
    depth = distance_transform_edt(inside) * grid  # how far each point is from the edge

    # Half the thickness at each point: thickest at the neck, thinner toward the nose and ears.
    thick = np.interp(up, [18, 30, 42, 50, 60, 72], [12.4, 11, 9.4, 8.6, 6.6, 3])
    thick *= np.interp(side, [-20, -12, -4], [0.66, 0.8, 1])
    thick *= np.sqrt(1 - (1 - np.clip(depth / 9.5, 0, 1)) ** 2)  # rounded off along the edge

    def bump(cx, cz, radius, amount):
        return amount * np.exp(-((side - cx) ** 2 + (up - cz) ** 2) / radius**2)

    thick += bump(-1.5, 52.5, 6, 1.7) + bump(-15.8, 46.4, 3.4, 0.9)  # cheek and muzzle
    thick += bump(-8.8, 57.2, 1.05, 2) - bump(-8.6, 57.2, 1.9, 1.5)  # the eye in its socket
    thick -= bump(-17.6, 48.6, 1.1, 1.6)  # nostril
    mouth = up - 44.4 - 0.16 * (side + 18)  # how far each point is above the slanting mouth
    thick -= 1.2 * np.exp(-((mouth / 0.55) ** 2)) * np.clip((-10.5 - side) / 2, 0, 1)

    mane = np.clip((side - 4) / 5, 0, 1) * np.clip((up - 22) / 6, 0, 1)  # 1 on it, 0 off it
    locks = np.sin(17 * np.arctan2(up - 44, side + 3))  # they fan out from the cheek
    thick -= mane * np.clip((9.5 - depth) / 3, 0, 1) * 0.69 * (1 + locks)
    thick -= mane * 1.1 * np.exp(-(((depth - 9) / 0.8) ** 2))  # a groove where it meets the neck

    thick = gaussian_filter(np.where(inside, thick, -1), 0.9)  # softens the steps of the grid
    from_middle = np.abs(y)[:, None]
    field = thick[:, None, :] - from_middle  # above zero in the wood, below zero in the air
    field = np.where(z > 67, np.minimum(field, from_middle - 0.9), field)  # a gap makes two ears
    field = np.pad(field, 1, constant_values=-1)  # air all round, so the surface is always closed

    points, faces, _, _ = marching_cubes(field, 0)  # the surface where the field is zero
    points = (points - 1) * grid + [x[0], y[0], z[0]]  # from grid steps back to millimeters
    head = solid(points, faces[:, ::-1])  # Blender lists the corners the other way round
    smooth = head.modifiers.new("smooth", "SMOOTH")
    smooth.iterations, smooth.factor = 6, 0.5
    apply(head, smooth)

    foot = turn(Outline(18)
                .curve(15.6, 14.6, -0.2)
                .collar(16.6, 2.4)
                .line(15.2, 17.6).line(14.4, 19.4).line(0, 19.4))
    return join([foot, head])


# ---- Working with solids in Blender ----

def solid(vertices, faces):
    mesh = bpy.data.meshes.new("solid")
    mesh.from_pydata(vertices, [], faces)
    body = bpy.data.objects.new("solid", mesh)
    bpy.context.collection.objects.link(body)
    return body


def block(center, size, rotation=(0, 0, 0)):
    bpy.ops.mesh.primitive_cube_add(size=1, location=center, rotation=rotation, scale=size)
    return bpy.context.object


def cut(body, tool):
    modifier = body.modifiers.new("cut", "BOOLEAN")
    modifier.operation, modifier.object = "DIFFERENCE", tool
    apply(body, modifier)
    bpy.data.objects.remove(tool)


def apply(body, modifier):
    select([body])
    bpy.ops.object.modifier_apply(modifier=modifier.name)


def join(bodies):
    select(bodies)
    bpy.ops.object.join()
    return bodies[0]


def select(bodies):
    """Blender's commands work on the selected objects, or on the active one only."""
    bpy.ops.object.select_all(action="DESELECT")
    for body in bodies:
        body.select_set(True)
    bpy.context.view_layer.objects.active = bodies[0]


def build(name):
    """One finished piece, by name, standing on the origin."""
    shapes = {"king": king, "queen": queen, "bishop": bishop,
              "knight": knight, "rook": rook, "pawn": pawn}
    piece = shapes[name]()
    select([piece])
    bpy.ops.object.shade_smooth_by_angle(angle=math.radians(38))  # sharper edges stay sharp
    top = max(vertex.co.z for vertex in piece.data.vertices)
    piece.scale.z = HEIGHTS[name] / top
    bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
    return piece
