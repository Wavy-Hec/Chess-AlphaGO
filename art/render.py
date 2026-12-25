"""Takes the pictures of the board and the pieces that the page puts together.

    conda create -n chess-art python=3.11
    conda activate chess-art
    pip install bpy==5.0.1 scikit-image   # Blender, as a Python module

    python art/render.py                  # the board, the pieces and the icon, about 20 minutes
    python art/render.py knight board5    # only some of them
    python art/render.py match            # docs/match.jpg, for the README

For the page, the camera looks down at 55 degrees and has no perspective, so nothing gets
smaller with distance. That is why one picture of each piece fits every square, and why the
page only has to put pictures next to each other. The cloth under it comes from cloth.py.
"""

import math
import os
import random
import sys

import bpy
import numpy as np
from mathutils import Vector

from pieces import HEIGHTS, block, build, solid

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PICTURES = os.path.join(ROOT, "src", "play", "frontend", "pictures")
DOCS = os.path.join(ROOT, "docs")
SQUARE = 55  # mm
THICKNESS = 16  # mm, of the board
ANGLE = 55  # degrees above the table. page.css has to know it too (--tilt is its sine).
QUALITY = 80  # of the saved files, out of 100

# The position at the end of docs/game.webp, so that the README shows the same game twice.
# White's pieces are upper case.
POSITION = {
    "a5": "r", "b5": "n", "d5": "q", "e5": "k",
    "c4": "p", "d4": "b", "e4": "p",
    "a3": "p", "e3": "p",
    "a2": "P", "b2": "P", "c2": "P",
    "b1": "R", "c1": "B", "d1": "Q", "e1": "K"}


# ---- Materials ----

def wood(dark, light, along="Z", shine=0.35, seed=0.0):
    """Timber: noise stretched out along the grain, colored from dark to light.
    Another seed gives another piece of the same timber."""
    material = bpy.data.materials.new("wood")
    nodes, link = material.node_tree.nodes, material.node_tree.links.new
    position = nodes.new("ShaderNodeTexCoord")
    stretch = nodes.new("ShaderNodeMapping")
    noise = nodes.new("ShaderNodeTexNoise")
    colors = nodes.new("ShaderNodeValToRGB")
    bump = nodes.new("ShaderNodeBump")
    surface = nodes["Principled BSDF"]

    # The growth rings of a tree: long in the direction of the grain, and thin across it.
    scale = {"X": 0.04, "Y": 0.04, "Z": 0.04}
    scale[along] = 0.018
    scale["Y" if along == "X" else "X"] = 0.3
    stretch.inputs["Scale"].default_value = list(scale.values())
    stretch.inputs["Location"].default_value = (seed, seed * 1.7, seed * 0.6)
    noise.inputs["Scale"].default_value = 1
    noise.inputs["Detail"].default_value = 7
    noise.inputs["Roughness"].default_value = 0.62
    noise.inputs["Distortion"].default_value = 0.5
    first, last = colors.color_ramp.elements
    first.position, first.color = 0.3, (*dark, 1)
    last.position, last.color = 0.7, (*light, 1)
    bump.inputs["Strength"].default_value = 0.015
    surface.inputs["Roughness"].default_value = 0.3
    surface.inputs["Coat Weight"].default_value = shine
    surface.inputs["Coat Roughness"].default_value = 0.18

    link(position.outputs["Object"], stretch.inputs["Vector"])
    link(stretch.outputs["Vector"], noise.inputs["Vector"])
    link(noise.outputs["Fac"], colors.inputs["Fac"])
    link(colors.outputs["Color"], surface.inputs["Base Color"])
    link(noise.outputs["Fac"], bump.inputs["Height"])
    link(bump.outputs["Normal"], surface.inputs["Normal"])
    return material


def boxwood():
    return wood((0.54, 0.29, 0.1), (0.74, 0.46, 0.195))


def ebony():
    return wood((0.0065, 0.0042, 0.0032), (0.024, 0.0135, 0.009), shine=0.4)


# ---- Studio ----

def studio(samples):
    """An empty scene with a window on the left, so every shadow falls to the right."""
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.cycles.samples = samples
    scene.cycles.use_denoising = True
    scene.cycles.max_bounces = 5
    scene.view_settings.look = "AgX - Medium High Contrast"

    scene.world = bpy.data.worlds.new("room")
    room = scene.world.node_tree.nodes["Background"].inputs
    room["Color"].default_value = (0.8, 0.86, 1, 1)
    room["Strength"].default_value = 0.42

    sun = add_light("SUN", (-620, 380, 1000), 3.1, (1, 0.95, 0.87))
    sun.angle = math.radians(9)  # much wider than the real sun, for soft shadows
    window = add_light("AREA", (-500, -250, 700), 2.2e6, (1, 0.97, 0.93))
    window.size = 420
    fill = add_light("AREA", (450, 500, 520), 1.1e6, (0.85, 0.92, 1))  # lifts the shadows a little
    fill.size = 300


def add_light(kind, position, power, color):
    light = bpy.data.lights.new(name=kind, type=kind)
    light.energy, light.color = power, color
    lamp = bpy.data.objects.new(kind, light)
    lamp.location = position
    # Turn it to face the middle. In Blender, lamps and cameras look along their own -Z.
    lamp.rotation_euler = (-Vector(position)).to_track_quat("-Z", "Y").to_euler()
    bpy.context.collection.objects.link(lamp)
    return light


def add_camera(angle, distance, target):
    """A camera that looks down at the target from this many degrees above the table."""
    direction = Vector((0, -math.cos(math.radians(angle)), math.sin(math.radians(angle))))
    camera = bpy.data.cameras.new("camera")
    camera.clip_end = 20000  # how far it can see
    stand = bpy.data.objects.new("camera", camera)
    stand.location = Vector(target) + direction * distance
    stand.rotation_euler = (-direction).to_track_quat("-Z", "Y").to_euler()
    bpy.context.collection.objects.link(stand)
    bpy.context.scene.camera = stand
    return camera


def photograph(name, width, resolution, target=(0, 0, 0), only=(0, 1, 0, 1)):
    """Take a picture for the page, `width` mm across and with a clear background.
    `only` is the part of the frame (left, right, bottom, top) worth working on."""
    camera = add_camera(ANGLE, 2500, target)
    camera.type = "ORTHO"  # no perspective
    camera.ortho_scale = width
    render = bpy.context.scene.render
    render.film_transparent = True
    render.use_border = True
    render.border_min_x, render.border_max_x, render.border_min_y, render.border_max_y = only
    render.image_settings.file_format = "WEBP"
    render.image_settings.color_mode = "RGBA"
    path = os.path.join(PICTURES, name)
    save(path, resolution)
    clear_haze(path)


def save(path, resolution):
    render = bpy.context.scene.render
    render.resolution_x, render.resolution_y = resolution
    render.image_settings.quality = QUALITY
    render.filepath = path
    bpy.ops.render.render(write_still=True)


def clear_haze(path):
    """A piece darkens the table very slightly all around it, which would show up as a faint
    rectangle where the picture ends. Take that last bit of shadow away."""
    picture = bpy.data.images.load(path)
    pixels = np.empty(len(picture.pixels), np.float32)
    picture.pixels.foreach_get(pixels)
    haze = 0.09
    solid = pixels[3::4]  # every fourth number: 1 is solid, 0 is clear
    pixels[3::4] = np.clip((solid - haze) / (1 - haze), 0, 1)
    picture.pixels.foreach_set(pixels)
    picture.save(quality=QUALITY)


# ---- What gets photographed ----

def add_table(height=0):
    """Invisible in the picture, except for the shadows on it. The pieces still reflect it, so
    it is the color of the board. White would make the black pieces look gray."""
    bpy.ops.mesh.primitive_plane_add(size=4000, location=(0, 0, height))
    table = bpy.context.object
    table.is_shadow_catcher = True
    table.data.materials.append(wood((0.1, 0.05, 0.025), (0.2, 0.11, 0.055), shine=0))
    return table


def add_board(size):
    """Inlaid maple and walnut in a walnut frame. The playing surface is at height 0."""
    maple = (0.64, 0.42, 0.21), (0.84, 0.62, 0.36)
    walnut = (0.135, 0.058, 0.025), (0.27, 0.125, 0.055)
    frame = (0.085, 0.034, 0.015), (0.19, 0.082, 0.035)
    rng = random.Random(4)  # gives every square its own piece of timber, the same on every run
    for file in range(size):
        for rank in range(size):
            timber = walnut if (file + rank) % 2 == 0 else maple  # a1 is dark
            veneer = wood(*timber, "Y", shine=0.25, seed=rng.random() * 90)
            x, y = (file - (size - 1) / 2) * SQUARE, (rank - (size - 1) / 2) * SQUARE
            finish(block((x, y, -2), (SQUARE - 0.25, SQUARE - 0.25, 4)), veneer, 0.15)

    # The frame is one rail made four times, each a quarter turn further on. The ends are cut at
    # 45 degrees, so that they meet in the corners.
    inside, outside = size * SQUARE / 2 + 0.3, size * SQUARE / 2 + 24
    outline = [(-outside, -outside), (outside, -outside), (inside, -inside), (-inside, -inside)]
    corners = [(x, y, z) for z in (1 - THICKNESS, 1) for x, y in outline]
    sides = [(3, 2, 1, 0), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)]
    for quarter in range(4):
        rail = solid(corners, sides)
        rail.rotation_euler.z = quarter * math.pi / 2
        finish(rail, wood(*frame, "X", seed=7 * quarter), 0.4)


def finish(body, material, rounding):
    """Give a block its wood and take the sharpness off its edges."""
    body.data.materials.append(material)
    bevel = body.modifiers.new("rounding", "BEVEL")
    bevel.width, bevel.segments = rounding, 3


def add_piece(name, timber):
    piece = build(name)
    piece.data.materials.append(timber)
    if name == "knight":
        piece.rotation_euler.z = -0.2  # shows the face and the mane best
    return piece


def photograph_match():
    """A whole game standing on the board, for the README."""
    studio(samples=64)
    cloth = add_table(height=1 - THICKNESS)
    cloth.is_shadow_catcher = False
    cloth.data.materials[0] = wood((0.045, 0.052, 0.058), (0.055, 0.062, 0.068), shine=0)
    add_board(5)
    names = {"k": "king", "q": "queen", "b": "bishop", "n": "knight", "r": "rook", "p": "pawn"}
    white, black = boxwood(), ebony()
    for square, letter in POSITION.items():
        piece = add_piece(names[letter.lower()], white if letter.isupper() else black)
        file, rank = ord(square[0]) - ord("c"), int(square[1]) - 3  # c3 is in the middle
        piece.location = (file * SQUARE, rank * SQUARE, 0)

    camera = add_camera(angle=30, distance=600, target=(6, 0, 27))
    camera.lens = 54
    bpy.context.scene.render.image_settings.file_format = "JPEG"
    save(os.path.join(DOCS, "match.jpg"), (1600, 900))


def main(wanted):
    for color, timber in (("white", boxwood), ("black", ebony)):
        for name in HEIGHTS:
            if name in wanted:
                studio(samples=48)
                add_table()
                add_piece(name, timber())
                # Three squares wide: the piece in the middle, its shadow falling to the right.
                photograph(f"{color}-{name}.webp", 3 * SQUARE, (900, 900),
                           only=(0.33, 0.9, 0.25, 0.86))

    if "icon" in wanted:
        studio(samples=48)
        add_piece("knight", boxwood())
        photograph("icon.webp", 1.1 * SQUARE, (64, 64), target=(-3, 0, 26))

    for size in (5, 8):
        if f"board{size}" in wanted:
            studio(samples=32)
            add_table(height=1 - THICKNESS)
            add_board(size)
            # One extra square all the way round, for the frame and its shadow.
            high = round(2100 * math.sin(math.radians(ANGLE)))  # less than it is wide, at an angle
            photograph(f"board{size}.webp", (size + 2) * SQUARE, (2100, high),
                       only=(0.04, 0.97, 0.02, 0.96))

    if "match" in wanted:
        photograph_match()


if __name__ == "__main__":
    main(sys.argv[1:] or [*HEIGHTS, "icon", "board5", "board8"])
