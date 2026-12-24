"""Takes the pictures of the board and the pieces that the page puts together.

    conda create -n chess-art python=3.11
    conda activate chess-art
    pip install bpy==5.0.1 scikit-image   # Blender, as a Python module

    python art/render.py                  # every picture the page uses, about 20 minutes
    python art/render.py knight board5    # only some of them
    python art/render.py match            # the picture in the README

The camera looks down at 55 degrees from far away with a very long lens, so nothing gets
smaller with distance. That is why one picture of each piece fits every square, and why
the page only has to put pictures next to each other.
"""

import math
import os
import random
import sys

import bpy
import numpy as np
from mathutils import Vector

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pieces import HEIGHTS, block, build  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
PICTURES = os.path.join(HERE, "..", "src", "play", "frontend", "pictures")
DOCS = os.path.join(HERE, "..", "docs")
SQUARE = 55  # mm
ANGLE = 55  # degrees above the table
# A position from a real game against the network, for the README.
LATER = {"b1": "R", "c1": "B", "d1": "Q", "e1": "K", "a2": "P", "b2": "P", "c2": "P", "a5": "r", "b5": "n", "d5": "q",
         "e5": "k", "d4": "b", "a3": "p", "c4": "p", "e4": "p", "e3": "p"}


# ---- Materials ---------------------------------------------------------------------------

def wood(dark, light, along="Z", shine=0.35, seed=0.0):
    """Timber: noise stretched out along the grain, coloured from dark to light."""
    material = bpy.data.materials.new("wood")
    material.use_nodes = True
    nodes, link = material.node_tree.nodes, material.node_tree.links.new
    place, stretch = nodes.new("ShaderNodeTexCoord"), nodes.new("ShaderNodeMapping")
    noise, colours, bump = nodes.new("ShaderNodeTexNoise"), nodes.new("ShaderNodeValToRGB"), nodes.new("ShaderNodeBump")
    surface = nodes["Principled BSDF"]

    stretch.inputs["Scale"].default_value = [0.018 if axis == along else 0.22 for axis in "XYZ"]
    stretch.inputs["Location"].default_value = (seed, seed * 1.7, seed * 0.6)
    noise.inputs["Scale"].default_value = 1
    noise.inputs["Detail"].default_value = 7
    noise.inputs["Roughness"].default_value = 0.62
    noise.inputs["Distortion"].default_value = 0.5
    for stop, (position, colour) in zip(colours.color_ramp.elements, [(0.3, dark), (0.7, light)]):
        stop.position, stop.color = position, (*colour, 1)
    bump.inputs["Strength"].default_value = 0.015
    surface.inputs["Roughness"].default_value = 0.3
    surface.inputs["Coat Weight"].default_value = shine
    surface.inputs["Coat Roughness"].default_value = 0.18

    link(place.outputs["Object"], stretch.inputs["Vector"])
    link(stretch.outputs["Vector"], noise.inputs["Vector"])
    link(noise.outputs["Fac"], colours.inputs["Fac"])
    link(colours.outputs["Color"], surface.inputs["Base Color"])
    link(noise.outputs["Fac"], bump.inputs["Height"])
    link(bump.outputs["Normal"], surface.inputs["Normal"])
    return material


def boxwood():
    return wood((0.47, 0.235, 0.075), (0.74, 0.46, 0.195))


def ebony():
    return wood((0.0065, 0.0042, 0.0032), (0.024, 0.0135, 0.009), shine=0.4)


# ---- Studio ------------------------------------------------------------------------------

def studio(samples):
    """An empty scene with a window on the left, so every shadow falls to the right."""
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.cycles.samples, scene.cycles.use_denoising, scene.cycles.max_bounces = samples, True, 5
    scene.render.film_transparent = True
    scene.view_settings.look = "AgX - Medium High Contrast"

    scene.world = bpy.data.worlds.new("room")
    scene.world.use_nodes = True
    room = scene.world.node_tree.nodes["Background"].inputs
    room["Color"].default_value, room["Strength"].default_value = (0.8, 0.86, 1, 1), 0.42

    sun = add_light("SUN", (-620, 380, 1000), 3.1, (1, 0.95, 0.87))
    sun.angle = math.radians(9)  # a big soft sun
    add_light("AREA", (-500, -250, 700), 2.2e6, (1, 0.97, 0.93)).size = 420
    add_light("AREA", (450, 500, 520), 1.1e6, (0.85, 0.92, 1)).size = 300


def add_light(kind, position, power, colour):
    light = bpy.data.lights.new(kind, kind)
    light.energy, light.color = power, colour
    lamp = bpy.data.objects.new(kind, light)
    lamp.location = position
    # Turn it to face the middle. In Blender, lamps and cameras look along their own -Z.
    lamp.rotation_euler = (-Vector(position)).to_track_quat("-Z", "Y").to_euler()
    bpy.context.collection.objects.link(lamp)
    return light


def table():
    """Invisible in the picture, except for the shadows on it. The pieces still reflect it, so
    it is the colour of the board. White would make the black pieces look grey."""
    bpy.ops.mesh.primitive_plane_add(size=4000)
    surface = bpy.context.object
    surface.is_shadow_catcher = True
    surface.data.materials.append(wood((0.1, 0.05, 0.025), (0.2, 0.11, 0.055), shine=0))
    return surface


def photograph(path, width_mm, height_mm, pixels, angle=ANGLE, lens=None, target=(0, 0, 0), distance=2500,
               only=(0, 1, 0, 1)):
    """Save a picture. `only` is the part of the frame (left, right, bottom, top) worth working on."""
    scene = bpy.context.scene
    camera = bpy.data.cameras.new("camera")
    camera.clip_end = 20000
    if lens:  # an ordinary camera, where the width and height only give the picture's shape
        camera.lens = lens
    else:  # no perspective, so nothing gets smaller with distance
        camera.type, camera.ortho_scale = "ORTHO", max(width_mm, height_mm)
    direction = Vector((0, -math.cos(math.radians(angle)), math.sin(math.radians(angle))))
    stand = bpy.data.objects.new("camera", camera)
    stand.location = Vector(target) + direction * distance
    stand.rotation_euler = (-direction).to_track_quat("-Z", "Y").to_euler()
    bpy.context.collection.objects.link(stand)
    scene.camera = stand
    scene.render.resolution_x, scene.render.resolution_y = pixels, round(pixels * height_mm / width_mm)
    scene.render.use_border = True
    scene.render.border_min_x, scene.render.border_max_x, scene.render.border_min_y, scene.render.border_max_y = only
    scene.render.image_settings.file_format = "JPEG" if path.endswith(".jpg") else "WEBP"
    scene.render.image_settings.color_mode = "RGB" if path.endswith(".jpg") else "RGBA"
    scene.render.image_settings.quality = 88
    scene.render.filepath = os.path.abspath(path)
    bpy.ops.render.render(write_still=True)
    if path.endswith(".webp"):
        clear_haze(scene.render.filepath)


def clear_haze(path):
    """A piece darkens the table very slightly all around it, which would show up as a faint
    rectangle where the picture ends. Take that last bit of shadow away."""
    picture = bpy.data.images.load(path)
    pixels = np.empty(len(picture.pixels), np.float32)
    picture.pixels.foreach_get(pixels)
    solid = pixels[3::4]  # every fourth number: 1 is solid, 0 is clear
    pixels[3::4] = np.clip((solid - 0.09) / (1 - 0.09), 0, 1)
    picture.pixels.foreach_set(pixels)
    picture.save(quality=88)


# ---- What gets photographed ---------------------------------------------------------------

def board(size):
    """Inlaid maple and walnut in a walnut frame. The playing surface is at height 0."""
    pick = random.Random(4)
    for file in range(size):
        for rank in range(size):
            dark = (file + rank) % 2 == 0  # a1 is dark
            veneer = (wood((0.135, 0.058, 0.025), (0.27, 0.125, 0.055), "Y", 0.25, pick.random() * 90) if dark
                      else wood((0.64, 0.42, 0.21), (0.84, 0.62, 0.36), "Y", 0.25, pick.random() * 90))
            finish(block(((file - (size - 1) / 2) * SQUARE, (rank - (size - 1) / 2) * SQUARE, -2),
                         (SQUARE - 0.25, SQUARE - 0.25, 4)), veneer, 0.15)
    half, rim = size * SQUARE / 2, 24
    walnut = (0.085, 0.034, 0.015), (0.19, 0.082, 0.035)
    for side in (-1, 1):
        finish(block((0, side * (half + rim / 2 + 0.3), -3), (2 * half + 2 * rim, rim, 8)), wood(*walnut, "X", seed=7), 1.6)
        finish(block((side * (half + rim / 2 + 0.3), 0, -3), (rim, 2 * half, 8)), wood(*walnut, "Y", seed=9), 1.6)


def finish(thing, material, rounding):
    """Give a block its wood and take the sharpness off its edges."""
    thing.data.materials.append(material)
    bevel = thing.modifiers.new("rounding", "BEVEL")
    bevel.width, bevel.segments = rounding, 3


def piece(name, timber):
    thing = build(name)
    thing.data.materials.append(timber)
    if name == "knight":
        thing.rotation_euler.z = -0.2  # shows the face and the mane best
    return thing


def match(position):
    """A whole game standing on the board, for the picture in the README."""
    board(5)
    names = {"k": "king", "q": "queen", "b": "bishop", "n": "knight", "r": "rook", "p": "pawn"}
    timber = {True: boxwood(), False: ebony()}
    made = {}
    for square, letter in position.items():
        if letter in made:
            thing = made[letter].copy()
            bpy.context.collection.objects.link(thing)
        else:
            thing = made[letter] = piece(names[letter.lower()], timber[letter.isupper()])
        thing.location = ((ord(square[0]) - ord("c")) * SQUARE, (int(square[1]) - 3) * SQUARE, 0)


def main(wanted):
    for colour, timber in (("white", boxwood), ("black", ebony)):
        for name in HEIGHTS:
            if not wanted or name in wanted:
                studio(samples=48)
                table()
                piece(name, timber())
                # Three squares wide with the piece in the middle, and its shadow falling to the right.
                photograph(f"{PICTURES}/{colour}-{name}.webp", 3 * SQUARE, 3 * SQUARE, 900, only=(0.33, 0.9, 0.3, 0.86))

    if not wanted or "icon" in wanted:
        studio(samples=48)
        piece("knight", boxwood())
        photograph(f"{PICTURES}/icon.webp", 1.1 * SQUARE, 1.1 * SQUARE, 64, target=(-3, 0, 26))

    for size in (5, 8):
        if not wanted or f"board{size}" in wanted:
            studio(samples=32)
            table().location.z = -7
            board(size)
            wide = (size + 2) * SQUARE  # one extra square all the way round, for the frame and its shadow
            photograph(f"{PICTURES}/board{size}.webp", wide, wide * math.sin(math.radians(ANGLE)), 1600, only=(0.04, 0.97, 0.02, 0.96))

    if "match" in wanted:
        studio(samples=64)
        bpy.context.scene.render.film_transparent = False
        cloth = table()
        cloth.is_shadow_catcher, cloth.location.z = False, -7
        cloth.data.materials[0] = wood((0.045, 0.052, 0.058), (0.055, 0.062, 0.068), shine=0)
        match(LATER)
        photograph(f"{DOCS}/match.jpg", 16, 9, 1600, angle=30, lens=54, target=(6, 0, 27), distance=600)


if __name__ == "__main__":
    main(sys.argv[1:])
