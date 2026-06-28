"""
Minimal software renderer (reference demo) for CyGlobsGL.

- Creates a single indexed triangle.
- Applies a small model transform derived from DirectivePackets.
- Runs a tiny pipeline: vertex transform -> viewport -> barycentric rasterization -> depth test -> PNG export.

This is intentionally small and readable rather than highly optimized.
Requires Pillow (PIL) for image export.
"""

from cyglobsgl.directives import Opcode, Directive, DirectivePacket
from math import cos, sin, pi
from PIL import Image
import struct


# Small 4x4 matrix helpers (row-major lists of lists)
def mat_identity():
    return [[1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0]]


def mat_mul(a, b):
    # multiply 4x4 matrices
    out = [[0.0]*4 for _ in range(4)]
    for i in range(4):
        for j in range(4):
            s = 0.0
            for k in range(4):
                s += a[i][k] * b[k][j]
            out[i][j] = s
    return out


def mat_translate(tx, ty, tz):
    m = mat_identity()
    m[0][3] = tx
    m[1][3] = ty
    m[2][3] = tz
    return m


def mat_scale(sx, sy, sz):
    m = mat_identity()
    m[0][0] = sx
    m[1][1] = sy
    m[2][2] = sz
    return m


def mat_rotate_z(theta_rad):
    c = cos(theta_rad)
    s = sin(theta_rad)
    m = mat_identity()
    m[0][0] = c
    m[0][1] = -s
    m[1][0] = s
    m[1][1] = c
    return m


def transform_point(mat, x, y, z, w=1.0):
    rx = mat[0][0]*x + mat[0][1]*y + mat[0][2]*z + mat[0][3]*w
    ry = mat[1][0]*x + mat[1][1]*y + mat[1][2]*z + mat[1][3]*w
    rz = mat[2][0]*x + mat[2][1]*y + mat[2][2]*z + mat[2][3]*w
    rw = mat[3][0]*x + mat[3][1]*y + mat[3][2]*z + mat[3][3]*w
    return (rx, ry, rz, rw)


# Very small pipeline classes
class Vertex:
    def __init__(self, x, y, z, color=(255, 0, 0, 255)):
        self.pos = (x, y, z)
        self.color = color


class Mesh:
    def __init__(self, vertices, indices):
        self.vertices = vertices
        self.indices = indices  # list of triples


# Directive -> model transform (small mapping)
def directive_to_model_matrix(directive):
    op = directive.opcode
    if op == Opcode.SORT:
        # No transform for Sort in this minimal demo
        return mat_identity()
    elif op == Opcode.TRANSLATE:
        return mat_translate(directive.x, directive.y, directive.z)
    elif op == Opcode.ROTATE:
        # Interpret z as radians for a simple Z-rotation
        return mat_rotate_z(directive.z)
    elif op == Opcode.SCALE:
        # Constrain radius as readme mentions default radius; we simply clamp to a positive number
        sx = directive.x
        sy = directive.y
        sz = directive.z
        return mat_scale(sx, sy, sz)
    else:
        return mat_identity()


# Tiny viewport and rasterizer
def ndc_to_screen(ndc_x, ndc_y, width, height):
    # NDC x,y in [-1,1]; map to pixel centers
    sx = (ndc_x * 0.5 + 0.5) * (width - 1)
    sy = (1.0 - (ndc_y * 0.5 + 0.5)) * (height - 1)  # flip Y for image coordinates
    return int(round(sx)), int(round(sy))


def edge_function(ax, ay, bx, by, cx, cy):
    return (cx - ax) * (by - ay) - (cy - ay) * (bx - ax)


def rasterize_triangle(p0, c0, p1, c1, p2, c2, color0, color1, color2, z0, z1, z2, image, depth_buffer):
    width, height = image.size
    # bounding box
    min_x = max(min(p0[0], p1[0], p2[0]), 0)
    max_x = min(max(p0[0], p1[0], p2[0]), width - 1)
    min_y = max(min(p0[1], p1[1], p2[1]), 0)
    max_y = min(max(p0[1], p1[1], p2[1]), height - 1)

    area = edge_function(p0[0], p0[1], p1[0], p1[1], p2[0], p2[1])
    if area == 0:
        return  # degenerate

    px = image.load()
    for y in range(int(min_y), int(max_y) + 1):
        for x in range(int(min_x), int(max_x) + 1):
            w0 = edge_function(p1[0], p1[1], p2[0], p2[1], x + 0.5, y + 0.5)
            w1 = edge_function(p2[0], p2[1], p0[0], p0[1], x + 0.5, y + 0.5)
            w2 = edge_function(p0[0], p0[1], p1[0], p1[1], x + 0.5, y + 0.5)
            # If all have same sign as area, inside triangle
            if (w0 >= 0 and w1 >= 0 and w2 >= 0) or (w0 <= 0 and w1 <= 0 and w2 <= 0):
                # barycentric coords
                alpha = w0 / area
                beta = w1 / area
                gamma = w2 / area
                # depth interpolation
                z = alpha * z0 + beta * z1 + gamma * z2
                idx = y * width + x
                if z < depth_buffer[idx]:
                    # simple color interpolation (per-component)
                    r = int(alpha * color0[0] + beta * color1[0] + gamma * color2[0])
                    g = int(alpha * color0[1] + beta * color1[1] + gamma * color2[1])
                    b = int(alpha * color0[2] + beta * color1[2] + gamma * color2[2])
                    a = int(alpha * color0[3] + beta * color1[3] + gamma * color2[3])
                    px[x, y] = (r, g, b, a)
                    depth_buffer[idx] = z


def render(mesh: Mesh, model_mat, width=320, height=240, filename="render_output.png"):
    # Very simple projection: orthographic projection for clarity (no perspective)
    # vertices -> clip space (we use x,y,z,1 then NDC by dividing w)
    transformed = []
    for v in mesh.vertices:
        x, y, z = v.pos
        rx, ry, rz, rw = transform_point(model_mat, x, y, z, 1.0)
        # For this demo, treat rw as 1.0 (no perspective projection). Convert to NDC by identity.
        ndc_x = rx
        ndc_y = ry
        ndc_z = rz
        sx, sy = ndc_to_screen(ndc_x, ndc_y, width, height)
        transformed.append(((sx, sy), v.color, ndc_z))

    # create image + depth buffer
    img = Image.new("RGBA", (width, height), (0, 0, 0, 255))
    depth_buffer = [float("inf")] * (width * height)

    # assemble triangles
    for tri in mesh.indices:
        i0, i1, i2 = tri
        p0, c0, z0 = transformed[i0]
        p1, c1, z1 = transformed[i1]
        p2, c2, z2 = transformed[i2]
        rasterize_triangle(p0, c0, p1, c1, p2, c2, c0, c1, c2, z0, z1, z2, img, depth_buffer)

    img.save(filename)
    print(f"Wrote {filename}")


def demo_scene():
    # simple triangle in normalized device coordinates [-1,1]
    v0 = Vertex(-0.6, -0.5, 0.5, (255, 64, 64, 255))
    v1 = Vertex(0.6, -0.5, 0.5, (64, 255, 64, 255))
    v2 = Vertex(0.0, 0.6, 0.5, (64, 64, 255, 255))
    mesh = Mesh([v0, v1, v2], [(0, 1, 2)])

    # Compose a few DirectivePackets like the README example
    # Scale by 0.62 (typical radius)
    scale_dir = Directive(Opcode.SCALE, object_id=7, x=0.62, y=0.62, z=0.62)
    scale_pkt = DirectivePacket(scale_dir)
    # Rotate by 30 degrees around Z (store in z)
    rot_dir = Directive(Opcode.ROTATE, object_id=7, x=0.0, y=0.0, z=30.0 * (pi / 180.0))
    rot_pkt = DirectivePacket(rot_dir)
    # Translate slightly
    trans_dir = Directive(Opcode.TRANSLATE, object_id=7, x=0.0, y=0.0, z=0.0)
    trans_pkt = DirectivePacket(trans_dir)

    # pack/unpack demonstration (safe hex inspect)
    raw_scale = scale_pkt.pack()
    print("Scale packet hex:", raw_scale.hex())
    restored_scale = DirectivePacket.unpack(raw_scale)
    print("Restored:", restored_scale.directive)

    # Build model matrix: translate * rotate * scale (note multiplication order)
    model = mat_identity()
    # apply scale
    model = mat_mul(directive_to_model_matrix(restored_scale.directive), model)
    # apply rotate
    model = mat_mul(directive_to_model_matrix(rot_pkt.directive), model)
    # apply translate
    model = mat_mul(directive_to_model_matrix(trans_pkt.directive), model)

    render(mesh, model, width=640, height=480, filename="render_output.png")


if __name__ == "__main__":
    demo_scene()
