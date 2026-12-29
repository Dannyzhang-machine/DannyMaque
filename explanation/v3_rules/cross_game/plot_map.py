"""Standalone RGB PNG plot writer using numpy and the standard library."""
import struct
import zlib
import numpy as np

# Five-column bitmap alphabet for portable labels on headless hosts.
GLYPHS = dict(zip("ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789.-= /():",
    ("7e1111117e 7f49494936 3e41414122 7f4141221c 7f49494941 7f09090901 "
     "3e4149497a 7f0808087f 00417f4100 2040413f01 7f08142241 7f40404040 "
     "7f020c027f 7f0408107f 3e4141413e 7f09090906 3e4151215e 7f09192946 "
     "4649494931 01017f0101 3f4040403f 1f2040201f 7f2018207f 6314081463 "
     "0304780403 6151494543 3e5149453e 00427f4000 4261514946 2141454b31 "
     "1814127f10 2745454539 3c4a494930 0171090503 3649494936 064949291e "
     "0060600000 0808080808 1414141414 0000000000 2010080402 001c224100 "
     "0041221c00 0036360000").split()))


def draw(path, games, smoke=False):
    width, height = 1040, 600
    canvas = np.full((height, width, 3), 255, dtype=np.uint8)
    ink, grid = (35, 45, 55), (225, 230, 236)
    palette = [(17,99,158), (201,83,22), (25,121,80), (143,56,131),
               (104,76,46), (18,139,155), (98,94,160), (173,125,16),
               (38,45,50), (196,56,62)]
    def label(x, y, msg, color=ink, scale=2):
        for char in msg.upper():
            glyph = bytes.fromhex(GLYPHS.get(char, GLYPHS[" "]))
            for c, bits in enumerate(glyph):
                for r in range(7):
                    if bits & (1 << r):
                        canvas[y+r*scale:y+(r+1)*scale, x+c*scale:x+(c+1)*scale] = color
            x += 6*scale

    def line(x, y, xx, yy, col, radius=1):
        steps = max(abs(xx-x), abs(yy-y), 1) + 1
        xs = np.rint(np.linspace(x, xx, steps)).astype(int)
        ys = np.rint(np.linspace(y, yy, steps)).astype(int)
        for dx in range(-radius, radius+1):
            for dy in range(-radius, radius+1):
                canvas[ys+dy, xs+dx] = col

    def xy(x, y):
        return round(80+615*x), round(495-400*y)
    label(70, 28, ("SMOKE / " if smoke else "")+"RANK INTERACTION AND OUTCOME NOISE", scale=3)
    label(80, 67, "INTERACTION SHARE")
    label(250, 550, "OUTCOME NOISE SHARE")
    for tick in range(6):
        val = tick/5
        x, y = xy(val, val)
        line(x, 95, x, 495, grid, 0)
        line(80, y, 695, y, grid, 0)
        label(x-17, 509, f"{val:.1f}")
        label(26, y-7, f"{val:.1f}")
    label(738, 99, "K = 1 / 4 / 16 / 64")
    label(738, 126, "LARGER DOT = LARGER K", scale=1)
    for index, (name, data) in enumerate(games.items()):
        color = palette[index % len(palette)]
        points = []
        for k, dial in data["dial"].items():
            if dial.get("linear") is not None and dial.get("noise_share") is not None:
                points.append((int(k), *xy(dial["noise_share"], dial["linear"])))
        if points:
            for (_, x, y), (_, xx, yy) in zip(points, points[1:]):
                line(x, y, xx, yy, color)
            for k, x, y in points:
                radius = {1:3, 4:4, 16:5, 64:6}[k]
                for dy in range(-radius, radius+1):
                    dx = int((radius*radius-dy*dy)**0.5)
                    canvas[y+dy, x-dx:x+dx+1] = color
            line(740, 176+35*index, 765, 176+35*index, color)
            label(779, 169+35*index, name)
    def chunk(kind, payload):
        return (struct.pack(">I", len(payload)) + kind + payload
                + struct.pack(">I", zlib.crc32(kind+payload)))
    header = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    rows = b"".join(b"\0"+row.tobytes() for row in canvas)
    path.write_bytes(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header)
                     + chunk(b"IDAT", zlib.compress(rows, 8)) + chunk(b"IEND", b""))
