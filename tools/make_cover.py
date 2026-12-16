"""Cover image for the FurFund Writeup (16:9, the crop Kaggle uses for the thumbnail). Numbers come from the real-data notebook run."""
import sys
from PIL import Image, ImageDraw, ImageFont

W, H = 1280, 720
BG, INK, MUTED, ACCENT, TILE = (250, 246, 239), (34, 34, 40), (95, 95, 105), (214, 104, 54), (255, 255, 255)
F = "/usr/share/fonts/opentype/inter/Inter-{}.otf"
font = lambda w, s: ImageFont.truetype(F.format(w), s)

im = Image.new("RGB", (W, H), BG)
d = ImageDraw.Draw(im)

# simple paw mark
cx, cy = 150, 150
d.ellipse([cx - 30, cy - 10, cx + 30, cy + 40], fill=ACCENT)
for dx, dy in [(-40, -30), (-14, -48), (14, -48), (40, -30)]:
    d.ellipse([cx + dx - 13, cy + dy - 16, cx + dx + 13, cy + dy + 16], fill=ACCENT)

d.text((225, 92), "FurFund", font=font("Bold", 76), fill=INK)
d.text((229, 182), "Helping long-stay pets get seen, funded and adopted", font=font("Medium", 30), fill=MUTED)

tiles = [("73%", "of its top-ranked pets", "really waited 100+ days"),
         ("3 of 4", "listing tips confirmed", "on similar real listings"),
         ("RM0", "running cost: the models", "run in the browser")]
tw, th, gap, top = 330, 240, 30, 320
left = (W - (3 * tw + 2 * gap)) // 2
for i, (big, l1, l2) in enumerate(tiles):
    x = left + i * (tw + gap)
    d.rounded_rectangle([x, top, x + tw, top + th], radius=22, fill=TILE, outline=(230, 222, 210), width=2)
    d.text((x + 28, top + 26), big, font=font("Bold", 72), fill=ACCENT)
    d.text((x + 28, top + 130), l1, font=font("Medium", 23), fill=INK)
    d.text((x + 28, top + 162), l2, font=font("Medium", 23), fill=INK)

d.text((W // 2, H - 34), "Results from the PetFinder.my adoption data  ·  the demo uses synthetic listings",
       font=font("Regular", 20), fill=MUTED, anchor="mm")
im.save(sys.argv[1] if len(sys.argv) > 1 else "cover.png")
