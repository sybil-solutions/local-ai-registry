# A 640x360 test card (and a 1920x1080 upscale of it): a red circle, a blue square and the number 4729 in large black type.
from PIL import Image, ImageDraw, ImageFont
im = Image.new("RGB", (640, 360), "white"); d = ImageDraw.Draw(im)
d.ellipse((40, 60, 220, 240), fill=(220, 30, 30)); d.rectangle((420, 60, 600, 240), fill=(30, 60, 220))
try: f = ImageFont.truetype("/usr/share/fonts/google-noto/NotoSans-Bold.ttf", 96)
except OSError: f = ImageFont.load_default(size=96)
d.text((235, 240), "4729", fill="black", font=f)
im.save("test-card.png"); im.resize((1920, 1080), Image.LANCZOS).save("test-card-1080p.png")
