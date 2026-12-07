import json, sys
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont
out = Path(sys.argv[1])
def font(n):
    for f in ("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", "/usr/share/fonts/TTF/DejaVuSans.ttf"):
        try: return ImageFont.truetype(f, n)
        except OSError: pass
    return ImageFont.load_default(n)
F, S, B = font(22), font(16), font(30)
Q = []

def save(name, im, qs):
    im.save(out / name)
    for q, ans in qs: Q.append({"id": f"{name.split('.')[0]}:{len([x for x in Q if x['image']==name])}", "image": name, "q": q, "answers": ans})

# 1 receipt
im = Image.new("RGB", (420, 560), "white"); d = ImageDraw.Draw(im)
lines = [("CORNER GROCER", B), ("12 Wick Lane", S), ("", S), ("Oat milk 1L        2.35", F), ("Sourdough loaf     4.80", F),
         ("Apples 1.2kg       3.12", F), ("Coffee beans 250g  7.95", F), ("Eggs x6            2.60", F), ("", S),
         ("SUBTOTAL          21.82", F), ("VAT incl.          1.98", F), ("TOTAL             21.82", B), ("", S), ("Paid by card ****4417", S), ("2026-11-28 17:42", S)]
y = 20
for t, f in lines: d.text((30, y), t, fill="black", font=f); y += 34
save("receipt.png", im, [("What is the total on this receipt? Give just the amount.", ["21.82"]),
                         ("How much did the coffee beans cost?", ["7.95"]),
                         ("What are the last four digits of the card used?", ["4417"])])
# 2 bar chart
im = Image.new("RGB", (640, 420), "white"); d = ImageDraw.Draw(im)
data = [("Mon", 12), ("Tue", 19), ("Wed", 7), ("Thu", 23), ("Fri", 15)]
d.text((180, 10), "Cups of coffee sold (hundreds)", fill="black", font=F)
d.line((60, 360, 600, 360), fill="black", width=2); d.line((60, 60, 60, 360), fill="black", width=2)
for i, (lab, v) in enumerate(data):
    x = 90 + i * 100; top = 360 - v * 12
    d.rectangle((x, top, x + 60, 360), fill=(70, 110, 200)); d.text((x + 12, 368), lab, fill="black", font=S); d.text((x + 18, top - 22), str(v), fill="black", font=S)
save("bars.png", im, [("Which day sold the most coffee?", ["Thu"]), ("How many hundreds of cups were sold on Wednesday?", ["7"])])
# 3 table
im = Image.new("RGB", (620, 300), "white"); d = ImageDraw.Draw(im)
rows = [("City", "Population", "Founded"), ("Arlen", "412,000", "1204"), ("Brevik", "88,500", "1650"), ("Corso", "1,250,000", "980"), ("Dunmere", "56,200", "1871")]
for r, row in enumerate(rows):
    for c, cell in enumerate(row):
        d.rectangle((20 + c * 190, 20 + r * 50, 210 + c * 190, 70 + r * 50), outline="black")
        d.text((32 + c * 190, 32 + r * 50), cell, fill="black", font=F)
save("table.png", im, [("Which city in the table has the largest population?", ["Corso"]), ("When was Brevik founded?", ["1650"]),
                       ("Which city was founded most recently?", ["Dunmere"])])
# 4 line chart with a peak
im = Image.new("RGB", (640, 400), "white"); d = ImageDraw.Draw(im)
months = ["Jan","Feb","Mar","Apr","May","Jun","Jul","Aug","Sep","Oct","Nov","Dec"]; vals = [3,4,6,9,13,17,21,19,14,9,5,3]
d.text((200, 8), "Average temperature (°C), Velmora", fill="black", font=F)
for t in (0, 5, 10, 15, 20, 25):
    y = 350 - t * 14; d.line((50, y, 600, y), fill=(225, 225, 225)); d.text((18, y - 9), str(t), fill="black", font=S)
d.line((50, 40, 50, 350), fill="black", width=2)
pts = [(70 + i * 46, 350 - v * 14) for i, v in enumerate(vals)]
d.line(pts, fill=(200, 60, 60), width=3)
for (x, y), m in zip(pts, months): d.ellipse((x - 4, y - 4, x + 4, y + 4), fill=(200, 60, 60)); d.text((x - 14, 360), m, fill="black", font=S)
save("line.png", im, [("In which month is it warmest?", ["Jul"]), ("Roughly what is the average temperature in January, in °C?", ["3"])])
# 5 sign
im = Image.new("RGB", (600, 300), (20, 90, 40)); d = ImageDraw.Draw(im)
d.text((40, 40), "LIBRARY", fill="white", font=B); d.text((40, 100), "Open Tue–Sat 10:00–18:00", fill="white", font=F)
d.text((40, 150), "Closed Sundays and Mondays", fill="white", font=F); d.text((40, 210), "Returns box: side door, Fenn St", fill="white", font=S)
save("sign.png", im, [("On which days is the library closed?", ["Sunday", "Monday"]), ("What time does the library open?", ["10"])])
# 6 shapes count
im = Image.new("RGB", (500, 400), "white"); d = ImageDraw.Draw(im)
for (x, y) in [(60, 60), (200, 80), (350, 50), (100, 250), (300, 260)]: d.ellipse((x, y, x + 70, y + 70), fill=(230, 160, 30))
for (x, y) in [(180, 200), (380, 180), (40, 160)]: d.rectangle((x, y, x + 60, y + 60), fill=(40, 120, 200))
save("shapes.png", im, [("How many orange circles are there?", ["5"]), ("How many blue squares are there?", ["3"])])
# 7 form
im = Image.new("RGB", (620, 360), "white"); d = ImageDraw.Draw(im)
fields = [("Name:", "Ana Ferreira"), ("Date of birth:", "14/02/1991"), ("Membership no.:", "LX-30927"), ("Plan:", "Family (2 adults, 1 child)"), ("Renewal date:", "01/09/2027")]
for i, (k, v) in enumerate(fields): d.text((30, 30 + i * 60), k, fill="black", font=F); d.text((250, 30 + i * 60), v, fill=(20, 20, 140), font=F)
save("form.png", im, [("What is the membership number?", ["LX-30927"]), ("When is the membership renewed?", ["2027"])])
(out / "questions.json").write_text(json.dumps(Q, indent=1, ensure_ascii=False))
print(len(Q), "questions")
