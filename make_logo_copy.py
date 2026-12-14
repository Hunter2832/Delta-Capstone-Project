import sys, base64, io
from PIL import Image

built, logo_dir, out_path = sys.argv[1], sys.argv[2], sys.argv[3]
def data_uri(name, height):
    im = Image.open(f"{logo_dir}\\{name}")
    w = round(im.width * height / im.height)
    buf = io.BytesIO(); im.resize((w, height), Image.LANCZOS).save(buf, "PNG", optimize=True)
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()

gt, delta = data_uri("gt.png", 120), data_uri("delta.png", 60)
old = '<div class="eyebrow">Georgia Tech QCF × Delta Air Lines</div>'
new = f'''<style>
  header.top .brand {{ display: inline-flex; flex-wrap: wrap; align-items: center; gap: 10px 16px; background: #ffffff; border-radius: 12px; padding: 10px 18px; margin-bottom: 14px; box-shadow: 0 4px 14px rgba(0,0,0,.18); }}
  header.top .brand img {{ display: block; width: auto; }}
  header.top .brand .lg-gt {{ height: 40px; }}
  header.top .brand .lg-delta {{ height: 20px; }}
  header.top .brand .qcf {{ font-family: var(--font-display); font-weight: 700; font-size: 16px; color: #0f2a4a; letter-spacing: .04em; margin-left: -6px; }}
  header.top .brand .x {{ color: #6b7480; font-size: 22px; line-height: 1; font-weight: 400; }}
  @media (max-width: 560px) {{ header.top .brand .lg-gt {{ height: 32px; }} header.top .brand .lg-delta {{ height: 16px; }} }}
</style>
      <div class="brand" role="img" aria-label="Georgia Tech QCF × Delta Air Lines"><img class="lg-gt" src="{gt}" alt=""><span class="qcf">QCF</span><span class="x" aria-hidden="true">×</span><img class="lg-delta" src="{delta}" alt=""></div>'''
html = open(built, encoding="utf-8").read()
assert html.count(old) == 1, "header marker not found"
html = html.replace(old, new)
if not html.lstrip().lower().startswith("<!doctype"):
    html = '<!doctype html><html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"></head><body>' + html + "</body></html>"
open(out_path, "w", encoding="utf-8").write(html)
print("written", out_path, len(html) // 1024, "KB")
