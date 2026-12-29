"""Inline the prototype's data into the page.

Usage: python web/build.py [data_json] [template] [out_html]
"""
import re
import sys
from pathlib import Path

here = Path(__file__).parent
data = Path(sys.argv[1]) if len(sys.argv) > 1 else here / "demo_v4.json"
template = Path(sys.argv[2]) if len(sys.argv) > 2 else here / "template.html"
out = Path(sys.argv[3]) if len(sys.argv) > 3 else here / "index.html"

html = template.read_text().replace("/*TRAVEL*/", (here / "travel.js").read_text(), 1)
payload = data.read_text().replace("</", "<\\/")
html, n = re.subn(r"const DATA = .*?;\n", lambda m: "const DATA = " + payload + ";\n", html, count=1, flags=re.S)
assert n == 1, "data marker not found in template"
# the published file is a whole document: the template holds only what goes inside it
HEAD = ('<!doctype html><html lang="en-GB"><head><meta charset=utf8><meta name=viewport content="width=device-width,initial-scale=1,viewport-fit=cover"><style>'
        ':root{color-scheme:light;box-sizing:border-box;padding-top:env(safe-area-inset-top,0px);padding-bottom:env(safe-area-inset-bottom,0px)}'
        'html{scroll-padding-top:env(safe-area-inset-top,0px)}body{margin:0;padding:0;font:14px -apple-system,BlinkMacSystemFont,sans-serif;background:#fff;color:#000}'
        'img{max-width:100%}[hidden]:not([hidden=until-found i]){display:none!important}</style></head><body>\n')
if not html.lstrip().lower().startswith("<!doctype"):
    html = HEAD + html + "\n</body></html>\n"
out.write_text(html)
print(f"wrote {out} ({out.stat().st_size / 1024:.0f} KB)")
