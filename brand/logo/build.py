# Generates the Bayan logo SVG files. Run: python3 build.py
import pathlib
OUT = pathlib.Path(__file__).parent
GREEN, GOLD, LIGHT, DARKBG = "#0F5E4B", "#C9A227", "#E6F2EE", "#0B1F1A"
SW = 14  # lettering stroke width

def mark(c, x=0, y=0):
    # three rising bars + gold forecast dot, drawn in a 120x120 box
    return (f'<g transform="translate({x} {y})">'
            f'<rect x="14" y="68" width="22" height="40" rx="6" fill="{c}"/>'
            f'<rect x="46" y="50" width="22" height="58" rx="6" fill="{c}"/>'
            f'<rect x="78" y="32" width="22" height="76" rx="6" fill="{c}"/>'
            f'<circle cx="89" cy="14" r="9" fill="{GOLD}"/></g>')

def word(c, x=0, y=0):
    # custom geometric Kufi lettering of "بيان", box ~ 30..215 x 30..134
    s = f'fill="none" stroke="{c}" stroke-width="{SW}" stroke-linecap="round" stroke-linejoin="round"'
    return (f'<g transform="translate({x} {y})">'
            f'<path {s} d="M200 76 V100 H128 V40"/>'          # ba tooth, baseline, alif
            f'<path {s} d="M164 76 V100"/>'                   # ya tooth
            f'<path {s} d="M96 64 V82 Q96 104 74 104 H62 Q40 104 40 82 V64"/>'  # nun bowl
            f'<circle cx="205" cy="126" r="7" fill="{c}"/>'   # ba dot
            f'<circle cx="156" cy="126" r="7" fill="{c}"/>'   # ya dots
            f'<circle cx="172" cy="126" r="7" fill="{c}"/>'
            f'<circle cx="68" cy="42" r="9" fill="{GOLD}"/></g>')  # nun dot = forecast

def svg(w, h, body, bg=None, rx=0, title="بيان"):
    b = f'<rect width="{w}" height="{h}" rx="{rx}" fill="{bg}"/>' if bg else ""
    return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}" '
            f'role="img"><title>{title}</title>{b}{body}</svg>\n')

files = {
    "bayan-mark.svg": svg(120, 120, mark(GREEN)),
    "bayan-wordmark.svg": svg(240, 160, word(GREEN, 0, 0)),
    # RTL lockup: mark on the right, wordmark on the left
    "bayan-logo-horizontal.svg": svg(400, 150, word(GREEN, 0, 8) + mark(GREEN, 260, 8)),
    "bayan-logo-horizontal-dark.svg": svg(400, 150, word(LIGHT, 0, 8) + mark(LIGHT, 260, 8), bg=DARKBG),
    "bayan-logo-stacked.svg": svg(240, 262, mark(GREEN, 63, 10) + word(GREEN, -2, 112)),
    "bayan-app-icon.svg": svg(1024, 1024, f'<g transform="translate(192 192) scale(5.333)">{mark("#FFFFFF")}</g>', bg=GREEN, rx=224),
}
for name, data in files.items():
    (OUT / name).write_text(data, encoding="utf-8")
print("\n".join(files))
