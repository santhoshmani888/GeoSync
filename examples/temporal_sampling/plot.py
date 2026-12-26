"""Small deterministic SVG renderer for the fixed synthetic demo."""
from xml.sax.saxutils import escape

INK, TEAL, RUST, PURPLE = "#172f48", "#007769", "#b54727", "#6651ba"


def draw(path, data):
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1040 570" width="1040" height="570">',
           '<rect width="1040" height="570" fill="#f6f9fc"/>']

    def label(x, y, text, size=17, color=INK, weight=400, anchor="start"):
        svg.append(f'<text x="{x}" y="{y}" fill="{color}" font-family="DejaVu Sans" '
                   f'font-size="{size}" font-weight="{weight}" text-anchor="{anchor}">'
                   f'{escape(text)}</text>')

    label(36, 36, "GEOSYNC    /    SYNTHETIC EXAMPLE", 15, TEAL, 700)
    label(36, 79, "One frame changes the preferred sequence", 31, INK, 700)
    label(36, 120, "Lip aperture", 18, INK, 700)
    for i, (key, name, color) in enumerate([("original", "Original", TEAL),
                                            ("edited", "Edited", RUST),
                                            ("delayed_target", "Delayed target", PURPLE)]):
        points = " ".join(f"{70+(k-6)*90},{254-130*data[key][k]}" for k in range(6, 17))
        dash = ["", 'stroke-dasharray="10 6"', 'stroke-dasharray="3 6"'][i]
        svg.append(f'<polyline points="{points}" fill="none" stroke="{color}" stroke-width="4" {dash}/>')
        label(482+155*i, 120, name, 17, color, 700)
    for k in range(6, 17):
        label(70+(k-6)*90, 281, str(k), 15, anchor="middle")
    label(520, 306, "Frame index around the closure", 16, anchor="middle")
    for group, (key, title) in enumerate([("delayed", "Delayed · center weighted"),
                                            ("uniform", "Delayed · uniform"),
                                            ("aligned", "Aligned · center weighted")]):
        left = 20 + group*338
        label(left+163, 351, title, 18, INK, 700, "middle")
        svg.append(f'<path d="M{left+16} 424h298" stroke="#9aaaba"/>')
        for i, v in enumerate(data["results"][key]["phase_means"]):
            x = left+46+i*59
            h = v*2900
            color = TEAL if v > 0 else RUST
            svg.append(f'<rect x="{x-18}" y="{min(424,424-h)}" width="36" height="{abs(h)}" fill="{color}"/>')
            label(x, 414-h if h>0 else 442-h, f"{v*1000:+.2f}", 14, color, 700, "middle")
            label(x, 499, f"P{i}", 15, anchor="middle")
    label(520, 546, "Phase mean × 1,000   /   Positive favors the original. Negative favors the edit.", 17, anchor="middle")
    path.write_text("\n".join(svg+["</svg>"])+"\n", encoding="utf-8")
