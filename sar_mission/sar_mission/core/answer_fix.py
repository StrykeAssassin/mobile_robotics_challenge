"""Last fixes to the answer positions before they are written (arena frame, metres).

10 Dec: the localizer's drift put cards outside the court (x = -18 cm, 649-656 cm on a 638 cm wall);
the judges can only score positions on the court. The cards stand on the pieces, whose positions were
measured: a card near a piece is put onto it.
"""
import math


def clamp_to_court(ax, ay, size_x, size_y, margin=0.02):
    """Arena position pulled onto the court (margin m inside the walls)."""
    return (min(max(float(ax), margin), float(size_x) - margin),
            min(max(float(ay), margin), float(size_y) - margin))


def piece_outline_point(ax, ay, piece):
    """Nearest point on a piece's outline (course file obstacle, arena frame, yaw in radians) and the
    distance to it (0 if (ax, ay) is inside the piece). Cones are circles of diameter sx; boxes are
    rectangles sx x sy turned by yaw."""
    px, py = float(piece['x']), float(piece['y'])
    if piece.get('type') == 'cone':
        r = 0.5 * float(piece['sx'])
        dx, dy = ax - px, ay - py
        d = math.hypot(dx, dy)
        if d < 1e-9:
            return (px + r, py), 0.0
        return (px + dx * r / d, py + dy * r / d), max(d - r, 0.0)
    c, s = math.cos(piece.get('yaw', 0.0)), math.sin(piece.get('yaw', 0.0))
    dx, dy = ax - px, ay - py
    lx, ly = c * dx + s * dy, -s * dx + c * dy            # in the box's own frame
    hx, hy = 0.5 * float(piece['sx']), 0.5 * float(piece['sy'])
    if abs(lx) <= hx and abs(ly) <= hy:                    # inside: out through the nearest side
        if hx - abs(lx) < hy - abs(ly):
            qx, qy = math.copysign(hx, lx if lx else 1.0), ly
        else:
            qx, qy = lx, math.copysign(hy, ly if ly else 1.0)
        dist = 0.0
    else:
        qx, qy = min(max(lx, -hx), hx), min(max(ly, -hy), hy)
        dist = math.hypot(lx - qx, ly - qy)
    return (px + c * qx - s * qy, py + s * qx + c * qy), dist


def snap_to_piece(ax, ay, pieces, max_dist=0.8):
    """Cards stand on the pieces (boxes, cones): a card within max_dist m of a piece goes onto the nearest
    point of that piece's outline, which takes out most of the localizer's drift. Further away it is
    left where it is (the nearest piece may not be its piece). Returns ((x, y), index of the piece or None)."""
    best = None
    for i, p in enumerate(pieces or []):
        q, d = piece_outline_point(ax, ay, p)
        if best is None or d < best[1]:
            best = (q, d, i)
    if best is None or best[1] > max_dist:
        return (float(ax), float(ay)), None
    return best[0], best[2]


def drop_duplicates(entries, radius=0.4):
    """entries (best first), each with 'class' and arena '_ax', '_ay': an entry of the same class within
    radius m of a better one is the same card seen again from a drifted position (after snapping,
    sightings of one card land on the same spot of its piece). Two different cards of one class on one
    piece face stand further apart than this. Returns the kept entries, best first."""
    kept = []
    for e in entries:
        if any(k['class'] == e['class'] and math.hypot(k['_ax'] - e['_ax'], k['_ay'] - e['_ay']) < radius
               for k in kept):
            continue
        kept.append(e)
    return kept
