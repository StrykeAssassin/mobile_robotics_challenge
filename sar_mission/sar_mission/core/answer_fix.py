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


def face_point(ax, ay, piece, facing, min_cos=0.5):
    """The point of the piece's face that points along `facing` (unit vector, arena frame: the way the
    card's print faces) nearest to (ax, ay); None if no face points within 60 deg of it (boxes).
    A cone has no faces: the point of its circle in that direction."""
    fx, fy = facing
    px, py = float(piece['x']), float(piece['y'])
    if piece.get('type') == 'cone':
        r = 0.5 * float(piece['sx'])
        return (px + r * fx, py + r * fy)
    c, s = math.cos(piece.get('yaw', 0.0)), math.sin(piece.get('yaw', 0.0))
    hx, hy = 0.5 * float(piece['sx']), 0.5 * float(piece['sy'])
    lfx, lfy = c * fx + s * fy, -s * fx + c * fy                  # facing in the box's frame
    best = max(((1, 0), (-1, 0), (0, 1), (0, -1)), key=lambda n: n[0] * lfx + n[1] * lfy)
    if best[0] * lfx + best[1] * lfy < min_cos:
        return None
    dx, dy = ax - px, ay - py
    lx, ly = c * dx + s * dy, -s * dx + c * dy
    if best[0]:
        qx, qy = best[0] * hx, min(max(ly, -hy), hy)               # slide along that face
    else:
        qx, qy = min(max(lx, -hx), hx), best[1] * hy
    return (px + c * qx - s * qy, py + s * qx + c * qy)


def snap_to_piece(ax, ay, pieces, max_dist=0.8, facing=None):
    """Cards stand on the pieces (boxes, cones): a card within max_dist m of a piece goes onto that
    piece's outline, which takes out most of the localizer's drift. Further away it is left where it is
    (the nearest piece may not be its piece).
    facing (unit vector, arena frame, or None): the way the card's print faces. A piece can carry cards
    on several faces (10 Dec), and drift can put a card's estimate past a thin box, so the card goes
    onto the face pointing that way; without a facing, onto the nearest point of the outline.
    Returns ((x, y), index of the piece or None)."""
    best = None
    for i, p in enumerate(pieces or []):
        q, d = piece_outline_point(ax, ay, p)
        if best is None or d < best[1]:
            best = (q, d, i)
    if best is None or best[1] > max_dist:
        return (float(ax), float(ay)), None
    if facing is not None:
        q = face_point(ax, ay, pieces[best[2]], facing)
        if q is not None:
            return q, best[2]
    return best[0], best[2]


def same_facing(f, g):
    """Facings (unit vectors or None) within 60 deg, or one not known."""
    return f is None or g is None or f[0] * g[0] + f[1] * g[1] > 0.5


def drop_duplicates(entries, radius=0.4):
    """entries (best first), each with 'class', arena '_ax', '_ay' and '_facing' (or None): an entry of
    the same class, facing the same way, within radius m of a better one is the same card seen again
    from a drifted position (after snapping, sightings of one card land on the same spot of its piece).
    Cards on different faces of a piece (back to back on a thin box: 0.12-0.23 m apart) face different
    ways and are kept. Returns the kept entries, best first."""
    kept = []
    for e in entries:
        if any(k['class'] == e['class'] and same_facing(k.get('_facing'), e.get('_facing')) and
               math.hypot(k['_ax'] - e['_ax'], k['_ay'] - e['_ay']) < radius for k in kept):
            continue
        kept.append(e)
    return kept
