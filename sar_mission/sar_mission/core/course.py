"""course_measurements.yaml: the tape-measured facts about the course (template in MAPPING.md).

Used in known-map mode so the robot starts from the MEASURED start marks and drives to the MEASURED
exits instead of the default 1.5 m-inset corners:

    arena_size: [10.0, 7.0]
    start_positions:
      SW: {x: 1.5, y: 1.5, heading: 0}        # heading in degrees, 0 = +x, 90 = +y
    exits:
      - {colour: red, x: 0.0, y: 0.0, size_x: 3.0, size_y: 3.0}
    check_points:
      - {name: "crate A, corner nearest SW", x: 0.0, y: 0.0}
    corner_colours: {SW: yellow, SE: blue, NE: green, NW: red}     # start_corner:=yellow works
    obstacles:                                                      # fixed pieces; prior_map:=course
      - {type: box, x: 5.12, y: 2.98, yaw: 28, sx: 1.2, sy: 0.54, h: 0.56}   # yaw in degrees
      - {type: cone, x: 2.91, y: 1.29, sx: 0.35, h: 0.62}
"""
import math
import os

from .geometry import Pose2D, arena_dims


def load_course(path):
    from .prior_map import _read_yaml
    path = os.path.expanduser(path)
    info = _read_yaml(path) or {}
    size = info.get('arena_size', [10.0, 7.0])
    size = list(arena_dims(size))
    starts = {}
    for k, v in (info.get('start_positions') or {}).items():
        starts[str(k).upper()] = Pose2D(float(v['x']), float(v['y']), math.radians(float(v.get('heading', 0.0))))
    exits, exit_sizes = {}, {}
    for e in info.get('exits') or []:
        if 'size_x' in e or 'size_y' in e:
            sx = float(e.get('size_x', e.get('size_y')))
            exit_sizes[str(e['colour']).lower()] = (sx, float(e.get('size_y', sx)))
        if float(e.get('x', 0.0)) == 0.0 and float(e.get('y', 0.0)) == 0.0:
            continue                      # template entry not filled in
        exits[str(e['colour']).lower()] = (float(e['x']), float(e['y']))
    corners = dict((str(k).upper(), str(v).lower()) for k, v in (info.get('corner_colours') or {}).items())
    obstacles = []
    for o in info.get('obstacles') or []:
        t = str(o.get('type', 'box'))
        sx = float(o.get('sx', 0.35))
        obstacles.append({'type': t, 'x': float(o['x']), 'y': float(o['y']),
                          'yaw': math.radians(float(o.get('yaw', 0.0))),
                          'sx': sx, 'sy': float(o.get('sy', sx)), 'h': float(o.get('h', 0.5))})
    loop = None
    sl = info.get('search_loop')
    if sl:   # the search loop fitted between the obstacles: (x_low, y_low, x_high, y_high), corner radius
        loop = {'bounds': (float(sl['x0']), float(sl['y0']), float(sl['x1']), float(sl['y1'])),
                'corner_radius': float(sl.get('corner_radius', 1.75))}
    routes = {}
    for k, pts in (info.get('search_routes') or {}).items():   # a coverage route per start corner
        routes[str(k).upper()] = [(float(p[0]), float(p[1])) for p in pts]
    if info.get('search_route'):   # older files: one route, for the corner in search_route_start
        routes.setdefault(str(info.get('search_route_start', 'SW')).upper(),
                          [(float(p[0]), float(p[1])) for p in info['search_route']])
    # the corner zones' size along x and y (8 Dec: 1.065 x 0.755 m, measured on the court), from the exits
    zone_size = next(iter(exit_sizes.values())) if exit_sizes else None
    return {'arena_size': size, 'starts': starts, 'exits': exits, 'exit_sizes': exit_sizes, 'zone_size': zone_size,
            'corner_colours': corners,
            'obstacles': obstacles, 'check_points': info.get('check_points') or [], 'search_loop': loop,
            'search_routes': routes}


def search_route_for(course, corner):
    """The course file's coverage route (arena frame) for a start in `corner`, or None."""
    return ((course or {}).get('search_routes') or {}).get(str(corner).upper())


def corner_for(name, course):
    """start_corner given as a corner (SW/SE/NE/NW) or as the zone's colour (needs corner_colours)."""
    n = str(name).strip()
    if n.upper() in ('SW', 'SE', 'NE', 'NW'):
        return n.upper()
    for k, v in ((course or {}).get('corner_colours') or {}).items():
        if v == n.lower():
            return k
    raise ValueError('start_corner %r: not SW/SE/NE/NW and not a colour in the course file' % name)


def gate_colours(course, default=('red', 'blue', 'green', 'yellow')):
    """Zone colours in the order SW, SE, NE, NW: from the course file if it has them."""
    cc = (course or {}).get('corner_colours') or {}
    if all(k in cc for k in ('SW', 'SE', 'NE', 'NW')):
        return [cc[k] for k in ('SW', 'SE', 'NE', 'NW')]
    return list(default)


def course_prior(course, res=0.05, inflate=0.0, cone_inflate=0.0):
    """PriorMap (arena frame) of the course file's fixed obstacles plus the walls. inflate (m) makes
    every piece that much bigger (pieces move 0.1-0.4 m between placements; sim 3 Dec: 0.4 cut bumps
    when they had moved ~0.2 m, but trapped the car twice in 8 runs when they had moved more)."""
    from .prior_map import PriorMap
    obs = course['obstacles']
    if inflate > 0:
        obs = [dict(o, sx=o['sx'] + inflate, sy=o['sy'] + inflate) for o in obs]
    if cone_inflate > 0:                 # cones only (4 Dec: the car got stuck against the middle cone)
        obs = [dict(o, sx=o['sx'] + cone_inflate, sy=o['sy'] + cone_inflate) if o.get('type') == 'cone' else o
               for o in obs]
    pm = PriorMap.from_layout({'arena': course['arena_size'], 'obstacles': obs,
                               'seed': 'course file'}, res=res, walls=True)
    pm.meta = {'frame': 'arena', 'source': 'course file obstacles (%d)' % len(course['obstacles'])}
    return pm


def piece_outline_points(course, step=0.1):
    """Points (arena frame) along the outline of every mapped piece. The driver adds them to its fence,
    so a reverse knows about pieces behind the car that the forward-facing camera never saw."""
    pts = []
    for o in course['obstacles']:
        if o['type'] == 'cone':
            r = o['sx'] / 2.0
            n = max(8, int(2 * math.pi * r / step))
            pts += [(o['x'] + r * math.cos(2 * math.pi * k / n), o['y'] + r * math.sin(2 * math.pi * k / n))
                    for k in range(n)]
        else:
            c, s = math.cos(o['yaw']), math.sin(o['yaw'])
            hx, hy = o['sx'] / 2.0, o['sy'] / 2.0
            corners = [(-hx, -hy), (hx, -hy), (hx, hy), (-hx, hy)]
            for (ax, ay), (bx, by) in zip(corners, corners[1:] + corners[:1]):
                n = max(2, int(math.hypot(bx - ax, by - ay) / step))
                for k in range(n):
                    lx, ly = ax + (bx - ax) * k / float(n), ay + (by - ay) * k / float(n)
                    pts.append((o['x'] + c * lx - s * ly, o['y'] + s * lx + c * ly))
    return pts
