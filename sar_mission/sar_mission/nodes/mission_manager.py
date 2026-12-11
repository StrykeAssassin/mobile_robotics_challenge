"""mission_manager: the state machine (LANES -> RING -> MOPUP -> EXIT -> DONE, with INSPECT detours).

Subscribes: odom, /sar/targets (tracker JSON), /sar/exit (exit_detector JSON), /sar/mats (JSON),
            /sar/grid (OccupancyGrid, to avoid cluttered viewpoints), /sar/go (Bool, optional start)
Publishes:  /sar/route (Path, odom frame), /sar/state (String), /sar/inspect_feedback (String JSON)
On DONE it prints the target report and the exit used.

Exit rule (exit_rule param): 'stars' (current brief) = leave by the nearest exit whose colour matches a
star on a SAFE card found (target_tracker's allowed_exits; exit_detector's star boxes as a backup);
'sign' = the older single exit-sign colour.
Known-map mode (prior_map set): lanes and ring are cleaned against the saved map and extra
viewpoints are added where the map says the route can't see (core/known_route.py). With course_file
set, exits are the tape-measured ones.
"""

from nav_msgs.msg import OccupancyGrid, Odometry, Path
from rclpy.node import Node
from std_msgs.msg import Bool, String

from ..core import waypoints as W
from ..core.course import search_route_for
from ..core.driver import start_corner_of
from ..core.known_route import KnownRoutes
from ..core.mission import DONE, MissionLogic, MissionParams
from . import ros_utils as U


class MissionManager(Node):
    def __init__(self):
        super().__init__('mission_manager')
        self.odom_frame = U.param(self, 'odom_frame', 'odom')
        self.arena = U.arena_from_params(self)
        # start_corner:=auto: the localizer finds the corner on the map before the car moves and
        # publishes it on /sar/start_corner; nothing starts until it has
        self.auto_corner = U.auto_corner(self)
        self.corner_known = not self.auto_corner
        self.exit_rule = U.param(self, 'exit_rule', 'stars')
        self.allowed_from_cards = []
        self.grid = None
        self.prior = U.prior_from_params(self, self.arena)
        self.course = U.course_from_params(self)
        self.course_starts = U.start_marks(self, self.course)
        self._build()
        kw = self.kw
        self.pose = None
        self.targets = []
        self.candidates = []
        self.exit_info = None
        self.mats = {}
        self.go = kw['start_on'] != 'topic'
        self.reported = False
        # 11 Dec: end_at:=13:30 (car.launch.py): the run is over end_margin s before this clock time (epoch s)
        self.end_at = float(U.param(self, 'end_at', 0.0) or 0.0)
        self.end_margin = float(U.param(self, 'end_margin', 30.0))
        self.end_applied = False
        self.n_events = 0
        self.create_subscription(Odometry, U.param(self, 'odom_topic', '/zed/zed_node/odom'), self.on_odom,
                                 U.SENSOR_QOS)
        self.create_subscription(String, '/sar/targets', self.on_targets, U.RELIABLE_QOS)
        self.create_subscription(String, '/sar/exit', self.on_exit, U.RELIABLE_QOS)
        self.create_subscription(String, '/sar/mats', self.on_mats, U.RELIABLE_QOS)
        self.create_subscription(OccupancyGrid, '/sar/grid', self.on_grid, U.RELIABLE_QOS)
        self.create_subscription(Bool, '/sar/go', self.on_go, U.RELIABLE_QOS)
        self.route_pub = self.create_publisher(Path, '/sar/route', U.RELIABLE_QOS)
        self.state_pub = self.create_publisher(String, '/sar/state', U.RELIABLE_QOS)
        self.fb_pub = self.create_publisher(String, '/sar/inspect_feedback', U.RELIABLE_QOS)
        self.create_timer(0.2, self.tick)
        self.create_subscription(String, '/sar/start_corner', self.on_start_corner, U.LATCHED_QOS)


    def _build(self):
        """Routes, gates and the state machine for the start corner in self.arena.home."""
        n_lanes = int(U.param(self, 'n_lanes', 3))
        inset = float(U.param(self, 'ring_inset', 3.0))
        pull = float(U.param(self, 'ring_mid_pull', 0.0))
        overrun = float(U.param(self, 'lane_overrun', 1.0))
        axis = U.param(self, 'lane_axis', 'auto')
        prior = self.prior
        exit_lap = exit_turn = None
        mode = str(U.param(self, 'route_mode', 'auto'))
        if mode == 'auto':
            mode = 'loops' if max(self.arena.size_x, self.arena.size_y) <= 12.0 else 'lanes'
        course = self.course
        self.search_route = False
        corner = start_corner_of(self.arena)
        sr = search_route_for(course, corner)
        if prior is not None and bool(U.param(self, 'use_search_route', True)):
            if sr:
                mode = 'search_route'
            else:
                self.get_logger().warn('the course file has no search route for a %s start: using the loops' % corner)
        if mode == 'search_route':
            # the coverage path from the course file (6 Dec): one route for the whole search, then
            # mop-up visits to cards seen but not read. The ring/figure-8 below, cleaned round the
            # squash-court pieces, turned into a jagged path passing 2 cm from cones.
            self.search_route = True
            lanes = list(sr)
            ring = lambda xy, hd: []
            ar = W.ArenaRoutes(self.arena, self.arena.home, pattern=['ring'],
                               inset=float(U.param(self, 'ring_inset', 1.3)),
                               corner_cut=float(U.param(self, 'ring_corner', 1.9)))
            exit_lap, exit_turn = ar.exit_lap, ar.turnaround
            self.get_logger().info('search route from the course file for a %s start: %d points, %.0f m'
                                   % (corner, len(lanes), W.route_length(lanes)))
        elif mode == 'loops':
            # the 10 x 7 m arena: laps (ring, then the pattern), see core/waypoints.ArenaRoutes
            loop = course.get('search_loop') if (course and prior is not None and U.param(self, 'use_search_loop', False)) else None
            if loop:
                # known course: one smooth loop fitted between the obstacles (course file search_loop);
                # the ring/figure-8 at fixed insets runs through cones and boxes on the squash court
                ar = W.ArenaRoutes(self.arena, self.arena.home,
                                   pattern=list(U.param(self, 'known_lap_pattern', ['ring'])),
                                   corner_cut=loop['corner_radius'], bounds=loop['bounds'],
                                   f8_radius=float(U.param(self, 'figure8_radius', 1.9)))
                self.get_logger().info('search loop from the course file: x %.2f-%.2f, y %.2f-%.2f, corners %.2f m'
                                       % (loop['bounds'][0], loop['bounds'][2], loop['bounds'][1],
                                          loop['bounds'][3], loop['corner_radius']))
            else:
                ar = W.ArenaRoutes(self.arena, self.arena.home,
                                   pattern=list(U.param(self, 'lap_pattern', ['ring', 'figure8'])),
                                   inset=float(U.param(self, 'ring_inset', 1.3)),
                                   corner_cut=float(U.param(self, 'ring_corner', 1.9)),
                                   f8_radius=float(U.param(self, 'figure8_radius', 1.9)))
            if prior is not None:
                from ..core.known_route import clean_route
                clr = float(U.param(self, 'loop_clearance' if loop else 'route_clearance', 0.25 if loop else 0.6))
                dims = (self.arena.size_x, self.arena.size_y)
                lanes = clean_route(prior, ar.first, clr, dims)
                ring = lambda xy, hd: clean_route(prior, ar.ring(xy, hd), clr, dims)
            else:
                lanes, ring = ar.first, ar.ring
            # leaving: along the plain ring, or the ring the other way round after an S-bend
            exit_lap, exit_turn = ar.exit_lap, ar.turnaround
            self.get_logger().info('lap routes: first lap %.0f m, pattern %s' % (W.route_length(lanes), ar.pattern))
        elif prior is not None:
            kr = KnownRoutes(self.arena, prior, n_lanes=n_lanes, clearance=float(U.param(self, 'route_clearance', 0.8)),
                             ring_inset=inset, ring_mid_pull=pull, lane_overrun=overrun, lane_axis=axis,
                             max_extra=int(U.param(self, 'max_gap_viewpoints', 6)))
            lanes, ring = kr.lanes, kr.ring
            self.get_logger().info('known-map routes: %d lane points, %d gap viewpoints; search area seen '
                                   '%.0f%% -> %.0f%%' % (len(lanes), len(kr.gaps), 100 * kr.coverage_before,
                                                         100 * kr.coverage_after))
        else:
            lanes = W.lanes(self.arena, self.arena.home, n_lanes=n_lanes, overrun=overrun, axis=axis)
            ring = lambda xy, hd: W.ring(self.arena, xy, hd, inset=inset, mid_pull=pull)
        colours = list(U.param(self, 'gate_colours', ['yellow', 'blue', 'green', 'red']))
        if course and course.get('corner_colours'):
            from ..core.course import gate_colours
            colours = gate_colours(course, colours)
        self.get_logger().info('zone colours SW, SE, NE, NW: %s' % ', '.join(colours))
        gates = W.default_gates(self.arena, U.param(self, 'gate_layout', 'corners'), colours=tuple(colours))
        if course and course['exits']:
            gates.update(course['exits'])
            self.get_logger().info('exits from the course file: %s' % course['exits'])
        names = ['lanes_end', 'ring_end', 'forced_exit', 'estop', 'inspect_max_dist', 'inspect_cap',
                 'inspect_budget', 'inspect_dwell', 'view_distance', 'pre_distance', 'gate_tolerance',
                 'gate_half_size', 'min_targets_for_shortcut', 'jump_threshold', 'jump_speed', 'wp_block_time',
                 'expected_cards', 'good_conf', 'route_inspect', 'cheap_dist', 'revisit_dwell', 'creep',
                 'visit_extra', 'mopup_margin', 'geofence_margin', 'exit_approach_dist', 'mopup_visits', 'mat_max_offset', 'turn_back_on_block', 'gate_stop_dist', 'gate_stop_time', 'exit_corridor_clear',
                 'exit_via_route', 'no_colour_exit', 'exit_footprint', 'car_front', 'car_rear', 'car_half_width',
                 'exit_margin', 'exit_force']
        defaults = MissionParams()
        kw = dict((n, type(getattr(defaults, n))(U.param(self, n, getattr(defaults, n)))) for n in names)
        kw['start_on'] = U.param(self, 'start_on', 'motion')
        # route points are skipped only when the car really can't reach them (inside its full-lock
        # circle); the search route's curves are at the 1.3 m planning radius, so 1.0 m here
        kw['turn_radius'] = float(U.param(self, 'skip_radius', U.param(self, 'turn_radius', 1.65)))
        if self.search_route:
            kw['lanes_end'] = kw['ring_end']        # the route is the whole search: don't cut it at lanes_end
        corridor = (lambda x, y: prior.clearance(x, y)) if prior is not None else None
        self.logic = MissionLogic(MissionParams(**kw), self.arena, lanes, ring, gates, clear_fn=self._clear,
                                  exit_lap_builder=exit_lap, exit_turn_builder=exit_turn, corridor_fn=corridor)
        self.kw = kw
        self.get_logger().info('mission ready: start %s, %d lanes (%.0f m), gates %s'
                               % (self.arena.home, n_lanes, W.route_length(lanes), gates))

    # ---- inputs ------------------------------------------------------------------------------
    def on_start_corner(self, msg):
        d = U.json_from(msg) or {}
        corner = str(d.get('corner', '')).upper()
        if corner not in self.course_starts:
            return
        if self.logic.state != 'WAIT':
            if corner != start_corner_of(self.arena):
                self.get_logger().warn('start corner %s reported after the start: ignored' % corner)
            return
        if not d.get('sure', True):
            # never drive on a guessed corner: a wrong one sends the car into the walls
            self.corner_known = False
            self.get_logger().error('the localizer is NOT SURE which corner this is (best guess %s: %s). The mission '
                                    'will not start: square the car on its mark and relaunch, or relaunch with '
                                    'start_corner:=%s' % (corner, d.get('why', ''), corner))
            return
        self.corner_known = True
        if corner == start_corner_of(self.arena):
            return
        self.arena.home = self.course_starts[corner]
        self.get_logger().info('start corner from the localizer: %s (%s)' % (corner, d.get('why', '')))
        self._build()
        self.n_events = 0

    def on_odom(self, msg):
        self.pose, _ = U.pose_from_odom(msg)

    def on_targets(self, msg):
        d = U.json_from(msg)
        if d:
            self.targets = d.get('targets', [])
            self.candidates = d.get('candidates', [])
            self.allowed_from_cards = d.get('allowed_exits', [])

    def on_exit(self, msg):
        self.exit_info = U.json_from(msg)

    def on_mats(self, msg):
        d = U.json_from(msg) or {}
        self.mats = dict((c, (v[0], v[1])) for c, v in d.items())

    def on_grid(self, msg):
        self.grid = U.GridView(msg)

    def on_go(self, msg):
        self.go = bool(msg.data)

    def _exit_info(self):
        info = dict(self.exit_info or {})
        if self.exit_rule == 'stars':
            # confirmed SAFE cards first; the detector's star boxes only if no card gave a colour
            info['allowed'] = list(self.allowed_from_cards) or list(info.get('allowed') or [])
            info.pop('colour', None)
        else:
            info.pop('allowed', None)
        return info

    def _clear(self, x, y, r, ignore):
        return True if self.grid is None else self.grid.clear(x, y, r, ignore, 0.45)

    # ---- loop ----------------------------------------------------------------------------------
    def tick(self):
        if self.pose is None or not self.go:
            return
        if not self.corner_known:
            if not getattr(self, '_waiting_logged', False):
                self.get_logger().info('waiting for the localizer to find the start corner')
                self._waiting_logged = True
            return
        now = U.now_sec(self)
        route = self.logic.update(now, self.pose, self.candidates, self.targets, self._exit_info(), self.mats)
        self.route_pub.publish(U.path_msg(route, self.odom_frame, self.get_clock().now().to_msg()))
        st = String()
        st.data = '%s t=%.0f' % (self.logic.state, self.logic.elapsed(now))
        self.state_pub.publish(st)
        for fb in self.logic.pop_feedback():
            self.fb_pub.publish(U.json_msg(fb))
        if self.end_at > 0 and not self.end_applied and self.logic.state != 'WAIT':
            # the clock started (first move): fit the timers to the time left until end_at
            self.end_applied = True
            import time as _time
            el = self.logic.elapsed(now)
            left = self.end_at - self.end_margin - _time.time()
            r, f, e = self.logic.retime(el + left, whole_search=self.search_route)
            self.get_logger().warn('END AT %s: %.0f s left -> search until %.0f s, leave by %.0f s, stop at %.0f s'
                                   % (_time.strftime('%H:%M:%S', _time.localtime(self.end_at - self.end_margin)),
                                      left, r, f, e))
        for e in self.logic.events[self.n_events:]:
            self.get_logger().info(e)
        self.n_events = len(self.logic.events)
        if self.logic.state == DONE and not self.reported:
            self.report()
            self.reported = True

    def report(self):
        lines = ['', '=========== SEARCH AND RESCUE REPORT ===========',
                 'time %.0f s, exit gate: %s (allowed by stars: %s)' % (
                     self.logic.elapsed(U.now_sec(self)), self.logic.exit_colour,
                     '/'.join(self._exit_info().get('allowed') or []) or 'none found'),
                 '%-4s %-8s %-6s %-14s %-16s %-7s %s' % ('id', 'class', 'conf', 'arena x, y (m)', 'judges x, y (cm)',
                                                         'star', 'confirmed')]
        # the judges' frame (TA, 10 Dec): origin at the red zone's court corner, x along the short walls
        from ..core.score import answer_frame
        red = None
        if self.course and self.course.get('corner_colours'):
            red = next((c for c, col in self.course['corner_colours'].items() if col == 'red'), None)
        to_j = answer_frame(self.arena, 'red_corner', corner=red)
        unconfirmed = 0
        for r in sorted(self.targets, key=lambda r: r.get('id', 0)):
            if not r.get('confirmed'):
                unconfirmed += 1
                continue
            if r.get('class') == 'NOT_TARGET':
                continue
            jx, jy = to_j(*self.arena.to_odom(r['x'], r['y']))
            lines.append('%-4s %-8s %-6.2f %5.1f, %-8.1f %5d, %-10d %-7s %s' % (
                r['id'], r['class'], r['confidence'], r['x'], r['y'], int(round(100 * jx)), int(round(100 * jy)),
                r.get('star') or '', 'yes' if r['confirmed'] else 'no'))
        counts = {}
        for r in self.targets:
            if r.get('confirmed') and r.get('class') != 'NOT_TARGET':
                counts[r['class']] = counts.get(r['class'], 0) + 1
        lines.append('confirmed: %s' % (', '.join('%s %d' % kv for kv in sorted(counts.items())) or 'none'))
        lines.append('plus %d unconfirmed sightings (in the CSV, confirmed = False)' % unconfirmed)
        lines.append('================================================')
        self.get_logger().info('\n'.join(lines))


def main(args=None):
    U.spin(MissionManager, args)


if __name__ == '__main__':
    main()
