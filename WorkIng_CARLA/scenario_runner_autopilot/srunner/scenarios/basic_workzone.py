#!/usr/bin/env python
# Copyright (c) 2026 Computer Vision for Intelligent Mobility Systems.
# SPDX-License-Identifier: MIT

"""
Object crash without prior vehicle action scenario:
The scenario realizes the user controlled ego vehicle
moving along the road and encountering a construction setup.
"""

from __future__ import print_function

import py_trees
import carla
import math
import numpy as np
from scipy.spatial.transform import Rotation as R
import xml.etree.ElementTree as ET

from srunner.scenariomanager.carla_data_provider import CarlaDataProvider
from srunner.scenariomanager.scenarioatomics.atomic_behaviors import (ActorDestroy,
                                                                      BatchActorDestroy,
                                                                      ActorTransformSetter,
                                                                      BatchActorTransformSetter,
                                                                      ChangeActorWaypoints,
                                                                      ChangeActorControl,
                                                                      ChangeActorTargetSpeed,
                                                                      ScenarioTimeout,
                                                                      Idle, WaitForever,
                                                                      OppositeActorFlow)
from srunner.scenariomanager.scenarioatomics.atomic_trigger_conditions import (InTriggerDistanceToLocation,
                                                                               WaitUntilInFrontPosition)
from srunner.scenariomanager.scenarioatomics.atomic_criteria import CollisionTest, ScenarioTimeoutTest
from srunner.tools.background_manager import (RemoveRoadLane,
                                              ReAddRoadLane,
                                              SetMaxSpeed,
                                              RemoveMultiRoadLanes,
                                              ReAddMultiRoadLanes,
                                              ChangeOppositeBehavior)
from srunner.scenarios.construction_crash_vehicle import (get_value_parameter,
                                                          get_interval_parameter)
from srunner.scenarios.basic_scenario import BasicScenario
from ipdb import set_trace
from agents.navigation.local_planner import RoadOption
from scipy.spatial import cKDTree
from road_wz_config import *

def face_src2dst(src, dst):
    """
    Apply rotation to the src transform that faces to dst transform.

    Caution: CARLA uses the Unreal Engine coordinates system which is a Z-up x-forwad left-handed system.

    Args:
        src (carla.Transform): Source transform.
        dst (carla.Transform): Destination transform.

    Returns:
        carla.Transform: The source transform after applying rotation to face the destination transform.
    """
    forward_vector = dst.location - src.location
    yaw = math.degrees(math.atan2(forward_vector.y, forward_vector.x))
    horizontal_norm = math.sqrt(forward_vector.x**2 + forward_vector.y**2)
    pitch = math.degrees(math.atan2(forward_vector.z, horizontal_norm))
    roll = 0.0
    new_carlaRot = carla.Rotation(pitch=pitch, yaw=yaw, roll=roll)
    return carla.Transform(src.location, new_carlaRot)


def compute_obstacle_positions(start, end, length, gap, mode="sigmoid"):
    """
    Computes the positions of multiple obstacles in a lane.

    Args:
        start (float): Position of the first obstacle in the lane moving from left to right,
                    with -1 being far left and 1 being far right.
        end (float): Position of the last obstacle in the lane
        length (int): Length of the side adjacent in the lane.
        gap (int): Distance defining the interval between each obstacle.
        mode (str, optional): Mode for generation of the obstacles,
                            Defaults to 'linear'.

    Returns:
        np.array: List of positions for each obstacle in the lane.
    """

    if start == end:
        y_hat = np.array([start] * int(length // gap + 2))
    elif mode == "linear":
        x_hat = np.arange(0, length, gap)
        x_hat = np.hstack((x_hat, length))
        a = (end - start) / length
        y_hat = a * x_hat + start
    elif mode == "cos":
        x_hat = np.linspace(0, 1, int(length // gap))
        y_hat = -np.cos(x_hat*np.pi)
        y_hat *= (end - start) / 2
        y_hat += (start + end) / 2
    elif mode == "sigmoid":
        p = 1.4
        x_hat = np.linspace(0, 1, int(length // gap))
        numerator = x_hat**p
        denominator = numerator + (1-x_hat)**p
        y_hat = 2 * (numerator / denominator) -1
        y_hat *= (end - start) / 2
        y_hat += (start + end) / 2
    else:
        y_hat = np.array([start] * int(length // gap + 1))

    return y_hat


def custom_float_format(value):
    """
    Convert float to string without scientific notation
    Handles both small and large numbers
    """
    # Check if number is effectively zero
    if abs(value) < 1e-8:
        return "0"
    
    # Format with high precision, remove trailing zeros
    formatted = f"{value:.8f}".rstrip('0').rstrip('.')
    
    return formatted


def convert_transform_to_OSCPosition(carla_transform, use_carla_coordinate_system=False):
    """Convert a CARLA transform into an OpenScenario position

    Args:
        transforms (List(carla.Transform]): List of carla transform

    Returns:
        xml.etree.ElementTree: XML OpenScenario position.
    """
    position = ET.Element('Position')
    world_pos = ET.SubElement(position, 'WorldPosition')

    x, y, z = carla_transform.location.x, carla_transform.location.y, carla_transform.location.z
    yaw, pitch, roll = carla_transform.rotation.yaw, carla_transform.rotation.pitch, carla_transform.rotation.roll
    
    if not use_carla_coordinate_system:
        y = y * (-1.0)
        yaw = yaw * (-1.0)

    yaw = math.radians(yaw)
    pitch = math.radians(pitch)
    roll = math.radians(roll)

    world_pos.set('x', custom_float_format(x))
    world_pos.set('y', custom_float_format(y))
    world_pos.set('z', custom_float_format(z))
    world_pos.set('h', custom_float_format(yaw))
    world_pos.set('p', custom_float_format(pitch))
    world_pos.set('r', custom_float_format(roll))

    return position


def check_max_speedlimit(max_speed):
    if str(max_speed) not in speedlimiter_set:
        print("warning: The speed limit is not in the predefined set of speed limits.")
        if max_speed > 120:
            print("Setting it to 120 km/h.")
            return 120
        elif max_speed < 30:
            print("Setting it to 30 km/h.")
            return 30   
        else:
            speed = int(max_speed // 10) * 10
            print(f"Setting it to {speed} km/h.")
            return speed
    else:
        return int(max_speed)

class BasicRoadwork(BasicScenario):
    """
    BasicRoadwork class represents a single lane closure work zone scenario.

    The road work setup layout:
        -X -----\\-----X---------------/----
                 \\    |    ####   |  /
                   -------------------
        ----------------------------------

    Attributes:
        distance (float): Distance from ego vehicle to start position of the scenario
        speed(float): Maximum Speed limit in workzone
        workzone_length (float): Length of the work zone in the scenario
        trape_length (float): Indicator for the scenario's end position
        prop_type (str): Type of obstacle in the scenario
        gap (float): Gap distance between each individual obstacle
        start_position (float): Position of the first obstacle in the lane moving from left to right,
                                with -1 being far left and 1 being far right
        end_position (float): Position of the last obstacle in the lane
        scenario_timeout (float): Time (in seconds) before the scenario is forcibly terminated
    """

    def __init__(self, world, ego_vehicles, config, randomize=False, debug_mode=False,
                 criteria_enable=True, timeout=120, name=None):
        """
        Setup all relevant parameters and create scenario
        and instantiate scenario manager
        """
        self._world = world
        self._map = CarlaDataProvider.get_map()
        self.timeout = timeout

        self._trigger_distance = 30
        self._opposite_wait_duration = 5

        self._distance = get_value_parameter(config, 'distance', float, 20)
        self._max_speed = check_max_speedlimit(get_value_parameter(config, 'speed', int, 60))
        self._direction = get_value_parameter(config, 'direction', str, 'right')
        if self._direction not in ('left', 'right'):
            raise ValueError(f"'direction' must be either 'right' or 'left' but {self._direction} was given")

        self._workzone_length = get_value_parameter(config, 'workzone_length', float, 30)
        self._trape_length = get_value_parameter(config, 'trape_length', float, 30)
        self.gap = get_value_parameter(config, 'gap', float, 3)
        self._start_position = get_value_parameter(config, 'start_position', float, 1)
        self._end_position = get_value_parameter(config, 'end_position', float, -1)
        
        self._region = get_value_parameter(config, 'region', str, 'eu')
        self._prop_type = get_value_parameter(config, 'prop_type', str, 'static.prop.constructioncone')
        self._prop_class = get_value_parameter(config, 'prop_class', str, 'other')
        if self._prop_class in prop_class_set:
            self._prop_type = f"static.prop.{self._prop_class}.{trafficsign_set[self._region][self._prop_class]}"


        self._reference_waypoint = self._map.get_waypoint(config.trigger_points[0].location)
        self._construction_wp = None
        self._scenario_timeout = timeout
        self._end_distance = self._trape_length * 2 + self._workzone_length + 10
        
        self._blocked_lanes_wps = []
        self._blocked_lanes_offsets = []
        self._construction_transforms = []
        self._lanemarking_transforms = []
        self._pedestrian_transforms = []
        
        # [first_actor, last_actor, distance, change_route, from_index, to_index, path_clear, actor_list, ref_trajectory] 
        self._scenario_config = [None, None, self._direction, False, 1e-9, 1e-9, False, None, None]
        
        if name is not None:
            self.name = name
        else:
            self.name = self.__class__.__name__
        super().__init__(self.name, ego_vehicles, config, world, debug_mode, False, criteria_enable)
        
    def _move_waypoint_forward(self, wp, distance):
        dist = 0
        next_wp = wp
        while dist < distance:
            next_wps = next_wp.next(1)
            if not next_wps or next_wps[0].is_junction:
                break
            next_wp = next_wps[0]
            dist += 1
        return next_wp
    
    def _get_blocked_lanes(self, start_position: int, end_position: int):
        min_target_offset = min(start_position, end_position)
        max_target_offset = max(start_position, end_position)
        assert (min_target_offset <= 0 <= max_target_offset), "Invalid start and end position"
        if self._direction == "left":
            max_target_offset += 1
        else:
            min_target_offset -= 1
        
        # current lane
        self._blocked_lanes_wps.append(self._reference_waypoint)
        self._blocked_lanes_offsets.append(0)
        
        # lane on the right
        next_wp = self._reference_waypoint
        while max_target_offset > 0:
            next_wp = next_wp.get_right_lane()
            if not next_wp:
                break
            self._blocked_lanes_wps.append(next_wp)
            self._blocked_lanes_offsets.append(max_target_offset)
            max_target_offset -= 1
        
        # lane on the left
        next_wp = self._reference_waypoint
        while min_target_offset < 0:
            next_wp = next_wp.get_left_lane()
            if not next_wp:
                break
            self._blocked_lanes_wps.append(next_wp)
            self._blocked_lanes_offsets.append(min_target_offset)
            min_target_offset += 1
        
    def _setup_side_indication(self, wp, extra_distance=0):
        """Spawn the accident indication signal"""
        step_distance = (self._distance + extra_distance) / 3
        merge_dir = 'l' if self._direction == 'right' else 'r'
        first_lanearrow_dir = 'l' if self._direction == 'right' else 'r'
        second_lanearrow_dir = 'r' if self._direction == 'right' else 'l'
        floor_lateral = -2 if self._direction == 'right' else 2

        prop_wp = self._find_outermost_lane_wp(wp)

        self._add_sign_warning_construction(prop_wp)
        self._add_sign_speedlimit(prop_wp, k=step_distance)
        self._add_sign_merge(prop_wp, k=step_distance * 2, direction=merge_dir)
        self._add_sign_arrow(prop_wp, k=self._distance, direction=merge_dir)

        self._add_sign_pole(prop_wp, k=step_distance + 0.05)
        self._add_sign_pole(prop_wp, k=step_distance * 2 + 0.05)
        self._add_sign_pole(prop_wp, k=self._distance + 0.05)

        self._add_sign_lanearrow(prop_wp, k=step_distance * 2,
                                 direction=first_lanearrow_dir)
        self._add_sign_lanearrow(prop_wp,
                                 k=step_distance * 2 + self._workzone_length + self._trape_length,
                                 direction=second_lanearrow_dir,
                                 right_offset=floor_lateral)

    def _spawn_side_indication(self, wp, prop_type, yaw=90, k=0, z=0.2, right_offset=0.3):
        if self._direction == "left":
            right_offset = -right_offset
        
        if k < 0:
            prop_wp = wp.previous(-k)[0]
        elif k > 0:
            prop_wp = wp.next(k)[0]
        else:
            prop_wp = wp
        
        displacement = right_offset * (prop_wp.lane_width / 2)
        r_vec = prop_wp.transform.get_right_vector()

        spawn_transform = prop_wp.transform
        spawn_transform.location += carla.Location(x=displacement * r_vec.x, y=displacement * r_vec.y, z=z)
        spawn_transform.rotation.yaw += yaw
        if prop_type in prop_yaw_offset:
            spawn_transform.rotation.yaw += prop_yaw_offset[prop_type]

        signal_prop = CarlaDataProvider.request_new_actor(prop_type, spawn_transform)
        if signal_prop is None:
            print(f"Couldn't spawn the {prop_type}")
            return
        signal_prop.set_simulate_physics(False)
        self.other_actors.append(signal_prop)

    # ---- side-indication builders ------------------------------------------
    # Each helper resolves the region-aware prop type and forwards to
    # `_spawn_side_indication`. `yaw` defaults to 90 (perpendicular to the road)
    # except for floor signs (lanearrow) which use yaw=0.

    def _find_outermost_lane_wp(self, wp):
        """Walk to the rightmost (or leftmost, if direction=='left') drivable lane."""
        prop_wp = wp
        while True:
            next_wp = prop_wp.get_right_lane() if self._direction == 'right' \
                else prop_wp.get_left_lane()
            if next_wp is None or next_wp.lane_type not in (carla.LaneType.Driving,
                                                            carla.LaneType.Parking):
                break
            prop_wp = next_wp
        return prop_wp

    def _add_sign_warning_construction(self, prop_wp, k=0, z=0.2, right_offset=1.2):
        self._spawn_side_indication(prop_wp, 'static.prop.warningconstruction',
                                    yaw=90, k=k, z=z, right_offset=right_offset)

    def _add_sign_constructionworker(self, prop_wp, k=0, z=1.8, right_offset=-3):
        self._spawn_side_indication(prop_wp,
            'static.prop.trafficsign.constructionworkerwarningsign',
            yaw=90, k=k, z=z, right_offset=right_offset)

    def _add_sign_speedlimit(self, prop_wp, k, z=1.8, right_offset=1.2):
        prop_type = (f"static.prop.speedlimit."
                     f"{trafficsign_set[self._region]['speedlimiter']}."
                     f"{self._max_speed}")
        self._spawn_side_indication(prop_wp, prop_type,
                                    yaw=90, k=k, z=z, right_offset=right_offset)

    def _add_sign_merge(self, prop_wp, k, direction, z=1.8, right_offset=1.2):
        prop_type = (f"static.prop.merge."
                     f"{trafficsign_set[self._region]['merge']}.{direction}")
        self._spawn_side_indication(prop_wp, prop_type,
                                    yaw=90, k=k, z=z, right_offset=right_offset)

    def _add_sign_bend(self, prop_wp, k, direction, z=1.8, right_offset=1.2):
        prop_type = (f"static.prop.bend."
                     f"{trafficsign_set[self._region]['bend']}.{direction}")
        self._spawn_side_indication(prop_wp, prop_type,
                                    yaw=90, k=k, z=z, right_offset=right_offset)

    def _add_sign_arrow(self, prop_wp, k, direction, z=1.8, right_offset=1.2):
        prop_type = f"static.prop.arrow.yrl.{direction}"
        self._spawn_side_indication(prop_wp, prop_type,
                                    yaw=90, k=k, z=z, right_offset=right_offset)

    def _add_sign_arrowlr(self, prop_wp, k, z=1.8, right_offset=1.2):
        prop_type = (f"static.prop.arrowlr."
                     f"{trafficsign_set[self._region]['arrowlr']}")
        self._spawn_side_indication(prop_wp, prop_type,
                                    yaw=90, k=k, z=z, right_offset=right_offset)

    def _add_sign_pole(self, prop_wp, k, z=0, right_offset=1.2):
        self._spawn_side_indication(prop_wp, 'static.prop.pole.roadsigns01',
                                    yaw=90, k=k, z=z, right_offset=right_offset)

    def _add_sign_lanearrow(self, prop_wp, k, direction, z=0.05, right_offset=0):
        prop_type = (f"static.prop.lanearrow."
                     f"{trafficsign_set[self._region]['floorsign']}.{direction}")
        self._spawn_side_indication(prop_wp, prop_type,
                                    yaw=0, k=k, z=z, right_offset=right_offset)

    def _initialize_actors(self, config):
        """Creates all props part of the construction"""
        self._setup_side_indication(self._reference_waypoint)

        wps = self._reference_waypoint.next(self._distance)
        if not wps:
            raise ValueError("Couldn't find a viable position to set up the construction actors")
        self._construction_wp = wps[0]
        self._block_onelane_setup(self._construction_wp)        
        self._get_blocked_lanes(0, 0)
        self._end_wp = self._move_waypoint_forward(self._construction_wp, self._end_distance)
        self._create_ego_ref_trajectory()
        CarlaDataProvider.active_scenarios.append((self.name, self._scenario_config))

    def _spawn_obstacle(self, transform, obstacle_type, z=0, yaw=0):
        """
        Spawns single obstacles in line

        Args:
            transform (carla.Transform): Location of the obstacle
            obstacle_type (str): Type of the obstacle
            z (int, optional): _description_. Defaults to 0.
            yaw (int, optional): _description_. Defaults to 0.
        """
        transform.rotation.yaw += yaw
        if obstacle_type in prop_yaw_offset:
            transform.rotation.yaw += prop_yaw_offset[obstacle_type]
        transform.location.z += z

        spawn_transform = carla.Transform(transform.location, transform.rotation)
        spawn_transform.location.z -= 200
        static = CarlaDataProvider.request_new_actor(obstacle_type, spawn_transform)
        static.set_simulate_physics(False)
        self.other_actors.append(static)
        if 'lanemarking' in obstacle_type:
            self._lanemarking_transforms.append([static, transform])
        else:
            self._construction_transforms.append([static, transform])

    def _spawn_walkers(self, ref_wps, length, start, end, num_walkers=2,
                       seed=None, min_separation=0.8, yaw_jitter=True):
        """
        Randomly spawn `num_walkers` pedestrians in a strip area defined the
        same way as `_get_transform_in_row`:
            forward s ~ Triangular(0, length, peak=length/2)
            lateral t ~ Uniform(min(start,end), max(start,end))   (in units of lane_width/2)

        Walkers are spawned underground with physics off, queued into
        self._pedestrian_transforms, and teleported into place (physics on)
        by `BatchActorTransformSetter(self._pedestrian_transforms, True)`
        in `_create_behavior`.

        Args:
            ref_wps:        starting waypoint of the strip
            length:         forward extent (meters)
            start, end:     lateral bounds, in [-1, 1] (units of lane_width / 2)
            num_walkers:    target count
            seed:           RNG seed for reproducibility (None -> random)
            min_separation: meters; reject samples too close to already-placed walkers
            yaw_jitter:     randomize each walker's yaw if True
        """
        rng = np.random.default_rng(seed)
        if self._direction == 'left':
            start, end = -start, -end
        t_lo, t_hi = min(start, end), max(start, end)

        bp_lib = self._world.get_blueprint_library()
        walker_bps = [bp for bp in bp_lib.filter('walker.pedestrian.*')
                      if int(bp.id.split('.')[-1]) in walker_type]
        if not walker_bps:
            print("No walker blueprints matched walker_type filter")
            return

        placed_xy = []
        attempts = 0
        max_attempts = max(num_walkers * 5, 20)
        while len(placed_xy) < num_walkers and attempts < max_attempts:
            attempts += 1
            s = float(rng.triangular(0.0, length / 2.0, length))
            t = float(rng.triangular(t_lo, (t_lo + t_hi) / 2.0, t_hi))
            # t = float(rng.uniform(t_lo, t_hi))

            try:
                wp = ref_wps.next(s)[0] if s > 0.05 else ref_wps
            except (IndexError, RuntimeError):
                continue

            y_off = t * (wp.lane_width / 2.0)
            target_transform = self._get_transform_by_wps(wp, 0, y_off)
            if yaw_jitter:
                target_transform.rotation.yaw += float(rng.uniform(-180.0, 180.0))

            if min_separation > 0 and placed_xy:
                x, y = target_transform.location.x, target_transform.location.y
                if any((x - px) ** 2 + (y - py) ** 2 < min_separation ** 2
                       for px, py in placed_xy):
                    continue

            bp = walker_bps[int(rng.integers(0, len(walker_bps)))]

            spawn_transform = carla.Transform(target_transform.location, target_transform.rotation)
            spawn_transform.location.z -= 200
            walker = CarlaDataProvider.request_new_actor(bp.id, spawn_transform)
            if walker is None:
                continue
            walker.set_simulate_physics(False)

            # pivot is at body center -> lift by extent.z so feet end up on ground
            target_transform.location.z += walker.bounding_box.extent.z

            self.other_actors.append(walker)
            self._pedestrian_transforms.append([walker, target_transform])
            placed_xy.append((target_transform.location.x, target_transform.location.y))

    # ---- NPC-vehicle helpers (used by FollowLeadingVehicle_* subclasses) ----

    def _init_npc_vehicle_params(self, config):
        """Read shared NPC-vehicle params from `config` and initialise state."""
        self._vehicle_actor = None
        self._vehicle_waypoints = []
        self._draw_wps = get_value_parameter(config, 'draw_wps', bool, False)
        self._vehicle_type = get_value_parameter(config, 'vehicle_type', str, "vehicle.mini.*")
        self._npc_speed = get_value_parameter(config, 'npc_speed', float, 10)

    def _spawn_npc_underground(self, spawn_wp):
        """Spawn the NPC vehicle 200m below `spawn_wp` with physics disabled.

        The vehicle is later teleported into place by the
        `ActorTransformSetter` step inside the scenario's `_create_behavior`.
        """
        spawn_transform = spawn_wp.transform
        spawn_transform.location.z -= 200
        self._vehicle_actor = CarlaDataProvider.request_new_actor(
            self._vehicle_type, spawn_transform)
        self._vehicle_actor.set_simulate_physics(False)

    def _build_vehicle_waypoints(self, ref_wps, waypoints_layout, debug_life_time=50.0):
        """Convert each row in `waypoints_layout` (same kwargs format as
        `_get_transform_in_row`) into OSC positions and append them to
        `self._vehicle_waypoints`. Draws debug arrows when `self._draw_wps`.
        """
        side_wps = ref_wps
        for args in waypoints_layout:
            transforms, side_wps = self._get_transform_in_row(side_wps, **args)
            for waypoint_trans in transforms:
                osc_position = convert_transform_to_OSCPosition(waypoint_trans)
                self._vehicle_waypoints.append((osc_position, "shortest"))
                if self._draw_wps:
                    self._world.debug.draw_arrow(
                        waypoint_trans.location,
                        waypoint_trans.location + waypoint_trans.get_forward_vector(),
                        arrow_size=0.3, thickness=0.1,
                        color=carla.Color(255, 0, 0), life_time=debug_life_time)

    def _spawn_obstacle_path(self, ref_wps, segments, obstacle_type, z=0.01,
                             flip_boundary_for_left=True):
        """
        Spawn a sequence of obstacle rows along a path.

        `segments` is a list of dicts with shape:
            {"distance": float, "rows": [row_kwargs, ...]}
        For each segment, `side_wps` is reset to `ref_wps.next(distance)[0]`
        (or `ref_wps` itself when distance == 0), then each row in the segment
        is spawned, advancing `side_wps` as it goes (the same behaviour the
        existing setup loops have).

        Each row_kwargs dict is passed to:
          - `_get_transform_boundary_line(...)` if it contains the `width` key
          - `_get_transform_in_row(...)` otherwise

        Args:
            flip_boundary_for_left: when True (default), `_get_transform_boundary_line`
                rows have their `start`/`end` negated if `self._direction == 'left'`
                (matching how `_get_transform_in_row` auto-flips internally). Set to
                False when the caller has already encoded the direction in the row
                values (e.g. via a `laneshift_factor`).

        Returns a list of `(start_idx, end_idx)` tuples — one entry per row,
        in spawn order. Each entry is an inclusive index range into
        `self.other_actors` for the obstacles spawned by that row.
        """
        ranges = []
        for seg in segments:
            d = seg.get("distance", 0)
            side_wps = ref_wps.next(d)[0] if d > 0 else ref_wps
            for row in seg["rows"]:
                start_idx = len(self.other_actors)
                is_boundary = "width" in row
                if is_boundary:
                    args = dict(row)
                    if flip_boundary_for_left and self._direction == 'left':
                        args["start"] = -args["start"]
                        args["end"] = -args["end"]
                    transforms, side_wps = self._get_transform_boundary_line(side_wps, **args)
                else:
                    transforms, side_wps = self._get_transform_in_row(side_wps, **row)
                for t in transforms:
                    self._spawn_obstacle(t, obstacle_type, z)
                # boundary_line spawns pairs (left, right); the last left
                # cone (len - 2) is the row's "end" anchor.
                end_offset = 2 if is_boundary else 1
                ranges.append((start_idx, len(self.other_actors) - end_offset))
        return ranges

    def _add_default_walkers(self, ref_wps, forward_offset, lat_start, lat_end,
                             length=None, num_walkers=2, min_separation=1.0):
        """Workzone-flavored wrapper around `_spawn_walkers`.

        Args:
            ref_wps:        construction waypoint (the strip will start at
                            ref_wps.next(forward_offset)[0]).
            forward_offset: distance from ref_wps to the strip start (meters).
            lat_start, lat_end: lateral bounds in [-1, 1] (units of lane_width / 2).
            length:         forward extent of the strip; defaults to self._workzone_length.
            num_walkers:    target walker count.
            min_separation: minimum world-XY distance between walkers (meters).
        """
        self._spawn_walkers(
            ref_wps=ref_wps.next(forward_offset)[0],
            length=length if length is not None else self._workzone_length,
            start=lat_start + 0.8,
            end=lat_end + 0.5,
            num_walkers=num_walkers,
            min_separation=min_separation,
        )

    def _get_transform_by_wps(self, ref_wps, forward_dist, y_offset):
        """
        Apply rotation to the source transform that face to destination transform

        Args:
            ref_wps (carla.Waypoint): source transform.
            forward_dist (float): distance along the forward direction of the current lane.
            y_offset (float): distance along the right vector of the current lane.

        Returns:
            carla.Transform: target transform.
        """
        if forward_dist > 0:
            next_ob_wp = ref_wps.next(forward_dist)[0]
        else:
            next_ob_wp = ref_wps
        transform = next_ob_wp.transform
        right_vector = transform.get_right_vector()
        offset_vec = y_offset * right_vector
        transform.location += offset_vec
        return transform
    
    def _get_transform_in_row(self, ref_wps, start, end, length, gap, mode="linear", same_dir=False):
        """
        Compute spawn transformation of multiple obstacles or waypoints in a forward direction of lane.

        Args:
            ref_wps (carla.Waypoint): Waypoint indicating the starting location.
            start (float): Position of the first obstacle in the lane moving from left to right,
                        with -1 being far left and 1 being far right.
            end (float): Position of the last obstacle in the lane.
            length (int): Length of the side adjacent in the lane.
            gap (int): Distance defining the interval between each obstacle.
            mode (str): Mode for alignment of the obstacles, either along a straight line or an 'S' curve.
            same_dir (bool, optional): whether all obstacles in the row have same direction,
                                        or facing to the next obstacles like a wall. Defaults to True.

        Returns:
            (List[carla.Transform],carla.Waypoint): list of spawn transformations and the end location waypoints.
        """

        if self._direction == 'left':
            start = -start
            end = -end
        lane_width = ref_wps.lane_width

        y_offsets = compute_obstacle_positions(start, end, length, gap, mode)

        trans = []
        # compute each location of obstacles in line
        next_ob_wp = ref_wps
        end_wp = ref_wps.next(length)[0]
        y_offset = y_offsets[0] * (lane_width / 2)
        curr_transform = self._get_transform_by_wps(ref_wps, 0, y_offset)
        
        for i in range(len(y_offsets) - 1):
            if next_ob_wp and not next_ob_wp.is_junction:
                y_offset = y_offsets[i + 1] * (lane_width / 2)
                next_transform = self._get_transform_by_wps(next_ob_wp, gap, y_offset)
                if not same_dir:
                    curr_transform = face_src2dst(curr_transform, next_transform)
                trans.append(curr_transform)

                curr_transform = next_transform
                next_ob_wp = next_ob_wp.next(gap)[0]
            else:
                break
        return trans, end_wp

    def _block_onelane_setup(self, ref_wps):
        """
        Generate construction obstacles

        Args:
            ref_wps (carla.Waypoint): Waypoint indicating the starting location.
        """
        same_dir = (self._prop_type[12:16] == "cone")
        lanemarking_type = f"static.prop.lanemarking.{trafficsign_set[self._region]['lanemarking']}"

        cone_segments = [{"distance": 0, "rows": [
            {"start": self._start_position + 0.2, "end": self._end_position + 0.2,
             "length": self._trape_length, "gap": self.gap,
             "mode": "linear", "same_dir": same_dir},
            {"start": self._end_position + 0.2, "end": self._end_position + 0.2,
             "length": self._workzone_length, "gap": self.gap,
             "mode": "linear", "same_dir": same_dir},
            {"start": self._end_position + 0.2, "end": self._start_position + 0.2,
             "length": self._trape_length, "gap": self.gap,
             "mode": "linear", "same_dir": same_dir},
        ]}]
        lanemarking_segments = [{"distance": 0, "rows": [
            {"start": self._start_position, "end": self._end_position,
             "length": self._trape_length, "gap": 1.8, "mode": "linear"},
            {"start": self._end_position, "end": self._end_position,
             "length": self._workzone_length, "gap": 1.8, "mode": "linear"},
            {"start": self._end_position, "end": self._start_position,
             "length": self._trape_length, "gap": 1.8, "mode": "linear"},
        ]}]

        # Traffic warning and debris
        debris_offset = (self._end_position + 1) * (ref_wps.lane_width / 2)
        if self._direction == 'left':
            debris_offset *= -1
        debris_transform = self._get_transform_by_wps(ref_wps, self._trape_length + 5, debris_offset)
        self._spawn_obstacle(transform=debris_transform,
                             obstacle_type='static.prop.dirtdebris02',
                             z=0.01, yaw=90)

        # pedestrian
        self._add_default_walkers(
            ref_wps,
            forward_offset=self._trape_length,
            lat_start=self._start_position,
            lat_end=self._end_position,
            length=self._workzone_length
        )

        # construction obstacles
        cone_ranges = self._spawn_obstacle_path(ref_wps, cone_segments, self._prop_type, z=0.01)
        self._spawn_obstacle_path(ref_wps, lanemarking_segments, lanemarking_type, z=0.01)

        # actor_list slots: first cone of rows 0,1,2 + last cone of row 2
        actor_list = [self.other_actors[cone_ranges[i][0]] for i in range(3)]
        actor_list.append(self.other_actors[cone_ranges[2][1]])
        self._scenario_config[0] = actor_list[0]
        self._scenario_config[-2] = actor_list

    def _create_ego_ref_trajectory(self):
        """
        Create a reference trajectory for the ego vehicle.

        Returns:
            tuple: A tuple containing the distance to the start position and a list of reference trajectory segments.
        """
        left_lane_change = RoadOption.CHANGELANELEFT if self._direction == "left" else RoadOption.CHANGELANERIGHT
        right_lane_change = RoadOption.CHANGELANERIGHT if self._direction == "left" else RoadOption.CHANGELANELEFT
        end_position = (self._end_position - self._start_position) / 2
        end_position = -end_position if self._direction == "left" else end_position

        # [[start_pos, end_pos, cmd, mode], ...]
        ref_trajectory = [[0, end_position, left_lane_change, "linear"],
                          [end_position, end_position, RoadOption.LANEFOLLOW, "linear"],
                          [end_position, 0, right_lane_change, "linear"],]

        self._scenario_config[-1] = ref_trajectory

    def _create_behavior(self):
        """
        Remove the lane that would collide with the construction and add the construction props.
        Wait until the ego is close to the construction (and a bit more) before changing the side traffic
        Readd the traffic at the end
        """
        root = py_trees.composites.Sequence(name=self.name)
        if self.route_mode:
            root.add_child(RemoveRoadLane(self._reference_waypoint))
        root.add_child(Idle(0.5))    

        root.add_child(BatchActorTransformSetter(self._construction_transforms, False))
        root.add_child(BatchActorTransformSetter(self._lanemarking_transforms, False))
        root.add_child(BatchActorTransformSetter(self._pedestrian_transforms, True))

        end_condition = py_trees.composites.Parallel(policy=py_trees.common.ParallelPolicy.SUCCESS_ON_ONE)
        end_condition.add_child(ScenarioTimeout(self._scenario_timeout, self.config.name))
        end_condition.add_child(WaitUntilInFrontPosition(self.ego_vehicles[0], self._end_wp.transform, False))

        behavior = py_trees.composites.Sequence()
        behavior.add_child(InTriggerDistanceToLocation(self.ego_vehicles[0], self._construction_wp.transform.location, self._trigger_distance))
        behavior.add_child(Idle(self._opposite_wait_duration))
        if self.route_mode:
            behavior.add_child(SetMaxSpeed(self._max_speed))
        behavior.add_child(WaitForever())

        end_condition.add_child(behavior)
        root.add_child(end_condition)

        if self.route_mode:
            root.add_child(SetMaxSpeed(0))
            root.add_child(ReAddRoadLane(0))
        root.add_child(BatchActorDestroy(self.other_actors))

        return root
    
    def _create_test_criteria(self):
        """
        A list of all test criteria will be created that is later used
        in parallel behavior tree.
        """
        criteria = [ScenarioTimeoutTest(self.ego_vehicles[0], self.config.name)]
        if not self.route_mode:
            criteria.append(CollisionTest(self.ego_vehicles[0]))
        return criteria

    def __del__(self):
        """
        Remove all actors and traffic lights upon deletion
        """
        self.remove_all_actors()


class FollowLeadingVehicle_BasicRoadwork(BasicRoadwork):
    """
    Following leading vehicle in basic roadwork scenario
    """
    def __init__(self, world, ego_vehicles, config, randomize=False, debug_mode=False,
                 criteria_enable=True, timeout=120):
        self.name = self.__class__.__name__
        self._init_npc_vehicle_params(config)
        super().__init__(world, ego_vehicles, config,
                         randomize, debug_mode, criteria_enable, timeout, self.name)

    def _initialize_actors(self, config):
        """Creates all props part of the construction"""
        self._setup_side_indication(self._reference_waypoint, 10)

        wps = self._reference_waypoint.next(self._distance)
        if not wps:
            raise ValueError("Couldn't find a viable position to set up the construction actors")
        self._vehicle_spawn_point = wps[0]
        self._construction_wp = self._vehicle_spawn_point.next(10)[0]
        self._spawn_npc_underground(self._vehicle_spawn_point)
        self._get_blocked_lanes(0, 0)

        self._block_onelane_setup(self._construction_wp)
        self._vehicle_waypoint_setup(self._vehicle_spawn_point)
        self._end_wp = self._move_waypoint_forward(self._construction_wp, self._end_distance + 10)
        self._create_ego_ref_trajectory()
        CarlaDataProvider.active_scenarios.append((self.name, self._scenario_config))

    def _vehicle_waypoint_setup(self, ref_wps):
        waypoints_layout = [
            {"start": 0, "end": 0, "length": 10, "gap": 2, "mode": "linear"},
            {"start": self._start_position - 1, "end": self._end_position - 1,
             "length": self._trape_length - 2, "gap": 2, "mode": "linear"},
            {"start": self._end_position - 1, "end": self._end_position - 1,
             "length": self._workzone_length + 5, "gap": 2, "mode": "linear"},
            {"start": self._end_position - 1, "end": self._start_position - 1,
             "length": self._trape_length, "gap": 2, "mode": "linear"},
        ]
        self._build_vehicle_waypoints(ref_wps, waypoints_layout)

    def _create_behavior(self):
        """
        Remove the lane that would collide with the construction and add the construction props.
        Wait until the ego is close to the construction (and a bit more) before changing the side traffic
        Readd the traffic at the end
        """
        root = py_trees.composites.Sequence(name=self.name)
        if self.route_mode:
            root.add_child(RemoveMultiRoadLanes(self._blocked_lanes_wps))
        root.add_child(Idle(0.5))

        root.add_child(BatchActorTransformSetter(self._construction_transforms, False))
        root.add_child(BatchActorTransformSetter(self._lanemarking_transforms, False))
        root.add_child(BatchActorTransformSetter(self._pedestrian_transforms, True))

        root.add_child(ActorTransformSetter(self._vehicle_actor, self._vehicle_spawn_point.transform, True))
        root.add_child(ChangeActorControl(self._vehicle_actor, None, None))
        root.add_child(ChangeActorTargetSpeed(self._vehicle_actor, self._npc_speed, True))

        end_condition = py_trees.composites.Parallel(policy=py_trees.common.ParallelPolicy.SUCCESS_ON_ONE)
        end_condition.add_child(ScenarioTimeout(self._scenario_timeout, self.config.name))
        end_condition.add_child(WaitUntilInFrontPosition(self.ego_vehicles[0], self._end_wp.transform, False))

        behavior = py_trees.composites.Sequence()
        behavior.add_child(InTriggerDistanceToLocation(self.ego_vehicles[0], self._vehicle_spawn_point.transform.location, self._trigger_distance))
        behavior.add_child(Idle(self._opposite_wait_duration))
        if self.route_mode:
            behavior.add_child(SetMaxSpeed(self._max_speed))
        behavior.add_child(WaitForever())
        end_condition.add_child(behavior)
        
        front_vehicle_behavior = py_trees.composites.Sequence()
        front_vehicle_behavior.add_child(ChangeActorWaypoints(self._vehicle_actor, self._vehicle_waypoints))
        front_vehicle_behavior.add_child(ActorTransformSetter(self._vehicle_actor, carla.Transform(), False))
        front_vehicle_behavior.add_child(WaitForever())
        end_condition.add_child(front_vehicle_behavior)

        root.add_child(end_condition)

        if self.route_mode:
            root.add_child(SetMaxSpeed(0))
            root.add_child(ReAddMultiRoadLanes(self._blocked_lanes_offsets))
        root.add_child(BatchActorDestroy(self.other_actors))
        # root.add_child(ActorDestroy(self._vehicle_actor))

        return root