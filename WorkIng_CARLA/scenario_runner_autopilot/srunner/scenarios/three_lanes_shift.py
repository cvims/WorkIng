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
from pdb import set_trace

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
from srunner.scenarios.basic_workzone import convert_transform_to_OSCPosition, trafficsign_set
from srunner.scenarios.boundary_workzone import BoundaryWorkzone
from agents.navigation.local_planner import RoadOption
    

class ThreeLaneShift(BoundaryWorkzone):
    """
    ThreeLaneShift class represents 3 lanes shift on freeway work zone scenario.

    Create construction setup, layout:
        ---------\\  xxxx /------
        -------\\ \\-----/ /-----
        -----\\ \\---------/ /----
        ---\\ \\------------/ /---
            \\---------------/

    Attributes:
        vehicle_position (str): Indicator for the scenario's starting lane position
            ('left', 'middle', 'right'). Extracted from the config.
        scenario_timeout (float): Time (in seconds) before the scenario is forcibly terminated.
            Note: The base class timeout is used, but an internal _scenario_timeout is also set.
        _position_offset (dict): Internal mapping for position-based offsets.
    """

    def __init__(self, world, ego_vehicles, config, randomize=False, debug_mode=False,
                 criteria_enable=True, timeout=120, name=None):
        """
        Setup all relevant parameters and create scenario
        and instantiate scenario manager
        """
        self._scenario_timeout = timeout

        if name is not None:
            self.name = name
        else:
            self.name = self.__class__.__name__
            
        vehicle_position_set = {"right" : {"left" : -2, "right": 0},
                                 "middle" : {"left" : -1, "right": 1},
                                 "left" : {"left" : 0, "right": 2}}
        self.vehicle_position = get_value_parameter(config, "vehicle_position", str, "right")
        assert self.vehicle_position in vehicle_position_set, \
            f"vehicle_position should be one of {vehicle_position_set}, but got {self.vehicle_position}"
        self._position_offset = vehicle_position_set[self.vehicle_position]
        super().__init__(world, ego_vehicles, config,
                         randomize, debug_mode, criteria_enable, timeout, self.name)
        
    def _initialize_actors(self, config):
        """Creates all props part of the construction"""
        self._setup_side_indication(self._reference_waypoint)

        wps = self._reference_waypoint.next(self._distance)
        if not wps:
            raise ValueError("Couldn't find a viable position to set up the construction actors")
        self._construction_wp = wps[0]
        if self._direction == "left":
            self._get_blocked_lanes(-self._position_offset["left"], -self._position_offset["right"])
        else:
            self._get_blocked_lanes(self._position_offset["left"], self._position_offset["right"])
        
        self._three_lane_closure_setup(self._construction_wp)
        self._end_distance = self._trape_length * 2  + self._workzone_length + 10
        self._end_wp = self._move_waypoint_forward(self._construction_wp, self._end_distance)
        self._create_ego_ref_trajectory()
        CarlaDataProvider.active_scenarios.append((self.name, self._scenario_config))
        
    def _setup_side_indication(self, wp, extra_distance=0):
        """Spawn the accident indication signal"""
        right_offset = 1.2
        left_offset = -7

        step_distance = (self._distance + extra_distance) / 3
        merge_dir = 'l' if self._direction == 'right' else 'r'
        first_bend_dir = 'l' if self._direction == 'right' else 'r'
        second_bend_dir = 'r' if self._direction == 'right' else 'l'
        second_bend_k = self._distance + self._trape_length + extra_distance
        yrl_k = self._distance + extra_distance

        prop_wp = self._find_outermost_lane_wp(wp)

        self._add_sign_warning_construction(prop_wp, right_offset=right_offset)
        self._add_sign_constructionworker(prop_wp, right_offset=left_offset)

        self._add_sign_speedlimit(prop_wp, k=step_distance, right_offset=right_offset)
        self._add_sign_speedlimit(prop_wp, k=step_distance, right_offset=left_offset)

        self._add_sign_bend(prop_wp, k=step_distance * 2, direction=first_bend_dir, right_offset=right_offset)
        self._add_sign_bend(prop_wp, k=step_distance * 2, direction=first_bend_dir, right_offset=left_offset)
        self._add_sign_bend(prop_wp, k=second_bend_k, direction=second_bend_dir, right_offset=-0.7)
        self._add_sign_bend(prop_wp, k=second_bend_k, direction=second_bend_dir, right_offset=left_offset)

        self._add_sign_arrow(prop_wp, k=yrl_k, direction=merge_dir, right_offset=right_offset)

        self._add_sign_pole(prop_wp, k=0.05, right_offset=left_offset)
        self._add_sign_pole(prop_wp, k=step_distance + 0.05, right_offset=right_offset)
        self._add_sign_pole(prop_wp, k=step_distance + 0.05, right_offset=left_offset)
        self._add_sign_pole(prop_wp, k=step_distance * 2 + 0.05, right_offset=right_offset)
        self._add_sign_pole(prop_wp, k=step_distance * 2 + 0.05, right_offset=left_offset)
        self._add_sign_pole(prop_wp, k=second_bend_k + 0.05, right_offset=-0.7)
        self._add_sign_pole(prop_wp, k=second_bend_k + 0.05, right_offset=left_offset)
        self._add_sign_pole(prop_wp, k=yrl_k + 0.05, right_offset=right_offset)

    def _three_lane_closure_setup(self, ref_wps):
        prop_start_position = self._position_offset["right"] * 2 + 1
        prop_end_position = self._position_offset["right"] * 2 - 1
        if self._direction == "left":
            laneshift_factor = -1
        else:
            laneshift_factor = 1
            
        same_dir = (self._prop_type[12:16] == "cone")
        lanemarking_type = f"static.prop.lanemarking.{trafficsign_set[self._region]['lanemarking']}"

        cone_segments = [{"distance": 0.1, "rows": [
            {"start": prop_start_position + 0.3, "end": prop_end_position + 0.3,
             "length": self._trape_length, "gap": self.gap,
             "mode": "linear", "same_dir": same_dir},
            {"start": prop_end_position + 0.3, "end": prop_end_position + 0.3,
             "length": self._workzone_length, "gap": self.gap,
             "mode": "linear", "same_dir": same_dir},
            {"start": prop_end_position + 0.3, "end": prop_start_position + 0.3,
             "length": self._trape_length, "gap": self.gap,
             "mode": "linear", "same_dir": same_dir},
        ]}]
        # Lanemarking uses boundary_line (width=1) for both left and right sides.
        # The direction is encoded via `laneshift_factor`, so the helper's
        # auto-flip is disabled when spawning these rows below.
        lanemarking_segments = [
            {"distance": 0.1, "rows": [
                {"start": self._position_offset["left"] * laneshift_factor,
                 "end": (self._position_offset["left"] - 1) * laneshift_factor,
                 "length": self._trape_length, "gap": 1.8, "width": 1, "mode": "linear"},
                {"start": (self._position_offset["left"] - 1) * laneshift_factor,
                 "end": (self._position_offset["left"] - 1) * laneshift_factor,
                 "length": self._workzone_length, "gap": 1.8, "width": 1, "mode": "linear"},
                {"start": (self._position_offset["left"] - 1) * laneshift_factor,
                 "end": self._position_offset["left"] * laneshift_factor,
                 "length": self._trape_length, "gap": 1.8, "width": 1, "mode": "linear"},
            ]},
            {"distance": 0.1, "rows": [
                {"start": self._position_offset["right"] * laneshift_factor,
                 "end": (self._position_offset["right"] - 1) * laneshift_factor,
                 "length": self._trape_length, "gap": 1.8, "width": 1, "mode": "linear"},
                {"start": (self._position_offset["right"] - 1) * laneshift_factor,
                 "end": (self._position_offset["right"] - 1) * laneshift_factor,
                 "length": self._workzone_length, "gap": 1.8, "width": 1, "mode": "linear"},
                {"start": (self._position_offset["right"] - 1) * laneshift_factor,
                 "end": self._position_offset["right"] * laneshift_factor,
                 "length": self._trape_length, "gap": 1.8, "width": 1, "mode": "linear"},
            ]},
        ]

        # pedestrian
        self._add_default_walkers(
            ref_wps,
            forward_offset=self._trape_length,
            lat_start=prop_start_position,
            lat_end=prop_end_position,
        )

        # construction obstacles
        cone_ranges = self._spawn_obstacle_path(ref_wps, cone_segments, self._prop_type, z=0.01)
        self._spawn_obstacle_path(ref_wps, lanemarking_segments, lanemarking_type,
                                  z=0.01, flip_boundary_for_left=False)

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
        end_position = 1 if self._direction == "left" else -1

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
            root.add_child(RemoveMultiRoadLanes(self._blocked_lanes_wps))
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
            root.add_child(ReAddMultiRoadLanes(self._blocked_lanes_offsets))
        root.add_child(BatchActorDestroy(self.other_actors))

        return root


class VehicleCutIn_ThreeLaneShift(ThreeLaneShift):
    """
    Following leading vehicle in three lane shift scenario.
    """
    def __init__(self, world, ego_vehicles, config, randomize=False, debug_mode=False,
                 criteria_enable=True, timeout=120, name=None):
        if name is not None:
            self.name = name
        else:
            self.name = self.__class__.__name__

        self._init_npc_vehicle_params(config)
        self._npc_position = get_value_parameter(config, 'npc_position', str, "right")

        super().__init__(world, ego_vehicles, config,
                         randomize, debug_mode, criteria_enable, timeout, self.name)

    def _initialize_actors(self, config):
        """Creates all props part of the construction"""
        self._setup_side_indication(self._reference_waypoint, 10)

        wps = self._reference_waypoint.next(self._distance)

        self._vehicle_spawn_point = wps[0]
        self._construction_wp = self._vehicle_spawn_point.next(10)[0]
        if self._direction == "left":
            self._get_blocked_lanes(-self._position_offset["left"], -self._position_offset["right"])
        else:
            self._get_blocked_lanes(self._position_offset["left"], self._position_offset["right"])

        self._setup_npc_vehicle(self._vehicle_spawn_point)
        self._three_lane_closure_setup(self._construction_wp)
        self._end_distance = self._trape_length * 2 + self._workzone_length + 20
        self._end_wp = self._move_waypoint_forward(self._construction_wp, self._end_distance)
        self._create_ego_ref_trajectory()
        CarlaDataProvider.active_scenarios.append((self.name, self._scenario_config))

    # `_npc_position` mapping per scenario class — VehicleCutIn uses 3/2/1, the
    # FollowingLeadingVehicle subclass uses 2/1/0.
    _NPC_POSITION_MAP = {"left": 3, "middle": 2, "right": 1}

    def _setup_npc_vehicle(self, wp):
        """Shift to the requested lane (per _npc_position), spawn underground,
        and build the vehicle's reference waypoints."""
        prop_wp = wp
        npc_position = self._NPC_POSITION_MAP[self._npc_position] - self._position_offset["right"]
        if self._direction == "left":
            npc_position *= -1

        while npc_position != 0:
            if npc_position > 0:
                prop_wp = prop_wp.get_left_lane()
                npc_position -= 1
            else:
                prop_wp = prop_wp.get_right_lane()
                npc_position += 1

        self.vehicle_spawn_point = prop_wp
        self._spawn_npc_underground(self.vehicle_spawn_point)
        self._vehicle_waypoint_setup(prop_wp)

        if self._draw_wps:
            self._world.debug.draw_arrow(
                prop_wp.transform.location,
                prop_wp.transform.location + prop_wp.transform.get_forward_vector(),
                arrow_size=0.3, thickness=0.1,
                color=carla.Color(255, 255, 0), life_time=50.0)

    def _vehicle_waypoint_setup(self, ref_wps):
        waypoints_layout = [
            {"start": 0, "end": 0,
             "length": self._trape_length * 2 + self._workzone_length + 10,
             "gap": 5, "mode": "linear"},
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

        root.add_child(ActorTransformSetter(self._vehicle_actor, self.vehicle_spawn_point.transform, True))
        root.add_child(ChangeActorControl(self._vehicle_actor, None, None))
        root.add_child(ChangeActorTargetSpeed(self._vehicle_actor, self._npc_speed, True))

        end_condition = py_trees.composites.Parallel(policy=py_trees.common.ParallelPolicy.SUCCESS_ON_ONE)
        end_condition.add_child(ScenarioTimeout(self._scenario_timeout, self.config.name))
        end_condition.add_child(WaitUntilInFrontPosition(self.ego_vehicles[0], self._end_wp.transform, False))

        behavior = py_trees.composites.Sequence()
        behavior.add_child(InTriggerDistanceToLocation(self.ego_vehicles[0], self.vehicle_spawn_point.transform.location, self._trigger_distance))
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

class FollowingLeadingVehicle_ThreeLaneShift(VehicleCutIn_ThreeLaneShift):
    def __init__(self, world, ego_vehicles, config, randomize=False, debug_mode=False,
                 criteria_enable=True, timeout=120, name=None):
        if name is not None:
            self.name = name
        else:
            self.name = self.__class__.__name__

        super().__init__(world, ego_vehicles, config,
                         randomize, debug_mode, criteria_enable, timeout, self.name)

    # FollowingLeadingVehicle uses a different lane offset mapping than the
    # VehicleCutIn parent (shifts one lane closer to the right edge).
    _NPC_POSITION_MAP = {"left": 2, "middle": 1, "right": 0}

    def _vehicle_waypoint_setup(self, ref_wps):
        waypoints_layout = [
            {"start": 0, "end": 0, "length": 10, "gap": 2, "mode": "linear"},
            {"start": 0, "end": -2,
             "length": self._trape_length, "gap": 2, "mode": "linear"},
            {"start": -2, "end": -2,
             "length": self._workzone_length, "gap": 2, "mode": "linear"},
            {"start": -2, "end": 0,
             "length": self._trape_length + 5, "gap": 2, "mode": "linear"},
        ]
        self._build_vehicle_waypoints(ref_wps, waypoints_layout)
