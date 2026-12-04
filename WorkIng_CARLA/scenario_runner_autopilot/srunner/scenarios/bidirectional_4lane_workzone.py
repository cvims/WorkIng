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
from srunner.scenarios.basic_workzone import (BasicRoadwork,
                                              compute_obstacle_positions,
                                              face_src2dst,
                                              convert_transform_to_OSCPosition,
                                              trafficsign_set)
from srunner.scenarios.boundary_workzone import BoundaryWorkzone
from agents.navigation.local_planner import RoadOption
    

class Bidirectional4LaneWorkzone(BoundaryWorkzone):
    """
    ThreeLaneShift class represents bidirectional 4 lane work zone scenario.

    Create construction setup, layout:
        -----------------------------
        -------  /=======\\====\\ ---
        ========/ /----\\ \\====\\===
        ---  /---/  xxx \\   --------
        ----/  xxxxxxxxx \\----------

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
            self._get_blocked_lanes(0, 3)
        else:
            self._get_blocked_lanes(0, -3)
        self._lane_setup(self._construction_wp)
        self._end_distance = self._trape_length * 4.5  + self._workzone_length + 10
        self._end_wp = self._move_waypoint_forward(self._construction_wp, self._end_distance)
        self._create_ego_ref_trajectory()
        CarlaDataProvider.active_scenarios.append((self.name, self._scenario_config))
        
    def _setup_side_indication(self, wp, extra_distance=0):
        """Spawn the accident indication signal"""
        step_distance = (self._distance + extra_distance) / 3
        merge_dir = 'l' if self._direction == 'right' else 'r'
        first_bend_dir = 'l' if self._direction == 'right' else 'r'
        second_bend_dir = 'r' if self._direction == 'right' else 'l'
        first_bend_k = self._distance + self._trape_length + extra_distance
        second_bend_k = self._distance + self._trape_length * 3 + extra_distance
        yrl_k = self._distance + extra_distance
        right_offset = 1.2

        prop_wp = self._find_outermost_lane_wp(wp)

        self._add_sign_warning_construction(prop_wp)
        self._add_sign_speedlimit(prop_wp, k=step_distance)

        self._add_sign_merge(prop_wp, k=step_distance * 2, direction=merge_dir, right_offset=right_offset)
        self._add_sign_merge(prop_wp, k=step_distance * 2, direction=merge_dir, right_offset=-3)

        self._add_sign_bend(prop_wp, k=first_bend_k, direction=first_bend_dir, right_offset=-0.6)
        self._add_sign_bend(prop_wp, k=second_bend_k, direction=second_bend_dir, right_offset=-2.6)

        self._add_sign_arrow(prop_wp, k=yrl_k, direction=merge_dir)

        self._add_sign_pole(prop_wp, k=step_distance + 0.05)
        self._add_sign_pole(prop_wp, k=step_distance * 2 + 0.05)
        self._add_sign_pole(prop_wp, k=step_distance * 2 + 0.05, right_offset=-3)
        self._add_sign_pole(prop_wp, k=first_bend_k + 0.05, right_offset=-0.6)
        self._add_sign_pole(prop_wp, k=second_bend_k + 0.05, right_offset=-2.6)
        self._add_sign_pole(prop_wp, k=yrl_k + 0.05)

    def _lane_setup(self, ref_wps):
        same_dir = (self._prop_type[12:16] == "cone")
        lanemarking_type = f"static.prop.lanemarking.{trafficsign_set[self._region]['lanemarking']}"

        # right side single-line lane (5 cone rows)
        right_cone_segment = {"distance": 0.1, "rows": [
            {"start": self._start_position + 0.2, "end": self._end_position + 0.2,
             "length": self._trape_length, "gap": self.gap,
             "mode": "linear", "same_dir": same_dir},
            {"start": self._end_position + 0.2, "end": self._end_position + 0.2,
             "length": self._trape_length, "gap": self.gap,
             "mode": "linear", "same_dir": same_dir},
            {"start": self._end_position + 0.2, "end": self._end_position - 2 + 0.2,
             "length": self._trape_length, "gap": self.gap,
             "mode": "linear", "same_dir": same_dir},
            {"start": self._end_position - 2 + 0.2, "end": self._end_position - 2 + 0.2,
             "length": self._workzone_length, "gap": self.gap,
             "mode": "linear", "same_dir": same_dir},
            {"start": self._end_position - 2 + 0.2, "end": self._start_position + 0.2,
             "length": self._trape_length * 1.5, "gap": self.gap,
             "mode": "linear", "same_dir": same_dir},
        ]}
        # left side single-line lane (5 cone rows)
        left_cone_segment = {"distance": 0.1, "rows": [
            {"start": self._end_position - 2 - 0.2, "end": self._end_position - 2 - 0.2,
             "length": self._trape_length * 2, "gap": self.gap,
             "mode": "linear", "same_dir": same_dir},
            {"start": self._end_position - 2 - 0.2, "end": self._end_position - 4 - 0.2,
             "length": self._trape_length, "gap": self.gap,
             "mode": "linear", "same_dir": same_dir},
            {"start": self._end_position - 4 - 0.2, "end": self._end_position - 4 - 0.2,
             "length": self._workzone_length + 5, "gap": self.gap,
             "mode": "linear", "same_dir": same_dir},
            {"start": self._end_position - 4 - 0.2, "end": self._end_position - 2 - 0.2,
             "length": self._trape_length * 0.8, "gap": self.gap,
             "mode": "linear", "same_dir": same_dir},
            {"start": self._end_position - 2 - 0.2, "end": self._end_position - 2 - 0.2,
             "length": self._trape_length * 0.8, "gap": self.gap,
             "mode": "linear", "same_dir": same_dir},
        ]}
        cone_segments = [right_cone_segment, left_cone_segment]

        # Lanemarking: left-side double-line set only.
        lanemarking_segments = [{"distance": 0.1, "rows": [
            {"start": self._end_position - 2, "end": self._end_position - 2,
             "length": self._trape_length * 2, "gap": 1.8, "mode": "linear"},
            {"start": self._end_position - 2, "end": self._end_position - 4,
             "length": self._trape_length, "gap": 1.8, "mode": "linear"},
            {"start": self._end_position - 4, "end": self._end_position - 4,
             "length": self._workzone_length + 5, "gap": 1.8, "mode": "linear"},
            {"start": self._end_position - 4, "end": self._end_position - 2,
             "length": self._trape_length * 0.8, "gap": 1.8, "mode": "linear"},
            {"start": self._end_position - 2, "end": self._end_position - 2,
             "length": self._trape_length * 0.8, "gap": 1.8, "mode": "linear"},
        ]}]

        # pedestrian
        self._add_default_walkers(
            ref_wps,
            forward_offset=self._trape_length,
            lat_start=self._start_position,
            lat_end=self._end_position,
            length=self._workzone_length + self._trape_length * 2,
        )

        # construction obstacles
        cone_ranges = self._spawn_obstacle_path(ref_wps, cone_segments, self._prop_type, z=0.01)
        self._spawn_obstacle_path(ref_wps, lanemarking_segments, lanemarking_type, z=0.01)

        # actor_list slots: first cone of rows 0..4 (right side) + last cone of row 4
        actor_list = [self.other_actors[cone_ranges[i][0]] for i in range(5)]
        actor_list.append(self.other_actors[cone_ranges[4][1]])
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
        middle_position = (self._end_position - self._start_position) / 2
        middle_position = -middle_position if self._direction == "left" else middle_position
        end_position = (self._end_position - 3) / 2
        end_position = -end_position if self._direction == "left" else end_position

        # [[start_pos, end_pos, cmd, mode], ...]
        ref_trajectory = [[0, middle_position, left_lane_change, "linear"],
                          [middle_position, middle_position, RoadOption.LANEFOLLOW, "linear"],
                          [middle_position, end_position, left_lane_change, "linear"],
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
                        
class FollowLeadingVehicle_Bidirectional4LaneWorkzone(Bidirectional4LaneWorkzone):
    """
    Following leading vehicle in bidirectional 4 lane work zone scenario.
    """

    def __init__(self, world, ego_vehicles, config, randomize=False, debug_mode=False,
                 criteria_enable=True, timeout=240):
        self.name = self.__class__.__name__
        self._init_npc_vehicle_params(config)
        super().__init__(world, ego_vehicles, config,
                         randomize, debug_mode, criteria_enable, timeout, self.name)

    def _initialize_actors(self, config):
        """Creates all props part of the construction"""
        self._setup_side_indication(self._reference_waypoint, 10)
        if self._direction == "left":
            self._get_blocked_lanes(0, 2)
        else:
            self._get_blocked_lanes(0, -2)

        wps = self._reference_waypoint.next(self._distance)
        if not wps:
            raise ValueError("Couldn't find a viable position to set up the construction actors")
        self._end_distance = self._trape_length * 4.5 + self._workzone_length + 10

        self._vehicle_spawn_point = wps[0]
        self._construction_wp = self._vehicle_spawn_point.next(10)[0]
        self._spawn_npc_underground(self._vehicle_spawn_point)

        self._lane_setup(self._construction_wp)
        self._vehicle_waypoint_setup(self._vehicle_spawn_point)
        self._end_wp = self._move_waypoint_forward(self._construction_wp, self._end_distance)
        self._create_ego_ref_trajectory()
        CarlaDataProvider.active_scenarios.append((self.name, self._scenario_config))

    def _vehicle_waypoint_setup(self, ref_wps):
        waypoints_layout = [
            {"start": 0, "end": 0, "length": 10, "gap": 2, "mode": "linear"},
            {"start": 0, "end": self._end_position - 1,
             "length": self._trape_length - 2, "gap": 2, "mode": "linear"},
            {"start": self._end_position - 1, "end": self._end_position - 1,
             "length": self._trape_length + 2, "gap": 2, "mode": "linear"},
            {"start": self._end_position - 1, "end": self._end_position - 3,
             "length": self._trape_length, "gap": 2, "mode": "linear"},
            {"start": self._end_position - 3, "end": self._end_position - 3,
             "length": self._workzone_length, "gap": 2, "mode": "linear"},
            {"start": self._end_position - 3, "end": self._start_position - 1,
             "length": self._trape_length * 1.5, "gap": 2, "mode": "linear"},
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
        # root.add_child(ActorDestroy(self._vehicle_actor))
        root.add_child(BatchActorDestroy(self.other_actors))

        return root

