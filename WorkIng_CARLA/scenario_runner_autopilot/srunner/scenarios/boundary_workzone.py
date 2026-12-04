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
from copy import deepcopy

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
from agents.navigation.local_planner import RoadOption

class BoundaryWorkzone(BasicRoadwork):
    """
    BoundaryWorkzone class represents interior lane closure with boundary work zone scenario.

    Create construction setup, layout:
        -X ----------\\ xxxxxx  /-------          
        ----------    \\ xxxx  /   -----
        -----------\\  \\-----/  /------ 
        ------------\\----------/-------

    Attributes:
        scenario_timeout (float): Time (in seconds) before the scenario is forcibly terminated.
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
        self._end_position -= 1
        if self._direction == 'left':
            self._get_blocked_lanes(0, -self._end_position - 1)
        else:
            self._get_blocked_lanes(0, self._end_position + 1)
            
        wps = self._reference_waypoint.next(self._distance)
        if not wps:
            raise ValueError("Couldn't find a viable position to set up the construction actors")
        self._construction_wp = wps[0]
        self._boundary_lane_setup(self._construction_wp)
        self._end_distance = self._workzone_length * 3 + self._trape_length * 2 + 10
        self._end_wp = self._move_waypoint_forward(self._construction_wp, self._end_distance)
        self._create_ego_ref_trajectory()
        CarlaDataProvider.active_scenarios.append((self.name, self._scenario_config))
        
    def _setup_side_indication(self, wp, extra_distance=0):
        """Spawn the accident indication signal"""
        step_distance = (self._distance + extra_distance) / 3
        merge_dir = 'l' if self._direction == 'right' else 'r'
        first_bend_dir = 'l' if self._direction == 'right' else 'r'
        second_bend_dir = 'r' if self._direction == 'right' else 'l'
        first_bend_k = self._distance + self._trape_length * 2 + extra_distance
        second_bend_k = (self._distance + self._workzone_length * 2
                        + self._trape_length * 1.5 + extra_distance)
        yrl_k = [self._distance + extra_distance,
                 self._distance + self._trape_length * 2 + extra_distance,
                 self._distance + self._workzone_length + self._trape_length * 2 + extra_distance]
        right_offset = 1.2
        left_offset = -3

        prop_wp = self._find_outermost_lane_wp(wp)

        self._add_sign_warning_construction(prop_wp)
        self._add_sign_constructionworker(prop_wp, right_offset=left_offset)

        self._add_sign_speedlimit(prop_wp, k=step_distance, right_offset=left_offset)
        self._add_sign_speedlimit(prop_wp, k=step_distance, right_offset=right_offset)

        self._add_sign_merge(prop_wp, k=step_distance * 2, direction=merge_dir, right_offset=right_offset)
        self._add_sign_merge(prop_wp, k=step_distance * 2, direction=merge_dir, right_offset=left_offset)

        self._add_sign_bend(prop_wp, k=first_bend_k, direction=first_bend_dir, right_offset=left_offset)
        self._add_sign_bend(prop_wp, k=second_bend_k, direction=second_bend_dir, right_offset=-5.3)

        self._add_sign_arrow(prop_wp, k=yrl_k[0], direction=merge_dir, right_offset=right_offset)
        self._add_sign_arrow(prop_wp, k=yrl_k[1], direction=merge_dir, right_offset=-0.8)
        self._add_sign_arrow(prop_wp, k=yrl_k[2], direction=merge_dir, right_offset=-2.7)

        self._add_sign_pole(prop_wp, k=0.05, right_offset=left_offset)
        self._add_sign_pole(prop_wp, k=step_distance + 0.05, right_offset=right_offset)
        self._add_sign_pole(prop_wp, k=step_distance + 0.05, right_offset=left_offset)
        self._add_sign_pole(prop_wp, k=step_distance * 2 + 0.05, right_offset=right_offset)
        self._add_sign_pole(prop_wp, k=step_distance * 2 + 0.05, right_offset=left_offset)
        self._add_sign_pole(prop_wp, k=first_bend_k + 0.05, right_offset=left_offset)
        self._add_sign_pole(prop_wp, k=second_bend_k + 0.05, right_offset=-5.3)
        self._add_sign_pole(prop_wp, k=yrl_k[0] + 0.05, right_offset=right_offset)
        self._add_sign_pole(prop_wp, k=yrl_k[1] + 0.05, right_offset=-0.8)
        self._add_sign_pole(prop_wp, k=yrl_k[2] + 0.05, right_offset=-2.7)


    def _get_transform_boundary_line(self, ref_wps, start, end, length, gap, width, mode="linear", same_dir=False):
        """
        Compute spawn transformation of multiple obstacles or waypoints along a dual boundary line.
        lane position for the scenario's.
        0 indicates the midpoint of the current line,
        -1 indicates the lane to the left
        1 indicates the lane to the right.

        Args:
            ref_wps (carla.Waypoint): Waypoint indicating the starting location.
            start (float): Position of the starting position in the lane.
            end (float): Position of the ending position in the lane.
            length (int): Length of the side adjacent in the lane.
            gap (int): Space separating each obstacle.
            width (float): Width of the boundary area.
            mode (str): Mode to determine the alignment of obstacles
            same_dir (bool, optional): Whether all obstacles in the row have the same direction,
                                        or facing to the next obstacles like a wall. Defaults to True.

        Returns:
            (List[carla.Transform],carla.Waypoint): list of spawn transformations and the end location waypoints.
        """
        lane_width = ref_wps.lane_width
        y_offsets = compute_obstacle_positions(start, end, length, gap, mode)

        # compute each location of obstacles in line
        next_ob_wp = ref_wps
        end_wp = ref_wps.next(length)[0]
        left_offset_y = (y_offsets[0] - (width / 2)) * lane_width
        curr_left_transform = self._get_transform_by_wps(next_ob_wp, 0, left_offset_y)
        right_offset_y = (y_offsets[0] + (width / 2)) * lane_width
        curr_right_transform = self._get_transform_by_wps(next_ob_wp, 0, right_offset_y)

        spawn_transforms = []
        for i in range(len(y_offsets) - 1):
            if next_ob_wp and not next_ob_wp.is_junction:
                # obstacle on the left
                left_offset_y = (y_offsets[i + 1] - (width / 2)) * lane_width
                next_left_transform = self._get_transform_by_wps(next_ob_wp, gap, left_offset_y)
                if not same_dir:
                    curr_left_transform = face_src2dst(curr_left_transform, next_left_transform)
                spawn_transforms.append(curr_left_transform)

                # obstacle on the right
                right_offset_y = (y_offsets[i + 1] + (width / 2)) * lane_width
                next_right_transform = self._get_transform_by_wps(next_ob_wp, gap, right_offset_y)
                if not same_dir:
                    curr_right_transform = face_src2dst(curr_right_transform, next_right_transform)
                spawn_transforms.append(curr_right_transform)

                curr_left_transform = next_left_transform
                curr_right_transform = next_right_transform
                next_ob_wp = next_ob_wp.next(gap)[0]
            else:
                break
        return spawn_transforms, end_wp

    def _boundary_lane_setup(self, ref_wps: carla.Waypoint):
        """
        Generate construction obstacles

        Args:
            ref_wps (carla.Waypoint): Waypoint indicating the starting location.
        """
        same_dir = (self._prop_type[12:16] == "cone")
        lanemarking_type = f"static.prop.lanemarking.{trafficsign_set[self._region]['lanemarking']}"

        # ---- shoulder (2 segments of in-row cones) ----
        shoulder_cone_segments = [
            {"distance": 0.01, "rows": [
                {"start": self._start_position + 0.3, "end": self._start_position - 1.7,
                 "length": self._trape_length, "gap": self.gap,
                 "mode": "linear", "same_dir": same_dir},
                {"start": self._start_position - 1.7, "end": self._start_position - 1.7,
                 "length": self._trape_length, "gap": self.gap,
                 "mode": "linear", "same_dir": same_dir},
            ]},
            {"distance": 0.01, "rows": [
                {"start": self._start_position - 4.3, "end": self._start_position - 4.3,
                 "length": self._trape_length * 2, "gap": self.gap,
                 "mode": "linear", "same_dir": same_dir},
            ]},
        ]
        shoulder_lanemarking_segments = [
            {"distance": 0.01, "rows": [
                {"start": self._start_position, "end": self._start_position - 2,
                 "length": self._trape_length, "gap": 1.8, "mode": "linear"},
                {"start": self._start_position - 2, "end": self._start_position - 2,
                 "length": self._trape_length, "gap": 1.8, "mode": "linear"},
            ]},
            {"distance": 0.01, "rows": [
                {"start": self._start_position - 4, "end": self._start_position - 4,
                 "length": self._trape_length * 2, "gap": 1.8, "mode": "linear"},
            ]},
        ]

        # ---- workzone (3 rows of boundary-line cones) ----
        workzone_cone_segments = [{"distance": 0, "rows": [
            {"start": self._start_position - 2, "end": self._end_position,
             "length": self._workzone_length, "gap": self.gap, "width": 1.4,
             "mode": "linear", "same_dir": same_dir},
            {"start": self._end_position, "end": self._end_position,
             "length": self._workzone_length, "gap": self.gap, "width": 1.4,
             "mode": "linear", "same_dir": same_dir},
            {"start": self._end_position, "end": self._start_position - 1,
             "length": self._workzone_length, "gap": self.gap, "width": 1.4,
             "mode": "linear", "same_dir": same_dir},
        ]}]
        workzone_lanemarking_segments = [{"distance": 0, "rows": [
            {"start": self._start_position - 2, "end": self._end_position,
             "length": self._workzone_length, "gap": 1.8, "width": 1, "mode": "linear"},
            {"start": self._end_position, "end": self._end_position,
             "length": self._workzone_length, "gap": 1.8, "width": 1, "mode": "linear"},
            {"start": self._end_position, "end": self._start_position - 1,
             "length": self._workzone_length, "gap": 1.8, "width": 1, "mode": "linear"},
        ]}]

        # pedestrian
        self._add_default_walkers(
            ref_wps,
            forward_offset=self._trape_length * 2 + self._workzone_length,
            lat_start=self._end_position - 0.7,
            lat_end=self._end_position + 0.7,
            length=self._workzone_length
        )

        # construction obstacles
        shoulder_cone_ranges = self._spawn_obstacle_path(
            ref_wps, shoulder_cone_segments, self._prop_type, z=0.01)
        self._spawn_obstacle_path(
            ref_wps, shoulder_lanemarking_segments, lanemarking_type, z=0.01)

        workzone_wps = ref_wps.next(self._trape_length * 2)[0]
        workzone_cone_ranges = self._spawn_obstacle_path(
            workzone_wps, workzone_cone_segments, self._prop_type, z=0.01)
        self._spawn_obstacle_path(
            workzone_wps, workzone_lanemarking_segments, lanemarking_type, z=0.01)

        # actor_list from the combined shoulder+workzone cone ranges:
        # drop index 2 (the single-row second shoulder segment), take starts of the
        # rest + end of the last entry.
        combined_ranges = list(shoulder_cone_ranges) + list(workzone_cone_ranges)
        combined_ranges.pop(2)
        actor_list = [self.other_actors[r[0]] for r in combined_ranges]
        actor_list.append(self.other_actors[combined_ranges[-1][1]])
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
        middle_position = (self._start_position - 3) / 2
        middle_position = -middle_position if self._direction == "left" else middle_position
        end_position = -self._end_position if self._direction == "left" else self._end_position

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


class FollowLeadingVehicle_BoundaryWorkzone(BoundaryWorkzone):
    """
    Following leading vehicle in boundary workzone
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
        self._end_position -= 1
        if self._direction == 'left':
            self._get_blocked_lanes(0, -self._end_position - 1)
        else:
            self._get_blocked_lanes(0, self._end_position + 1)

        wps = self._reference_waypoint.next(self._distance)
        if not wps:
            raise ValueError("Couldn't find a viable position to set up the construction actors")
        self._end_distance = self._workzone_length * 3 + self._trape_length * 2 + 10

        self._vehicle_spawn_point = wps[0]
        self._construction_wp = self._vehicle_spawn_point.next(10)[0]
        self._spawn_npc_underground(self._vehicle_spawn_point)

        self._boundary_lane_setup(self._construction_wp)
        self._vehicle_waypoint_setup(self._vehicle_spawn_point)
        self._end_wp = self._move_waypoint_forward(self._construction_wp, self._end_distance)
        self._create_ego_ref_trajectory()
        CarlaDataProvider.active_scenarios.append((self.name, self._scenario_config))

    def _vehicle_waypoint_setup(self, ref_wps):
        waypoints_layout = [
            {"start": 0, "end": 0, "length": 10, "gap": 2, "mode": "linear"},
            {"start": 0, "end": self._start_position - 3,
             "length": self._trape_length, "gap": 2, "mode": "linear"},
            {"start": self._start_position - 3, "end": self._start_position - 3,
             "length": self._trape_length, "gap": 2, "mode": "linear"},
            {"start": self._start_position - 3, "end": self._end_position * 2,
             "length": self._workzone_length, "gap": 2, "mode": "linear"},
            {"start": self._end_position * 2, "end": self._end_position * 2,
             "length": self._workzone_length, "gap": 2, "mode": "linear"},
            {"start": self._end_position * 2, "end": self._start_position - 1,
             "length": self._workzone_length, "gap": 2, "mode": "linear"},
        ]
        self._build_vehicle_waypoints(ref_wps, waypoints_layout, debug_life_time=100.0)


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
