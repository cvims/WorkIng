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
from srunner.scenarios.basic_workzone import BasicRoadwork, compute_obstacle_positions
from srunner.scenarios.boundary_workzone import BoundaryWorkzone
    


class HighwayEntranceWorkzone(BasicRoadwork):
    """
    InteriorLaneClosure class represents interior lane closure work zone scenario.

    Create construction setup, layout:
        -X ----\\      /--------
        ----    \\----/    /----
        ------------------------
    """

    def __init__(self, world, ego_vehicles, config, randomize=False, debug_mode=False,
                 criteria_enable=True, timeout=240, name=None):
        """
        Setup all relevant parameters and create scenario
        and instantiate scenario manager
        """
        self._scenario_timeout = 480

        if name is not None:
            self.name = name
        else:
            self.name = self.__class__.__name__
            
        super().__init__(world, ego_vehicles, config,
                         randomize, debug_mode, criteria_enable, timeout, self.name)
        
    def _block_onelane_setup(self, ref_wps):
        """
        Generate construction obstacles

        Args:
            ref_wps (carla.Waypoint): Waypoint indicating the starting location.
        """

        _prop_setup = {'static.prop.dirtdebris02': {
            'yaw': 90, 'k': self._trape_length + 5, 'z': 1}}
        _obstacles_setup = {
            self._prop_type:
                [{"start": self._start_position + 0.2,
                "end": self._end_position + 0.2,
                "length": self._trape_length,
                "gap": self.gap,
                "mode": "linear"},
                {"start": self._end_position + 0.2,
                "end": self._end_position + 0.2,
                "length": self._workzone_length,
                "gap": self.gap,
                "mode": "linear"},
                {"start": self._end_position + 0.2,
                "end": self._start_position + 0.2,
                "length": self._trape_length,
                "gap": self.gap,
                "mode": "linear"}],
            'static.prop.lanemarking.yellow2':
                [{"start": self._start_position,
                "end": self._end_position,
                "length": self._trape_length,
                "gap": 1.8,
                "mode": "linear"},
                {"start": self._end_position,
                "end": self._end_position,
                "length": self._workzone_length,
                "gap": 1.8,
                "mode": "linear"},
                {"start": self._end_position,
                "end": self._start_position,
                "length": self._trape_length,
                "gap": 1.8,
                "mode": "linear"}]
        }

        # Traffic warning and debris
        for key, value in _prop_setup.items():
            offset_vec = (self._end_position + 1) * (ref_wps.lane_width / 2)
            if self._direction == 'left':
                offset_vec *= -1
            spawn_transform = self._get_transform_by_wps(ref_wps, value['k'], offset_vec)
            self._spawn_obstacle(transform=spawn_transform,
                                 obstacle_type=key,
                                 z=value["z"],
                                 yaw=value["yaw"])

        # construction obstacles
        for obstacle_type, layouts in _obstacles_setup.items():
            side_wps = ref_wps
            for args in layouts:
                print(args)
                transforms, side_wps = self._get_transform_in_row(side_wps, **args)
                print(transforms)
                for spawn_trans in transforms:
                    self._spawn_obstacle(spawn_trans, obstacle_type, 0.01)
                    self.world.debug.draw_point(spawn_trans.location, size=0.1, color=(255,0,0), life_time=10.0)