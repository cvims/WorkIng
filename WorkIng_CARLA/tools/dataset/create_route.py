# Copyright (c) 2026 Computer Vision for Intelligent Mobility Systems.
# SPDX-License-Identifier: MIT

import carla
from pprint import pp
import xml.etree.ElementTree as ET
from copy import deepcopy
import random
import xmltodict
import os

scenario_set = ["BasicRoadwork",
                "BoundaryWorkzone",
                "Bidirectional4LaneWorkzone",
                "DoubleLaneClosure",
                "ThreeLaneShift",
                "InteriorLaneClosure",
                "BasicRoadwork",
                "FollowLeadingVehicle_BasicRoadwork",
                "FollowLeadingVehicle_BoundaryWorkzone",
                "FollowLeadingVehicle_Bidirectional4LaneWorkzone",
                "FollowLeadingVehicle_DoubleLaneClosure",
                "VehicleCutIn_ThreeLaneShift",
                "FollowingLeadingVehicle_ThreeLaneShift",
                "FollowLeadingVehicle_InteriorLaneClosure"]

scenario_config = {"@name": None,
                "@type": None,
                "trigger_point":None,
                "distance" : {"@value": "30"},
                "speed": {"@value": "60"},
                "direction": {"@value": "right"},
                "region": {"@value": "eu"},
                "workzone_length": {"@value": "23.9"},
                "prop_type": {"@value": "static.prop.constructioncone"},
                "trape_length": {"@value": "11.9"},
                "gap": {"@value": "3"}}

route_config = {"@id": 0,
                "@town":None,
                "weathers" : {"weather" : []},
                "waypoints": {"position" : []},
                "scenarios": None}

obstacle_types = [
    "constructioncone",
    'Cone.Broken_Traffic_Cone_001_Broken_Traffic_Cone_001',
    'Cone.Broken_Traffic_Cone_002_Broken_Traffic_Cone_002',
    'Cone.Broken_Traffic_Cone_003_Broken_Traffic_Cone_003',
    'Cone.Broken_Traffic_Cone_004_Broken_Traffic_Cone_004',
    'Cone.Broken_Traffic_Cone_005_Broken_Traffic_Cone_005',
    'Cone.Broken_Traffic_Cone_Broken_Traffic_Cone',
    'Cone.Traffic_Cone_001_Traffic_Cone_001',
    'Cone.Traffic_Cone_002_Traffic_Cone_002',
    'Cone.Traffic_Cone_003_Traffic_Cone_003',
    'Cone.Traffic_Cone_004_Traffic_Cone_004',
    'Cone.Traffic_Cone_005_Traffic_Cone_005',
    'Cone.Traffic_Cone_Traffic_Cone',
    'Cone.TrafficCone01',
    # 'Barrier.Large.barrier_003_cgaxis_models_113_40_01',
    # 'Barrier.Large.barrier_005_pastic_jersey_baricade_white',
    # 'Barrier.Large.barrier_006_pastic_jersey_baricade_red',
    'Barrier.Small.Crush_Barrier_001_Crush_Barrier_001',
    'Barrier.Small.Crush_Barrier_Crush_Barrier',
    'Barrier.Small.Wood_Road_Block_Small_001_Wood_Road_Block_Small_001',
    'Barrier.Small.Wood_Road_Block_Small_002_Wood_Road_Block_Small_002',
    'Barrier.Small.Wood_Road_Block_Small_003_Wood_Road_Block_Small_003',
    'Barrier.Small.Wood_Road_Block_Small_004_Wood_Road_Block_Small_004',
    'Barrier.Small.Wood_Road_Block_Small_005_Wood_Road_Block_Small_005',
    'Barrier.Small.Wood_Road_Block_Small_006_Wood_Road_Block_Small_006',
    'Barrier.Small.Wood_Road_Block_Small_007_Wood_Road_Block_Small_007',
    'Barrier.Small.Wood_Road_Block_Small_008_Wood_Road_Block_Small_008',
    'Barrier.Small.Wood_Road_Block_Small_Wood_Road_Block_Small',
    'Barrier.Small.Wood_Road_Block_XSmall_001_Wood_Road_Block_XSmall_001',
    'Barrier.Small.Wood_Road_Block_XSmall_002_Wood_Road_Block_XSmall_002',
    'Barrier.Small.Wood_Road_Block_XSmall_Wood_Road_Block_XSmall',
    'Barrier.Small.barrier_001_barrier',
    'Barrier.StreetBarrier',
    'Block.Chipped_Road_Block_001_Chipped_Road_Block_001',
    'Block.Chipped_Road_Block_002_Chipped_Road_Block_002',
    'Block.Chipped_Road_Block_003_Chipped_Road_Block_003',
    'Block.Chipped_Road_Block_Chipped_Road_Block',
    'Block.Road_Block_001_Road_Block_001',
    'Block.Road_Block_002_Road_Block_002',
    'Block.Road_Block_003_Road_Block_003',
    'Block.Road_Block_004_Road_Block_004',
    'Block.Road_Block_005_Road_Block_005',
    'Block.Road_Block_Road_Block',
    'Block.Small_Road_Block_003_Small_Road_Block_003',
    'Block.Small_Road_Block_004_Small_Road_Block_004',
    'Block.Small_Road_Block_005_Small_Road_Block_005',
    'Block.Small_Road_Block_Small_Road_Block',
    'Block.highway_trafficsign2_DoNotBlockIntersection',
    'Cone.WarningReflector_merged',
    'Barrier.Barrier_Fence',
    'Cone.WarningReflector_Yellow',
    'Cone.WarningReflector',
    'Cone.WarningReflectoLight_WhiteYellow',
    'Barrier.BarrierFenceWithLight_YellowRed',
    'Cone.WarningReflector_Yellow_2',
    'Cone.WarningReflector_2',
    'Cone.WarningReflectoLight_2',
    'Block.Concrete_Barrier_1',
    'Barrier.BarrierFenceMerge',
    'Cone.WarningReflectoLight_2_WhiteYellow',
    'Cone.WarningReflectoLight_BlackRed',
    'Barrier.BarrierFenceWithLight_yellow',
    'Barrier.BarrierFenceMergeWithLight',
    'Cone.WarningReflectoLight_BlackRed_2',
    # 'Block.Concrete_Barrier_2',
    'Cone.WarningReflectoLight',
    
]

region_set = ["eu", "dach", "nordic", "china", "australia", "us"]
prop_class_set = ["cone", "other", "other"]
speedlimit_set = [40, 50, 60]

def draw_lane_points(carla_map, road_id, lane_id):
    all_waypoints = carla_map.generate_waypoints(5.0)
    target_lane_waypoints = [w for w in all_waypoints if w.road_id == road_id and w.lane_id == lane_id]
    spectator = world.get_spectator()
    transform = target_lane_waypoints[0].transform
    transform.location.z = 100
    transform.rotation.pitch = -90
    spectator.set_transform(transform)
    for waypoint in target_lane_waypoints:
        world.debug.draw_string(waypoint.transform.location + carla.Location(z=0.5), '*', draw_shadow=False,
                                   color=carla.Color(r=255, g=0, b=0), life_time=60.0,
                                   persistent_lines=True)

def get_lane_topology(carla_map, min_num_lane=4):
    waypoints = carla_map.generate_waypoints(5.0)

    waypoint_set = {}

    for waypoint in waypoints:
        if waypoint.lane_type != carla.LaneType.Driving:
            continue
        
        road_id = waypoint.road_id
        lane_id = waypoint.lane_id

        # If the road_id is new, add it to the dictionary with a new set
        if road_id not in waypoint_set:
            waypoint_set[road_id] = {}
        
        if lane_id not in waypoint_set[road_id]:
            waypoint_set[road_id][lane_id] = []
            
        waypoint_set[road_id][lane_id].append(waypoint)

    lane_set = {}
    for road_id, lanes in waypoint_set.items():
        if len(lanes) > min_num_lane:
            lane_set[road_id] = [[], []]
            max_lane_id = max(lanes.keys())
            min_lane_id = min(lanes.keys())
            if max_lane_id < 0:
                lane_set[road_id][1].append(min_lane_id)
                lane_set[road_id][0].append(max_lane_id)
            elif min_lane_id > 0:
                lane_set[road_id][0].append(min_lane_id)
                lane_set[road_id][1].append(max_lane_id)
            else:
                lane_ids = sorted(list(lanes.keys()))
                mid_idx = len(lane_ids) // 2 
                lane_set[road_id][0] = [lane_ids[mid_idx], lane_ids[mid_idx-1]]
                lane_set[road_id][1] = [min_lane_id, max_lane_id]
    return lane_set

def not_junction_ahead(waypoint, distance):
    step_distance = 5.0
    step = int(distance / step_distance)
    next_wps = waypoint
    for _ in range(step): # 50 steps of 2 meters = 100 meters
        next_wps = next_wps.next(step_distance)
        if not next_wps or len(next_wps) == 0:
            return False
        next_wps = next_wps[0]
        if next_wps.is_junction:
            return False
    return True

def generate_candidate_waypoint(lane_topology):
    candidate_waypoints = carla_map.generate_waypoints(5.0)
    
    selected_waypoints = [[], []]
    for waypoint in candidate_waypoints:
        if waypoint.road_id in lane_topology and not_junction_ahead(waypoint, 200.0):
            
            road_id = waypoint.road_id
            lane_id = waypoint.lane_id
            # left lane
            if lane_id in lane_topology[road_id][0]:
                selected_waypoints[0].append(waypoint)

            # right lane
            elif lane_id in lane_topology[road_id][1]:
                selected_waypoints[1].append(waypoint) 
    return selected_waypoints

def generate_route_xml(carla_map, selected_waypoints, weather_dict, num_scenario=2):
    routes = []
    idx = 0
    
    for scenario_type in scenario_set:
        right_wps = random.choices(selected_waypoints[1], k=num_scenario)
        left_wps = random.choices(selected_waypoints[0], k=num_scenario)
        wps = {"left": left_wps, "right": right_wps}

        for direction, waypoints in wps.items():
            for route_starting_point in waypoints:
                curr_route_config = deepcopy(route_config)

                curr_route_config["@id"] = idx
                curr_route_config["@town"] = carla_map.name.split("/")[-1]
                curr_route_config["weathers"]["weather"] = random.choice(weather_dict["weathers"]["case"])["weather"]

                distance = 200
                step_size = 20.0
                step = int(distance/step_size)
                next_wp = route_starting_point
                
                for i in range(step):
                    loc = next_wp.transform.location
                    curr_route_config["waypoints"]["position"].append({"@x": f"{loc.x:.1f}", "@y": f"{loc.y:.1f}", "@z": f"{loc.z:.1f}"})
                    next_wp = next_wp.next(step_size)[0]

                curr_scenario_config = deepcopy(scenario_config)
                trigger_wp = route_starting_point.next(20.0)[0]
                if trigger_wp.road_id != route_starting_point.road_id or trigger_wp.lane_id != route_starting_point.lane_id:
                    continue
                
                prop_type = random.choice(obstacle_types).lower()
                curr_scenario_config["@name"] = f"{scenario_type}_{idx}"
                curr_scenario_config["@type"] = scenario_type
                loc = trigger_wp.transform.location
                rot = trigger_wp.transform.rotation
                curr_scenario_config["trigger_point"] = {"@x": f"{loc.x:.1f}", "@y": f"{loc.y:.1f}", "@z": f"{loc.z:.1f}", "@yaw": f"{rot.yaw:.1f}"}
                curr_scenario_config["prop_type"]["@value"] = f"static.prop.{prop_type}"
                curr_scenario_config["direction"]["@value"] = direction
                curr_scenario_config["region"]["@value"] = random.choice(region_set)
                curr_scenario_config["speed"]["@value"] = str(random.choice(speedlimit_set))
                curr_scenario_config["gap"]["@value"] = 6 if "large" in prop_type else 3
                
                curr_route_config["scenarios"] = [{"scenario" : curr_scenario_config}]
                routes.append(curr_route_config)
                idx += 1

    xml_string = xmltodict.unparse({"routes" : {"route" : routes}}, pretty=True)

    return xml_string


    
if __name__ == "__main__":
    town = "Town13"
    num_scenarios = 2

    work_dir = os.path.dirname(os.path.abspath(__file__)) + "/../.."
    weather_xml = f"{work_dir}/leaderboard_autopilot/data/weather.xml"
    save_path = f"{work_dir}/leaderboard_autopilot/data/WorkIng-CARLA/routes_{town.lower()}.xml"
    
    client = carla.Client('localhost', 2000)
    world = client.get_world()
    carla_map = world.get_map()
    if not town in carla_map.name:
        print("loading world {}...".format(town))
        world = client.load_world(town)
    else:
        print("world {} already loaded".format(town))
    
    print("generating waypoints...")
    lane_topology = get_lane_topology(carla_map)
    candidate_waypoints = generate_candidate_waypoint(lane_topology)
    
    print(f"generating {len(scenario_set) * num_scenarios} routes xml...")
    weather_dict = None
    with open(weather_xml, "r") as f:
        xml_content = f.read()
        weather_dict = xmltodict.parse(xml_content)
    xml_string = generate_route_xml(carla_map, candidate_waypoints, weather_dict)
    
    with open(save_path, "w") as f:
        f.write(xml_string)
    
    print(f"Route XML saved to {save_path}")
