from flatland.envs.agent_utils import EnvAgent

def get_agents(agents: list[EnvAgent]):
    """Saves a list of EnvAgents from environment as a list of dictionaries so they can be accessed once
    an environment instance has closed."""
    res = []
    for agent in agents:
        map = {}
        map["state"] = int(agent.state)
        map["handle"] = agent.handle 
        map["current_configuration"] = _convert_config(agent.current_configuration)
        map["initial_configuration"] = _convert_config(agent.initial_configuration)
        map["target"] = _convert_config(next(iter(agent.targets)))
        map["speed"] = float(agent.speed_counter.speed)
        map["malfunction_down_counter"] = int(agent.malfunction_handler.malfunction_down_counter)
        map["earliest_departure"] = int(agent.earliest_departure)
        map["latest_arrival"] = int(agent.latest_arrival)
        map["max_speed"] = float(agent.speed_counter.max_speed)
        res.append(map)
    return res 

def _convert_config(config):
    """converts agent configuration to tuple of ints"""
    if not config:
        return None
    (r, c), h = config
    return ((int(r), int(c)), int(h))