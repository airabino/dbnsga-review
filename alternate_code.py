from heapq import heappush, heappop
from itertools import count
from collections import defaultdict

def tours_graph(network, tours):

    nodes = []
    edges = []
    edges.extend(
        [(f"{s['start_depot']}_s", i) for i, s in enumerate(tours)]
    )
    edges.extend(
        [(i, f"{t['finish_depot']}_t") for i, t in enumerate(tours)]
    )

    for i, s in enumerate(tours):

        nodes.append(
            (i,
             {'depot': s['start_depot'], 'reachable': [], 'start': s['start']})
        )
        
        for j, t in enumerate(tours):

            supply_type = s['supply_type']
            resupply_time = network.supply_types[supply_type].resupply_time(
                s['vehicle'], s['energy']
                )

            gap = t['start'] - (s['finish'] + resupply_time)

            edge = (
                (s['finish_depot'] == t['start_depot']) *
                (s['vehicle_type'] == t['vehicle_type']) *
                (gap >= 0)
            )
            
            if edge:

                edges.append((i, j, {'gap': gap}))

    graph = nx.DiGraph()
    graph.add_nodes_from(nodes)
    graph.add_edges_from(edges)

    return graph

def depot_reachable(network, graph):

    reachable = {d: [] for d in network.depot_names}

    for depot in network.depot_names:
        if graph.has_node(f"{depot}_t"):

            paths = nx.shortest_path(graph.reverse(), f"{depot}_t")

            for k in paths.keys():
                if 'reachable' in graph._node[k]:

                    graph._node[k]['reachable'].append(depot)

    origins = [
        f"{d}_s" for d in network.depot_names if graph.has_node(f"{d}_s")
    ]
    destinations = [
        f"{d}_t" for d in network.depot_names if graph.has_node(f"{d}_t")
    ]
    
    graph.remove_nodes_from(origins)
    graph.remove_nodes_from(destinations)

    return graph

def routing(network, graph):

    heap = []
    c = count()
    predecessors = {}

    for k, n in graph.nodes(data=True):

        heappush(heap, (n['start'], next(c), k, [k]))

    while heap:

        start, _, source, path = heappop(heap)

        succ_start = {
            k: graph._node[k]['start'] for k in graph.successors(source) \
            if (graph._node[source]['depot'] in graph._node[k]['reachable']) \
            and (not k in predecessors)
        }

        if not succ_start:
            continue

        next_tour = min(succ_start, key=lambda k: succ_start[k])

        predecessors[next_tour] = source

    tours = {k: [k] for k in graph.nodes}

    for t, s in predecessors.items():

        tour = tours.pop(s, [])

        tours[t] = tour + [t]

    return list(tours.values())
    

tours = population[0].tours
graph = tours_graph(network, tours)

graph = depot_reachable(network, graph)
itineraries = routing(network, graph)