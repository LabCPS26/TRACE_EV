"""TRACE: distance-ordered trading with minimum charging-start-time edges.

Vertices are physical slots. Their initial owners never change in the working
graph: a finalized owner and its source vertex exit together. Vacant slots have
virtual owners, represented by owner=None. Auxiliary edges exist for one round.
"""
import networkx as nx

from .model import Allocation


def construct_edges(scenario, graph, preferences):
    """Populate missing outgoing edges from the next remaining preferred point."""
    by_point = {}
    for slot in sorted(graph):
        by_point.setdefault(slot[0], []).append(slot)
    for source in sorted(graph):
        ev = graph.nodes[source]['owner']
        if ev is None or graph.out_degree(source):
            continue
        while preferences[ev] and not graph.out_degree(source):
            cp = preferences[ev].pop(0)
            for target in by_point.get(cp, ()):
                graph.add_edge(source, target, weight=scenario.travel_times[ev][cp])
        if not graph.out_degree(source):
            raise RuntimeError('Real EV exhausted preferences without its own-slot fallback')
    return graph


def build_valid_graph(graph):
    """Select minimum max(travel, availability); then close virtual paths."""
    valid = nx.DiGraph()
    valid.add_nodes_from((slot, dict(attrs)) for slot, attrs in graph.nodes(data=True))
    for source in sorted(graph):
        if graph.nodes[source]['owner'] is None:
            continue
        targets = list(graph.successors(source))
        if not targets:
            raise RuntimeError('Every remaining real EV must have an outgoing edge')
        target = min(targets, key=lambda slot: (
            max(graph[source][slot]['weight'], graph.nodes[slot]['weight']), slot))
        valid.add_edge(source, target, **dict(graph[source][target]))
    # Degrees are measured before auxiliary edges, in the valid graph only.
    sources = [slot for slot in sorted(valid)
               if valid.nodes[slot]['owner'] is not None and valid.in_degree(slot) == 0]
    virtuals = [slot for slot in sorted(valid)
                if valid.nodes[slot]['owner'] is None and valid.in_degree(slot) > 0]
    if sources:
        for index, source in enumerate(virtuals):
            valid.add_edge(source, sources[index % len(sources)], weight=0, synthetic=True)
    return valid


def find_valid_cycles(graph):
    """Linear-time cycle detection in a graph with at most one successor."""
    successor = {}
    for vertex in graph:
        targets = list(graph.successors(vertex))
        if len(targets) > 1:
            raise ValueError('Valid graph has more than one outgoing edge')
        if targets:
            successor[vertex] = targets[0]
    finished, cycles = set(), []
    for start in sorted(graph):
        if start in finished:
            continue
        path, positions = [], {}
        vertex = start
        while vertex is not None and vertex not in finished and vertex not in positions:
            positions[vertex] = len(path)
            path.append(vertex)
            vertex = successor.get(vertex)
        if vertex in positions:
            cycles.append(path[positions[vertex]:])
        finished.update(path)
    return cycles


def reassign(graph, final, stats):
    """Resolve disjoint valid cycles, including virtual-owner cycles."""
    valid = build_valid_graph(graph)
    cycles = find_valid_cycles(valid)
    if not cycles:
        raise RuntimeError('TRACE stalled: no valid cycle')
    resolved_real = 0
    for cycle in cycles:
        virtual = any(graph.nodes[slot]['owner'] is None for slot in cycle)
        stats['virtual_cycles' if virtual else 'real_cycles'] += 1
        for source in cycle:
            ev = graph.nodes[source]['owner']
            if ev is not None:
                final[ev] = next(valid.successors(source))
                resolved_real += 1
        graph.remove_nodes_from(cycle)
    if not resolved_real:
        raise RuntimeError('TRACE round finalized no real EV')


def trace(scenario):
    """Reassign all EVs; no cost-based individual-rationality filter is imposed."""
    owners = {slot: ev for ev, slot in scenario.initial.items()}
    graph = nx.DiGraph()
    for slot, availability in sorted(scenario.availability.items()):
        graph.add_node(slot, owner=owners.get(slot), weight=availability)
    preferences = scenario.preferences
    preferences = {ev: pref[:pref.index(scenario.initial[ev][0]) + 1]
                   for ev, pref in preferences.items()}
    final = dict(scenario.initial)
    stats = dict(rounds=0, real_cycles=0, virtual_cycles=0)
    while any(attrs['owner'] is not None for _, attrs in graph.nodes(data=True)):
        construct_edges(scenario, graph, preferences)
        stats['rounds'] += 1
        reassign(graph, final, stats)
    allocation = Allocation(final, stats)
    scenario.validate_allocation(allocation, distance_restricted=True)
    return allocation
