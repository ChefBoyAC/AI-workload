"""Application-derived collective urgency for the shared Chakra matrix traces.

The graph and all payloads are preserved up to node-ID relabeling. Larger comm_priority values are
preferred by ASTRA-sim's EXPLICIT stream scheduling policy. This is a
collective-level approximation, not a packet scheduler or a deadline solver.
"""
from collections import deque
from pathlib import Path
import json


def priority_plan(nodes, comp_type, coll_type):
    """Return priorities and structural diagnostics from the actual ET DAG."""
    by_id = {n.id: n for n in nodes}
    if len(by_id) != len(nodes):
        raise ValueError('Duplicate Chakra node IDs')
    children = {i: [] for i in by_id}
    parents = {}
    for n in nodes:
        deps = set(n.data_deps) | set(n.ctrl_deps)
        if not deps <= by_id.keys():
            raise ValueError(f'Unknown dependency for node {n.id}')
        parents[n.id] = deps
        for dep in deps:
            children[dep].append(n.id)
    indegree = {i: len(p) for i, p in parents.items()}
    ready = deque(i for i, d in indegree.items() if d == 0)
    topo = []
    while ready:
        i = ready.popleft(); topo.append(i)
        for j in children[i]:
            indegree[j] -= 1
            if indegree[j] == 0:
                ready.append(j)
    if len(topo) != len(nodes):
        raise ValueError('Chakra graph is cyclic')

    def payload(n):
        for a in n.attr:
            if a.name == 'comm_size':
                return int(getattr(a, a.WhichOneof('value')))
        return 0

    # Minimum number of dependency edges until a downstream compute consumer.
    # A terminal transfer is still required for JCT, but does not unblock compute.
    distance = {}
    descendants = {}
    for i in reversed(topo):
        descendants[i] = set(children[i])
        for j in children[i]:
            descendants[i].update(descendants[j])
        candidates = [1 if by_id[j].type == comp_type else 1 + distance[j]
                      for j in children[i] if by_id[j].type == comp_type or distance[j] is not None]
        distance[i] = min(candidates) if candidates else None

    real = [n for n in nodes if n.type == coll_type and payload(n) > 0]
    # Higher number = greater urgency; equal urgency keeps native queue order.
    priorities = {n.id: (len(nodes) + 2 - distance[n.id] if distance[n.id] is not None else 1)
                  for n in real}
    # Preserve the converter's zero-byte placeholders, with neutral priority.
    rows = [{'id': n.id, 'name': n.name, 'bytes': payload(n),
             'compute_distance_edges': distance[n.id], 'priority': priorities[n.id]}
            for n in real]
    independent_pairs = [(a.id, b.id) for k, a in enumerate(real) for b in real[k+1:]
                         if b.id not in descendants[a.id] and a.id not in descendants[b.id]]
    different_urgency = [(a,b) for a,b in independent_pairs if priorities[a] != priorities[b]]
    return priorities, {'real_collectives': rows, 'independent_collective_pairs': independent_pairs,
                        'independent_different_urgency_pairs': different_urgency}


def priority_launch_order(nodes, priorities):
    """Stable topological numbering with urgency as a ready-collective tie-break.

    ASTRA-sim issues ready workload nodes by ID. This offline numbering gives
    a more urgent collective a lower ID when both are eligible in this DAG
    traversal. It is not a runtime ready-set controller; dependencies stay intact.
    """
    pending = {n.id: set(n.data_deps) | set(n.ctrl_deps) for n in nodes}
    remaining = set(pending)
    order = []
    while remaining:
        ready = [i for i in remaining if not (pending[i] & remaining)]
        if not ready:
            raise ValueError('Cannot topologically number cyclic trace')
        chosen = min(ready)
        if chosen in priorities:
            chosen = max((i for i in ready if i in priorities),
                         key=lambda i: (priorities[i], -i))
        order.append(chosen)
        remaining.remove(chosen)
    return order


def annotate_traces(prefix: Path, npus: int, audit_path: Path) -> dict:
    from chakra.schema.protobuf.et_def_pb2 import GlobalMetadata, Node, COMP_NODE, COMM_COLL_NODE
    from chakra.src.third_party.utils.protolib import decodeMessage, encodeMessage

    audits = []
    for rank in range(npus):
        path = Path(f'{prefix}.{rank}.et')
        with path.open('rb') as stream:
            header = GlobalMetadata()
            if not decodeMessage(stream, header):
                raise ValueError(f'Missing trace metadata: {path}')
            nodes = []
            while True:
                node = Node()
                if not decodeMessage(stream, node):
                    break
                nodes.append(node)
        if not nodes:
            raise ValueError(f'Empty trace: {path}')
        priorities, audit = priority_plan(nodes, COMP_NODE, COMM_COLL_NODE)
        for node in nodes:
            if node.type != COMM_COLL_NODE:
                continue
            for k in reversed(range(len(node.attr))):
                if node.attr[k].name == 'comm_priority':
                    del node.attr[k]
            node.attr.add(name='comm_priority', uint32_val=priorities.get(node.id, 0))
        # Only renumber when unequal-urgency, dependency-independent real
        # collectives exist and the offline ordering actually changes. Otherwise
        # the exact baseline IDs and serialization order are preserved.
        audit['launch_ids_changed'] = 0
        if audit['independent_different_urgency_pairs']:
            order = priority_launch_order(nodes, priorities)
            if order != sorted(n.id for n in nodes):
                remap = dict(zip(order, sorted(order)))
                by_id = {n.id: n for n in nodes}
                audit['launch_ids_changed'] = sum(old != new for old, new in remap.items())
                for row in audit['real_collectives']:
                    row['scheduled_id'] = remap[row['id']]
                for n in nodes:
                    n.id = remap[n.id]
                    n.data_deps[:] = [remap[i] for i in n.data_deps]
                    n.ctrl_deps[:] = [remap[i] for i in n.ctrl_deps]
                nodes = [by_id[i] for i in order]
        tmp = path.with_suffix('.et.tmp')
        with tmp.open('wb') as stream:
            encodeMessage(stream, header)
            for node in nodes:
                encodeMessage(stream, node)
        tmp.replace(path)
        audits.append({'rank': rank, **audit})
    result = {'policy': 'nearest_downstream_compute', 'ranks': audits,
              'independent_different_urgency_pairs_total': sum(len(a['independent_different_urgency_pairs']) for a in audits),
              'launch_ids_changed_total': sum(a['launch_ids_changed'] for a in audits)}
    audit_path.write_text(json.dumps(result, indent=2)+'\n')
    return result
