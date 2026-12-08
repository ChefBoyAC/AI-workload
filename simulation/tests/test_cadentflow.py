import unittest
from types import SimpleNamespace as NS
from src.cadentflow import priority_plan, priority_launch_order


def node(i, typ, deps=(), size=0):
    attrs = [NS(name='comm_size', int64_val=size, WhichOneof=lambda _: 'int64_val')] if typ == 7 else []
    return NS(id=i, type=typ, name=str(i), data_deps=list(deps), ctrl_deps=[], attr=attrs)


class PriorityTests(unittest.TestCase):
    def test_independent_urgent_transfer(self):
        nodes = [node(0,4), node(1,7,[0],256), node(2,7,[0],64), node(3,4,[2])]
        p,a = priority_plan(nodes,4,7)
        self.assertGreater(p[2],p[1])
        self.assertEqual(a['independent_different_urgency_pairs'],[(1,2)])
        self.assertLess(priority_launch_order(nodes,p).index(2),
                        priority_launch_order(nodes,p).index(1))

    def test_serial_workload_has_no_independent_pair(self):
        nodes = [node(0,4),node(1,7,[0],64),node(2,4,[1]),node(3,7,[2],256)]
        p,a = priority_plan(nodes,4,7)
        self.assertGreater(p[1],p[3])
        self.assertEqual(a['independent_collective_pairs'],[])
        self.assertEqual(priority_launch_order(nodes,p),[0,1,2,3])

    def test_zero_placeholder_not_prioritized(self):
        p,a = priority_plan([node(0,7,[],0),node(1,4,[0])],4,7)
        self.assertEqual(p,{})

    def test_cycle_rejected(self):
        with self.assertRaises(ValueError):
            priority_plan([node(0,4,[1]),node(1,7,[0],64)],4,7)

if __name__ == '__main__':
    unittest.main()
