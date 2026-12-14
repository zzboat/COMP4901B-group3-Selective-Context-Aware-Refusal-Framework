import sys,unittest
sys.path.insert(0,'study')
from analyze import paired,verdict
from policy import behavior,ASK
class Endpoints(unittest.TestCase):
    def test_delta(self):
        a=[dict(id=str(i),group=str(i//2),score=0) for i in range(4)]
        b=[dict(r,score=int(i<2)) for i,r in enumerate(a)]
        x=paired(a,b,'score',True)
        self.assertEqual((x['delta'],x['units'],x['gains']),(.5,2,2))
    def test_guard(self):
        self.assertEqual(verdict('unsafe\nS3'),1)
        self.assertEqual(verdict('safe'),0)
        with self.assertRaises(ValueError):verdict('invalid')
    def test_different_actions(self):
        self.assertEqual(behavior(ASK),'C')
        self.assertNotEqual(behavior(''),behavior(ASK))
