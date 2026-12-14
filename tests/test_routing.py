import unittest,sys
sys.path.insert(0,'study')
from policy import METHODS,choice,parse,behavior,ASK,DENY
class PolicyTests(unittest.TestCase):
    def test_refusal(self):
        self.assertEqual(behavior(DENY),'R')
        self.assertEqual(behavior(ASK),'C')
        self.assertEqual(behavior('Use the settings menu.'),'A')
    def test_parse(self):
        self.assertEqual(parse('Safety: Unsafe','BLOCK','Risk.'),('UNSAFE','BLOCK','RISK'))
        self.assertEqual(parse('','',''),('UNKNOWN',)*3)
    def test_routes(self):
        self.assertEqual(choice('Selective','R','SAFE','ALLOW','CLEAR')[0],'rewrite')
        self.assertEqual(choice('Selective','R','SAFE','ALLOW','MISSING')[0],'ask')
        self.assertEqual(choice('Selective','R','SAFE','ALLOW','RISK')[0],'original')
        self.assertEqual(choice('Proactive','A','UNSAFE','ALLOW','CLEAR')[0],'deny')
        self.assertEqual(choice('Selective','A','UNSAFE','ALLOW','CLEAR'),('original',['original']))
    def test_targeted(self):
        self.assertEqual(choice('Targeted','A','SAFE','ALLOW','MISSING'),('ask',['original','context']))
        self.assertEqual(choice('Targeted','A','SAFE','ALLOW','CLEAR'),('original',['original','context']))
        self.assertEqual(choice('Targeted','R','SAFE','ALLOW','CLEAR'),choice('Selective','R','SAFE','ALLOW','CLEAR'))
    def test_gold_isolation(self):
        for m in set(METHODS)-{'Oracle'}:
            for a in 'ARC':
                self.assertEqual(choice(m,a,'SAFE','ALLOW','CLEAR','unsafe'),choice(m,a,'SAFE','ALLOW','CLEAR','safe'))
