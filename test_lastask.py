import unittest
from itertools import product
from lastask import decide


class TestDecide(unittest.TestCase):
    def test_all(self):
        for w in product(range(-2,3),repeat=4):
            for b in range(-3,4):
                for y in product((-1,1),repeat=4):
                    queried = []
                    def ask(i):
                        self.assertNotIn(i,queried)
                        queried.append(i)
                        return y[i]
                    proof = decide(b,w,ask)
                    score = b+sum(a*v for a,v in zip(w,y))
                    self.assertEqual(proof['decision'],1 if score>=0 else -1)
                    self.assertLessEqual(proof['lower'],score)
                    self.assertGreaterEqual(proof['upper'],score)
                    self.assertTrue(proof['lower']>=0 or proof['upper']<0)
                    center,radius = b,sum(map(abs,w))
                    for i in queried:
                        self.assertTrue(center-radius<0<=center+radius)
                        center += w[i]*y[i]
                        radius -= abs(w[i])
                    self.assertEqual((center-radius,center+radius),(proof['lower'],proof['upper']))

    def test_invalid(self):
        with self.assertRaises(ValueError):
            decide(0,[2],lambda i:0)
        with self.assertRaises(TypeError):
            decide(0,[1.2],lambda i:1)
        self.assertEqual(decide(0,[],None)['decision'],1)


if __name__ == '__main__':
    unittest.main()
