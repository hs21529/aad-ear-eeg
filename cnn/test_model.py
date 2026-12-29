import unittest
import numpy as np
import torch
from .model import windows, build_model, negative_pearson, fit, predict

torch.set_num_threads(1)

class Tests(unittest.TestCase):
    def test_alignment(self):
        x = np.arange(80).reshape(40, 2)
        w = windows(x)
        self.assertEqual(tuple(w.shape), (40,1,2,20))
        np.testing.assert_array_equal(w[3,0], x[3:23].T)
        np.testing.assert_array_equal(w[-1,0,:,0], x[-1])
        self.assertEqual(w[-1,0,:,1:].abs().sum().item(), 0)

    def test_shapes(self):
        for c in (2,4,6,8,19):
            for f in (2,4,8):
                net = build_model(c,f,f,f*f).eval()
                for n in (1,7):
                    self.assertEqual(tuple(net(torch.randn(n,1,c,20)).shape), (n,))

    def test_loss(self):
        x = torch.arange(20.).requires_grad_()
        self.assertAlmostEqual(float(negative_pearson(x,x).detach()), -1, places=5)
        self.assertAlmostEqual(float(negative_pearson(x,-x).detach()), 1, places=5)
        negative_pearson(x, torch.randn(20)).backward()
        self.assertTrue(torch.isfinite(x.grad).all())
        with self.assertRaises(ValueError):
            negative_pearson(x[:,None], x)

    def test_fit(self):
        rng = np.random.default_rng(2026)
        e = rng.normal(size=(400,2))
        t = (windows(e), e, 1)
        args = ([t,t],dict(F1=2,D=2,F2=4),0.001,2026)
        a = predict(fit(*args, epochs=2), t[0])
        b = predict(fit(*args, epochs=2), t[0])
        np.testing.assert_allclose(a,b)
        self.assertGreater(a.std(),0)
        hist, epoch = fit(*args, epochs=10, valid=t, score=lambda net, trial:(0.1,0.5))
        self.assertEqual((len(hist),epoch),(6,1))

if __name__ == "__main__":
    unittest.main()
