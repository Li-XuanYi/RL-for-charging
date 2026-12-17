"""Synthetic recurrent, masking, counterfactual, and device checks."""
import tempfile
import unittest
from pathlib import Path
import numpy as np
import torch
from learner80 import Learner, pack, unpack, ranking


def episode(length):
    rng = np.random.default_rng(7)
    states = rng.normal(size=(length+1,3,4)).astype(np.float32)
    mask = np.ones((3,16),bool)
    mask[:,13:] = False
    out = []
    for j in range(length):
        terminal = j == length-1
        cf = dict(i=1, a=4, exe=3, done=terminal, r=-2., o2=states[j+1]+.2, avail2=mask)
        out.append(dict(o=states[j], o2=states[j+1], avail=mask, avail2=mask,
                        r=-1., done=terminal, a=[8,7,6], exe=[2,1,0],
                        prev=[2,1,0] if j else [-1]*3, cf=cf))
    return out


class TestLearner(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.L = Learner('cpu')

    def test_sign_and_detach(self):
        gap = torch.zeros(3,requires_grad=True)
        delta = torch.tensor([-1.,2.,0.],requires_grad=True)
        loss,count = ranking(gap,delta)
        loss.backward()
        self.assertEqual(int(count),2)
        self.assertIsNone(delta.grad)
        torch.testing.assert_close(gap.grad, torch.tensor([1/6,-1/3,0.]))

    def test_prefix_mask_terminal_alias(self):
        L=self.L
        ep = episode(5)
        ep[0]['cf']['exe'] = 1
        batch = pack(ep)[None]
        d=unpack(batch)
        idx=d['pair'].flatten().nonzero().flatten()
        self.assertEqual(idx.tolist(), [1,2,3,4])
        y,delta=L._targets(batch,idx)
        self.assertEqual(float(y[-1]),-1.)
        self.assertEqual(float(delta[-1]),1.)
        # Recompute alternative at t=2 from scratch with the shared prefix.
        o = torch.cat((d['o'][:,:3],d['cf_o2'][:,2:3]),dim=1)
        p = torch.cat((d['prev'][:,:3],torch.tensor([[[2,3,0]]])),dim=1)
        q=L.target.head(L.target.unroll(o,p)[:,-1])
        v=L.target.mix(q[:,:,:13].amax(-1),o[:,-1])
        torch.testing.assert_close(y[2]-delta[1], -2+.99*v[0], atol=2e-5,rtol=2e-5)
        padded=torch.cat((batch,torch.zeros_like(batch)),1)
        torch.testing.assert_close(L._loss(batch),L._loss(padded))

    def test_update_and_load(self):
        L=self.L
        for n in (3,4,5,6):
            L.add_episode(episode(n))
        stats=L.update()
        self.assertTrue(np.isfinite(stats['loss']) and stats['pairs']>0)
        self.assertTrue(all(p.grad is None for p in L.target.parameters()))
        L.sync_target()
        for a,b in zip(L.online.parameters(),L.target.parameters()):
            torch.testing.assert_close(a,b)
        step=episode(1)[0]
        L.reset()
        def act():
            return L.act(step['o'],step['avail'],step['prev'],0.)
        expected=act()
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)/'test.pt'
            L.save(path)
            L.load(path)
            np.testing.assert_equal(act(),expected)

    @unittest.skipUnless(torch.cuda.device_count()>=2,'requires two CUDA devices')
    def test_two_gpu(self):
        a = Learner('cuda:0')
        b = Learner('cuda:0',target_device='cuda:1')
        b.online.load_state_dict(a.online.state_dict())
        b.sync_target()
        batch = pack(episode(8))[None].repeat(4,1,1).cuda(0)
        idx=unpack(batch)['pair'].flatten().nonzero().flatten()
        y=a._targets(batch,idx)
        z=b._targets(batch.cuda(1),idx.cuda(1))
        torch.testing.assert_close(y,tuple(v.cuda(0) for v in z),atol=2e-5,rtol=2e-5)
        torch.testing.assert_close(a._loss(batch),b._loss(batch),atol=2e-5,rtol=2e-5)
        for _ in range(4):
            b.add_episode(episode(8))
        self.assertEqual(b.update()['pairs'],4*8)


if __name__=='__main__':
    unittest.main()
