"""Value network V(x) for the PNCBF (PNCBF_SPEC.md §5).

V lives on the 3-dim physical state x=(px,py,theta) — NOT the 8-dim policy obs.
Sign convention: POSITIVE = UNSAFE, so {V <= 0} is the safe set.

Architecture matches the paper exactly: 3 layers of 256 neurons, tanh activations,
linear scalar output (V is signed). Input is encoded as (px, py, sin(theta),
cos(theta)) rather than raw theta — raw theta has a +/-pi discontinuity that would
put a fake cliff in V and a garbage spike in grad V. tanh (not ReLU) so grad V is
smooth for the QP.
"""

import torch
import torch.nn as nn


class VNet(nn.Module):
    """Goal-conditioned V(x; g).

    Input is (px, py, sin th, cos th, gx, gy). Conditioning on the goal is
    REQUIRED, not a refinement: V = V^{h,pi} is the max-over-time of ell under
    pi, and pi's trajectory depends on where it is going. A goal-free V bakes
    in one goal and reports danger for trajectories that will never happen --
    observed as V = +0.002 (unsafe) at 1.3 m of clearance when driving to a
    goal 3.7 m from the trained one, which froze the robot.

    The goal is a PARAMETER of the barrier, not part of the dynamic state:
    grad_x is still taken w.r.t. (px, py, theta) only, because the goal does
    not move under the dynamics and so contributes nothing to d/dt V.
    """

    def __init__(self, hidden=256, n_hidden=3):
        super().__init__()
        layers = [nn.Linear(6, hidden), nn.Tanh()]
        for _ in range(n_hidden - 1):
            layers += [nn.Linear(hidden, hidden), nn.Tanh()]
        layers += [nn.Linear(hidden, 1)]  # linear output, V is signed
        self.net = nn.Sequential(*layers)

    @staticmethod
    def encode(x, goal):
        """(...,3)=(px,py,theta), (...,2)=(gx,gy) -> (...,6)."""
        px, py, th = x[..., 0], x[..., 1], x[..., 2]
        goal = torch.as_tensor(goal, dtype=x.dtype, device=x.device)
        goal = goal.expand(*x.shape[:-1], 2)
        return torch.stack(
            [px, py, torch.sin(th), torch.cos(th), goal[..., 0], goal[..., 1]],
            dim=-1,
        )

    def forward(self, x, goal):
        """x: (..., 3), goal: (..., 2) or (2,). Returns V: (...,)."""
        return self.net(self.encode(x, goal)).squeeze(-1)

    def grad_x(self, x, goal):
        """dV/d(px, py, theta) via autograd. x: (...,3) -> (...,3).

        Deliberately NOT differentiated w.r.t. the goal: the goal is constant
        under the dynamics, so it has no Lie derivative and must not enter the
        CBF constraint.
        """
        x = x.detach().clone().requires_grad_(True)
        v = self.forward(x, goal)
        (grad,) = torch.autograd.grad(v.sum(), x, create_graph=False)
        return grad
