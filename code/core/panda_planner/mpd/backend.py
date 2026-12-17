"""A numerical acceptance gate before accelerator training."""
import copy
import torch

def gradient_parity(model,inputs,target):
    device=next(model.parameters()).device
    predictions=[];gradients=[]
    for destination in [torch.device("cpu"),device]:
        probe=copy.deepcopy(model).to(destination)
        probe.zero_grad(set_to_none=True)
        output=probe(*[x.detach().to(destination) for x in inputs])
        loss=(output-target.detach().to(destination)).square().mean()
        loss.backward()
        predictions.append(output.detach().cpu())
        gradients.append(torch.cat([p.grad.detach().cpu().flatten() for p in probe.parameters()]))
        del probe
    relative=float((gradients[0]-gradients[1]).norm()/gradients[0].norm().clamp_min(1e-12))
    forward=float((predictions[0]-predictions[1]).abs().max())
    return dict(device=str(device),torch=torch.__version__,forward_max_error=forward,
                gradient_max_error=float((gradients[0]-gradients[1]).abs().max()),
                gradient_relative_l2_error=relative,accepted=bool(relative<.005 and forward<.001),
                acceptance_thresholds=dict(gradient_relative_l2=.005,forward_max=.001))
