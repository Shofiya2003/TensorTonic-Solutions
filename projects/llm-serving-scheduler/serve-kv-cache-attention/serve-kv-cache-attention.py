import math
import torch


def attend_with_cache(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor,
                      cache_k: torch.Tensor, cache_v: torch.Tensor) -> dict:
    """
    Returns the attention output for the new token and the caches with its key and value added.
    """

    k = k.view(1,-1)
    v = v.view(1,-1)
    cache_k = torch.cat([cache_k, k], dim=0)
    cache_v = torch.cat([cache_v, v], dim=0)

    # compute attention)
    q = q.view(1,-1)
    att = q@cache_k.T
    d = k.size()[1]
    att/=d**0.5
    att = torch.softmax(att, dim=1)
    output = att@cache_v
    
    res = {}
    res["output"] = output.view(-1)
    res["cache_k"] = cache_k
    res["cache_v"] = cache_v


    return res    
    
    pass
