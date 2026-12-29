def plan_step(running: list[dict], waiting: list[dict], max_batch: int, token_budget: int, chunked: bool) -> dict:
    """
    Returns {request id: tokens to process} for one continuous batching step.
    """

    res = {}
    
    for request in running:
        if request["prompt_left"]==0:
            # it's a decode request
            res[request["id"]] = 1
            token_budget-=1
            max_batch-=1


    for request in running:
        if token_budget<=0 or max_batch==0:
            return res
        if request["prompt_left"]!=0:
            # it's a prefill request
            if token_budget!=0:
                if chunked:
                    res[request["id"]] = min(token_budget, request["prompt_left"])
                    token_budget-=min(token_budget, request["prompt_left"])
                    max_batch-=1
                elif not chunked and token_budget>=request["prompt_left"]:
                    res[request["id"]] = request["prompt_left"]
                    token_budget-=request["prompt_left"]
                    max_batch-=1


    for request in waiting:
        if token_budget==0 or max_batch==0:
            return res
        if token_budget!=0:
            if chunked:
                res[request["id"]] = min(token_budget, request["prompt_left"])
                token_budget-=min(token_budget, request["prompt_left"])
                max_batch-=1
            elif not chunked and token_budget>=request["prompt_left"]:
                res[request["id"]] = request["prompt_left"]
                token_budget-=request["prompt_left"]
                max_batch-=1
            elif not chunked and token_budget<request["prompt_left"]:
                return res

        
        
    return res
        
            
        
    
    pass
