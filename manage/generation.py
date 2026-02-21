import torch
import copy
from torch import autocast
from contextlib import nullcontext

class GenerationManager:
    
    # same device as pdmp
    def __init__(self, 
                 method,
                 dataloader,
                 is_image,
                 fp16 = False,
                 **kwargs
                 ):
        self.method = method
        self.original_data = dataloader
        self.is_image = is_image
        self.fp16 = fp16
        self.kwargs = kwargs
        self.samples = []
        self.history = []

    def generate(self,
                 models,
                 nsamples,
                 get_sample_history = False, # if method supports it, get the history of the samples
                 print_progression=True,
                 **kwargs
                 ):
        assert nsamples > 0, 'nsamples must be greater than 0, got {}'.format(nsamples)
        tmp_kwargs = copy.deepcopy(self.kwargs)
        tmp_kwargs.update(kwargs)
        
        for model in models.values():
            model.eval()

        _, (data) = next(enumerate(self.original_data))
        if self.is_image:
            data, y = data
        size = list(data.size())
        size[0] = nsamples
        for model in models.values():
            model.eval()

        use_fp16 = self.method.device.type in {'cuda'}#, 'mps'}
        use_fp16 = use_fp16 and self.fp16
        # autocast context for cuda or mps, else a no‐op
        fp16_ctx = (autocast(device_type=self.method.device.type, dtype=torch.float16)
                    if use_fp16 else nullcontext())
        
        with fp16_ctx, torch.inference_mode():
            x = self.method.sample(shape=size,
                            models = models,
                            progress = print_progression,
                            get_sample_history = get_sample_history,
                            is_image = self.is_image,
                            **tmp_kwargs)
        if get_sample_history:
            self.history = x.cpu()
            self.samples = self.history[-1, ...]
        else:
            self.samples = x.cpu()
    
