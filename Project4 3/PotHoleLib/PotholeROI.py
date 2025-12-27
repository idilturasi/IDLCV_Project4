from selective_search import selective_search
import numpy as np
import torch



def get_bboxes_SS(image, mode='fast', random_sort=False):
    # If image is a torch.Tensor (C,H,W), convert to HWC numpy
    if isinstance(image, torch.Tensor):
        image = image.permute(1, 2, 0).cpu().numpy()
    else:
        # If it's a PIL.Image, convert to numpy directly
        image = np.array(image)

    
    return None
