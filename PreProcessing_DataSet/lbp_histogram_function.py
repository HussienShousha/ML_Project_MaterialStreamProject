import numpy as np
from skimage.feature import local_binary_pattern




radius = 3
n_points = 8 * radius

def lbp_histogram(image_gray, bins=256):
    
    lbp = local_binary_pattern(image_gray, n_points, radius, method="uniform")
    hist, _ = np.histogram(lbp.ravel(), bins=bins, range=(0, bins))
    hist = hist.astype("float")
    hist /= (hist.sum() + 1e-6)  
    return hist