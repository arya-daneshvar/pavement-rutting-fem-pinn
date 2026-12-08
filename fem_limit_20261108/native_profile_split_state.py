"""Apply the unchanged native laser operator separately to high and low parts."""
import numpy as np
from native_profile_operator import observe as original

def observe(model,u,x_m,transverse_window_m=.0508,longitudinal_window_m=.3048,u_low=None):
    result=original(model,u,x_m,transverse_window_m,longitudinal_window_m)
    if u_low is not None and np.any(u_low):
        result+=original(model,u_low,x_m,transverse_window_m,longitudinal_window_m)
    return result
