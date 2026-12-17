from arcticpy.pixel_bounce import (
    PixelBounce,
    add_pixel_bounce,
    remove_pixel_bounce,
)
from arcticpy.cti import (
    ndarray_plus,
    add_cti,
    remove_cti,
    TrapInstantCapture,
)
from arcticpy.ccd import CCD
from arcticpy.roe import ROE
#import arcticpy
import numpy as np
from typing import List, Optional
import numpy as np
import astropy.io
from astropy.io import fits
class Trail:
    def __init__(
        self,
        density_A=0.0,
        density_B=0.0,
        density_C=0.0,
        density_D=0.0,
        release_time_C=17.232,
        well_notch_depth=-0.142712,
        well_fill_power=0.768182,
        xi=0.0,
        phi=0,
        gamma=0.0,
        omega=0.0,
        alpha=0.0,
        beta=0,
        xi_units=1,
        baseline_offset=0.0,
        oversample=5,
        cti_scale=1.0,
    ):
        

        self.density_A = density_A
        self.density_B = density_B
        self.density_C = density_C
        self.density_D = density_D
        self.release_time_C = release_time_C
        self.well_notch_depth = well_notch_depth
        self.well_fill_power = well_fill_power
        self.cti_scale = cti_scale
        self.xi = xi
        self.phi = phi
        self.gamma = gamma
        self.omega = omega
        self.alpha = alpha
        self.beta = beta
        self.xi_units= xi_units
        self.baseline_offset = baseline_offset
        self.oversample = oversample
        




    def cti_image_from(self, signal_level):
        # --- Prepare input CCD ---
        prescan = 51
        signal = 2048
        overscan = 29
        total_cols = prescan + signal + overscan
        image_pre_cti = np.zeros((1, total_cols))
        image_pre_cti[0, prescan:prescan + signal] = signal_level
        x=total_cols-overscan
        dx=np.arange(overscan)+1


        


        # --- Apply CTI ---
        traps = [
            TrapInstantCapture(density=self.cti_scale * self.density_A, release_timescale=1.823),
            TrapInstantCapture(density=self.cti_scale * self.density_B, release_timescale=4.761),
            TrapInstantCapture(density=self.cti_scale * self.density_C, release_timescale=self.release_time_C),
            TrapInstantCapture(density=self.cti_scale * self.density_D, release_timescale=53.626)
        ]
        ccd = CCD(
            full_well_depth=200000,
            well_notch_depth=self.well_notch_depth,
            well_fill_power=self.well_fill_power,
        )
        roe = ROE()

        image_post_cti = add_cti(
            image=image_pre_cti,
            serial_roe=roe,
            serial_ccd=ccd,
            serial_traps=traps,
            serial_express=5,
            serial_window_start=1800,
            serial_window_stop=-1,
            verbosity=0
        )
#
#        n_q=signal_level
 #       n_bg=0
  #      d=0
   #     w=200000
    #    beta=0.58    
     #   tau = np.array([0.8,4.0,20.0])  
#
      #  prefactor = ((n_q - d) / (w - d))**beta - ((n_bg - d) / (w - d))**beta
       # prefactor *= x

        #term1 = self.density_A * (1-np.exp(-1/tau[0])) * np.exp( (1 - dx) / tau[0])
        #term2 = self.density_B * (1-np.exp(-1/tau[1])) * np.exp( (1 - dx) / tau[1])
        #term3 = self.density_C * (1-np.exp(-1/tau[2])) * np.exp( (1 - dx) / tau[2])
#
        #trail_sum = term1 + term2 + term3

        #cti=prefactor * trail_sum

        #image_post_cti = image_pre_cti.copy()
        #image_post_cti[:, 2099:] += cti

        

        return image_post_cti

    def model_data_from(self, signal_level, image_post_cti=None):
        if image_post_cti is None:
            image_post_cti = self.cti_image_from(signal_level)

        # --- Pixel Bounce ---
        pb = PixelBounce(xi=self.xi, phi=self.phi, gamma=self.gamma, omega=self.omega, alpha=self.alpha, beta=self.beta, xi_units=self.xi_units)

        pixel_bounce=add_pixel_bounce(
            image_post_cti,
            pixel_bounce_list=[pb],
            oversample=self.oversample,
            serial_window_start=1800,
            serial_window_stop=-1,
            verbosity=0
        )

       # pb1=(self.kA*signal_level**self.alpha)*(np.cos(self.omega*dx))*np.exp(-dx/self.gamma)

        #pb2=(self.kv*signal_level**self.alpha)*(np.sin(self.omega*dx))*np.exp(-dx/self.gamma)

        #pixel_bounce=pb1+pb2


        # --- Crop and add C ---
        model_row = pixel_bounce[:,2099:]
        model_row = model_row[0]
        return model_row - np.mean(model_row[20:]) + self.baseline_offset
