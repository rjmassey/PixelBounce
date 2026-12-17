#!/usr/bin/env python
# coding: utf-8

# In[5]:


#import wrapper


# In[1]:


import argparse
import json
from pathlib import Path

import numpy as np
import astropy.io
from astropy.io import fits
import matplotlib.pyplot as plt
import corner
import pandas as pd
from scipy.optimize import curve_fit
import itertools
import autofit as af
from Analysis import Analysis
from Trails import Trail
from fitting_priors import BoundedLogUniformPrior


# In[2]:


# Read the FITS files stored alongside this script.
data_dir = (
    Path(__file__).resolve().parent
    / "cti_20240525_groupA"
    / "cti_20240525_groupA"
)
filenames = [
    data_dir / f"EUC_VIS_EXP_001{exposure}-03-2.fits"
    for exposure in ("709", "712", "717", "715", "719", "727", "722", "725")
]
#filenames=[inj_1709,inj_1712,inj_1717, inj_1715]


# In[3]:


def CCD_twoD(files,row,col,quadrant):
    data=[]
    for filename in files:
        hdu_name = f"{row}-{col}.{quadrant}"
        with fits.open(filename) as hdulist:
            if hdu_name not in hdulist:
                raise KeyError(f"FITS extension {hdu_name!r} not found in {filename}")
            data.append(np.array(hdulist[hdu_name].data, copy=True))
    data_copy=[]
    for item in data:
        index=0
        copy=item.copy()
        avg=np.mean(item[:,1000:1001]) #central column to find areas of low signal
        for i in range(len(item)):
            if item[i,1000] < avg: #delete rows of low signal
                copy = np.delete(copy, (index), axis=0)
                index-=1
            index+=1
        data_copy.append(copy)
    return data_copy
        
def Serial_overscan_oneD(data):
    average_serial_arr = []
    std = []
    bias_offsets = []
    gain=3.48
    
    for item in data:
        row_average = np.mean(item, axis=0) * gain
        std_devs = np.std(item, axis=0) * gain

        num_rows = item.shape[0]
        standard_errors = std_devs / np.sqrt(num_rows)
        sigma_q = (gain) / np.sqrt(12*num_rows)

        # Add quantisation noise in quadrature
        standard_errors = np.sqrt(standard_errors**2 + sigma_q**2)

        if row_average[28] > row_average[30]:
            serial_overscan = row_average[2099:]
            std.append(standard_errors[2099:])
        else:
            serial_overscan = row_average[:29] 
            serial_overscan = np.flip(serial_overscan)
            std.append(np.flip(standard_errors[:29]))

        bias_estimate = np.mean(serial_overscan[20:])
        serial_overscan = serial_overscan - bias_estimate
        bias_offsets.append(bias_estimate)
        average_serial_arr.append(serial_overscan.tolist())

    return average_serial_arr, std, bias_offsets



# In[4]:


#while True:
#        try:
 #           row = int(input('Enter CCD row: '))
  #          column=int(input('Enter CCD column: '))
   #         quad=input('Enter CCD quad: ')
    #        break
     #   except:
      #      print("That's not a valid option!")

parser = argparse.ArgumentParser(
    description="Fit the ARCTIC pixel-bounce model to charge-injection data."
)
parser.add_argument("--data-index", type=int, default=None)
parser.add_argument("--nwalkers", type=int, default=100)
parser.add_argument("--nsteps", type=int, default=2000)
parser.add_argument("--ncores", type=int, default=1)
parser.add_argument("--oversample", type=int, default=5)
parser.add_argument(
    "--run-id",
    default="local",
    help="Output identifier; use a different value for each independent run.",
)
parser.add_argument("--row", type=int, default=5, help="CCD row.")
parser.add_argument("--column", type=int, default=3, help="CCD column.")
parser.add_argument(
    "--quadrant", choices=("E", "F", "G", "H"), default="G", help="CCD quadrant."
)
args = parser.parse_args()
if args.data_index is not None and not 0 <= args.data_index < len(filenames):
    parser.error(f"--data-index must be between 0 and {len(filenames) - 1}")
if args.nwalkers < 1 or args.nsteps < 1 or args.ncores < 1 or args.oversample < 1:
    parser.error("--nwalkers, --nsteps, --ncores, and --oversample must be positive")
if args.data_index is not None:
    filenames = [filenames[args.data_index]]

row = args.row
column = args.column
quad = args.quadrant
cti_file = Path(__file__).resolve().parent / "CTI_DATA.txt"


def load_cti_parameters(cti_path, row, column, quadrant):
    with cti_path.open() as file:
        cti_data = json.load(file)

    key = f"{row}-{column}{quadrant}"
    if key not in cti_data:
        available = sorted(name for name in cti_data if name != "Time")
        raise KeyError(
            f"No CTI entry for {key} in {cti_path}; "
            f"available entries include: {', '.join(available[:10])}"
        )

    serial = cti_data[key]["serial"]
    traps = serial["traps"]
    if len(traps) < 4:
        raise ValueError(f"{key}: expected 4 serial traps, found {len(traps)}")

    return {
        "density_A": traps[0]["density"],
        "density_B": traps[1]["density"],
        "density_C": traps[2]["density"],
        "density_D": traps[3]["density"],
        "release_time_C": traps[2]["release_timescale"],
        "well_notch_depth": serial["well_notch_depth"],
        "well_fill_power": serial["well_fill_power"],
    }


cti_parameters = load_cti_parameters(cti_file, row, column, quad)
print(f"CTI parameters for {row}-{column}{quad}: {cti_parameters}")



trail = af.Model(Trail)
#trail.density_A=af.UniformPrior(0.001,0.5)
#trail.density_B=af.UniformPrior(0.001,0.5)
#trail.density_C=af.UniformPrior(0.001,0.5)
trail.density_A = af.Constant(cti_parameters["density_A"])
trail.density_B = af.Constant(cti_parameters["density_B"])
trail.density_C = af.Constant(cti_parameters["density_C"])
trail.density_D = af.Constant(cti_parameters["density_D"])
trail.release_time_C = af.Constant(cti_parameters["release_time_C"])
trail.well_notch_depth = af.Constant(cti_parameters["well_notch_depth"])
trail.well_fill_power = af.Constant(cti_parameters["well_fill_power"])
trail.baseline_offset = af.Constant(0.0)
trail.phi = af.UniformPrior(0.0, 2*np.pi)
trail.gamma = BoundedLogUniformPrior(0.01, 5.0)
trail.omega = BoundedLogUniformPrior(0.1, 2*np.pi)
if args.data_index is None:
    trail.cti_scale = af.UniformPrior(0.0, 3.0)
    trail.xi = af.UniformPrior(0.0, 0.5)
    trail.alpha = af.Constant(0.0)
    trail.beta = af.Constant(0.0)
    trail.xi_units = af.Constant(1.0)
    fit_parameter_bounds = {
            "cti_scale": (0.0, 3.0),
            "xi": (0.0, 0.5),
            "phi": (0.0, 2*np.pi),
            "gamma": (0.01, 5.0),
            "omega": (0.1, np.pi),
            "alpha": (0.0, 0.0),
            "beta": (0.0, 0.0),
            "xi_units": (1.0, 1.0),
        }
else:
    trail.cti_scale = af.UniformPrior(0.0, 3.0)
    trail.xi = af.UniformPrior(0.0, 0.5)
    trail.alpha = af.Constant(0.0)
    trail.beta = af.Constant(0.0)
    trail.xi_units = af.Constant(1.0)
    fit_parameter_bounds = {
        "cti_scale": (0.0, 3.0),
        "xi": (0.0, 0.5),
        "phi": (0.0, 2*np.pi),
        "gamma": (0.01, 5.0),
        "omega": (0.1, np.pi),
        "alpha": (0.0, 0.0),
        "beta": (0.0, 0.0),
        "xi_units": (1.0, 1.0),
    }
trail.oversample = args.oversample

print(trail.info)
if args.nwalkers < 2 * len(trail.prior_tuples):
    parser.error(
        f"--nwalkers must be at least {2 * len(trail.prior_tuples)} "
        f"for {len(trail.prior_tuples)} free parameters"
    )


# In[8]:


twoD_array=CCD_twoD(filenames,row,column,quad)
if len(twoD_array) != len(filenames):
    raise ValueError(
        f"Expected {len(filenames)} FITS data levels, found {len(twoD_array)}"
    )
oneD_array,std_array,bias_offsets=Serial_overscan_oneD(twoD_array)


# In[9]:


data=np.array(oneD_array)
std=np.array(std_array)
#plt.plot(np.zeros(twoD_array[4].shape[0]),'r--',alpha=0.5)
#plt.plot(oneD_array[0])
#plt.xlabel("Pixel Number")
#plt.ylabel("Pixel Value (ADU)")
#plt.savefig('1D_par.pdf')
#print(data)
signal_level=[]
for i in range (len(filenames)):
    signal_level.append(
        np.mean(twoD_array[i][:,500:2000]) * 3.48 - bias_offsets[i]
    )
analysis = Analysis(
    signal_level,
    data=data,
    noise_map=std,
    parameter_bounds=fit_parameter_bounds,
)


# In[ ]:





# In[10]:


output_dir = (
    Path(__file__).resolve().parent
    / "pixel_bounce_runs"
    / f"ccd_{row}_{column}_quad_{quad}_run_{args.run_id}"
    / f"signal_{args.data_index if args.data_index is not None else 'all'}_oversample_{args.oversample}"
)
output_dir.mkdir(parents=True, exist_ok=True)

search = af.Emcee(
    name=f"emcee_{row}_{column}_{quad}_{args.run_id}",
    path_prefix=str(output_dir),
    number_of_cores=args.ncores,
    nwalkers=args.nwalkers,
    nsteps=args.nsteps,
)

print(
    """
    The non-linear search has begun running.
    This Jupyter notebook cell with progress once the search has completed - this could take a few minutes!
    """
)


result = search.fit(model=trail, analysis=analysis)

print("The search has finished run - you may now continue the notebook.")

print(result.info)
print(
    "Rejected proposals outside prior bounds during this process: "
    f"{analysis.invalid_parameter_proposal_count}"
)
auto_correlations = result.samples.auto_correlations
if auto_correlations is None or auto_correlations.times is None:
    print("Autocorrelation estimates unavailable; convergence is not established.")
else:
    autocorrelation_times = np.asarray(auto_correlations.times)
    chain_steps = result.samples.total_steps
    print(f"Autocorrelation times (steps): {autocorrelation_times}")
    print(f"Chain length (steps): {chain_steps}")
    if np.all(np.isfinite(autocorrelation_times) & (autocorrelation_times > 0)):
        steps_per_autocorrelation_time = chain_steps / autocorrelation_times
        print(
            "Steps per autocorrelation time: "
            f"{steps_per_autocorrelation_time}"
        )
        print(
            "At least 50 autocorrelation times for every parameter: "
            f"{bool(np.all(steps_per_autocorrelation_time >= 50))}"
        )
    else:
        print("Autocorrelation estimate is invalid; convergence is not established.")
    print(f"AutoFit convergence status: {result.samples.converged}")


# In[12]:


model_instance = result.max_log_likelihood_instance

print(model_instance)
# Get parameter samples (shape: [n_walkers*n_steps, n_params])
samples_array = np.array(result.samples.parameter_lists)

# Optionally, get parameter names
#param_names = []
#for trail in pixel_model.__dict__.values():
 #   if hasattr(trail, 'priors'):
  #      param_names.extend([prior.name for prior in trail.priors])
param_names = [
    prior_tuple.name
    for prior_tuple in sorted(
        trail.prior_tuples, key=lambda prior_tuple: prior_tuple.value.id
    )
]

# Create the corner plot
fig = corner.corner(
    samples_array,
    labels=param_names,
    show_titles=True,
    title_fmt=".5f",
    quantiles = [0.16, 0.5, 0.84],
    title_kwargs={"fontsize": 12}
)

# Save the plot
fig.savefig(output_dir / "corner_pb_plot.pdf")

np.save(output_dir / "samples_run.npy", samples_array)

# In[21]:

if len(filenames) == 1:
    fig, ax = plt.subplots(figsize=(10, 5))
    axs = [ax]
else:
    fig, axs_array = plt.subplots(2, 4, figsize=(20, 10))
    axs = axs_array.flatten()


for i in range(len(filenames)):
    ax = axs[i]
    
    mean_val = np.mean(twoD_array[i][:, 1000:1001])
    

    model_trail = model_instance.model_data_from(signal_level[i])
    
    ax.plot(model_trail, label='Best Fit Model', color='r')
    ax.errorbar(np.arange(len(data[i])), data[i], yerr=std[i], color='b', label='Data')
    ax.errorbar(np.arange(len(data[i])), data[i]-model_trail, yerr=std[i], color='black', label='Residuals')
    ax.set_title('DATA '+str(row)+str(column)+quad+f' Serial ({mean_val:.2f})', fontsize=10)
    ax.set_xlabel("Pixel Number")
    ax.set_ylabel("Pixel Value (ADU)")
    ax.legend(fontsize=8)

plt.tight_layout()
plt.savefig(output_dir / "combined_pb_plot.pdf")
plt.close(fig)



# In[ ]:




