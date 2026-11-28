# UTM Location Optimisation -  Presented at IEEE SPACE 2026 

## Introduction
 
The emergence of Urban Air Mobility (UAM) using electric Vertical Takeoff and Landing (eVTOL) aircraft makes the strategic placement of vertiports a key infrastructure planning problem. This paper proposes a Mixed Integer Linear Programming (MILP) framework for vertiport location optimization that minimizes network-wide travel cost and time while accounting for passenger mode choice between ground taxi and eVTOL transport and temporal variations in traffic demand. A Binary Logit model is integrated with the hub-location formulation to capture realistic passenger behavior. The framework is evaluated using the LEHD Origin–Destination Employment Statistics (LODES) dataset for the state of Ohio, illustrating how passenger choice and time-varying demand influence optimal vertiport placement and the resulting travel-time benefits of eVTOL-based mobility.
 
**Index Terms:** Urban Air Mobility, eVTOL Air taxi, Vertiport, Location Optimization

## Files

Following Files:

1. **Data Analysis doc** -  Analsyis of synthesis dataset 
2. **Dataset files**, named `cb_2021_us`, and the `country.shp` files
3. **Data inspection code files** (`Data_inspection`), which clean the dataset and check various parameters of the data for segregation
4. **Temporal coding file**, which contains the code for the time-variant UTM location optimisation
6. **Layout4.py and modified_results** - extension work 

## Notes for Running the Code

1. Gurobi must be installed and called.
2. The datasets must be called. Here, the flow matrix and other data of Ohio State have been used.
3. The data storage location must be changed in the code.

## Author

**Anisha Mohapatra**  
Research Project Associate  
AIRL, IISc
