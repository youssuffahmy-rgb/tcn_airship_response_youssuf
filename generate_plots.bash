#!/bin/bash

for i in {0..46}
do
  eval "python3 /home/pgoldschmid/src/multiple_tcn/tcn_2/tcn/pred_analysis.py --time $i --save_path /home/pgoldschmid/Pictures/latlonvert_wind_gust_nn_10_120"
done