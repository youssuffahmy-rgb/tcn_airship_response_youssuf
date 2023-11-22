#!/bin/bash

for i in {0..46}
do
  eval "python3 /home/pgoldschmid/src/tcn-updrafts-estimator/pred_analysis_time_series.py --time $i --save_path /home/pgoldschmid/Pictures/long_nn_multi_step"
done