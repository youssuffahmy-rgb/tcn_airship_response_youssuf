#!/bin/bash

for i in {0..46}
do
  eval "python3 /home/pgoldschmid/src/tcn-updrafts-estimator/double_output_pred_analysis.py --time $i --save_path /home/pgoldschmid/Pictures/long_nn_double_output"
done